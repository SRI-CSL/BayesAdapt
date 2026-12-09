from __future__ import annotations

from collections import defaultdict
import os
import random
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from bayesadapt.calibration import ValCalibrationMixin
from bayesadapt.seq_lora import (
    build_global_kronecker_eigenspace,
    build_module_constant_q_scales,
    calculate_kronecker_factors,
    estimate_mu_global_list_from_slice_grads,
    fit_posterior_scale_from_anchor_kl,
    kalman_filter,
    materialize_mean_psd_from_factors,
    materialize_scalar_Q_list,
    prepare_lgssm_observations,
    project_curvature_factors_to_subspace,
)
from bayesadapt.utils import average_log_probs, move_to_device
from .trainer import Trainer


class SeqLoraTrainer(ValCalibrationMixin, Trainer):
    """Post-hoc Sequential LoRA (Seq-LoRA, NeurIPS 2026) trainer.

    Starts from a trained MLE/MAP LoRA checkpoint (`lora.load_mle_checkpoint=true`),
    partitions the training dataset into T ordered or stratified slices, computes
    slice-wise exact-GGN K-FAC on `lora_A` weights, projects into a shared top-L
    Kronecker eigenspace, runs a per-module float64 Kalman filter, and optionally
    calibrates posterior scale `tau` via training-anchor KL matching.
    """

    def __init__(self, cfg):
        super().__init__(cfg)
        self._posterior_state: Optional[Dict] = None
        self._runtime_cache: Optional[List[Dict]] = None

    @property
    def wrapper_name(self):
        return "seq_lora"

    def _build_slice_indices(self, dataset) -> List[List[int]]:
        n_total = len(dataset)
        n_slices = max(1, int(self.cfg.optim.get("n_slices", 10)))
        n_slices = min(n_slices, n_total)
        order_key = self.cfg.optim.get("slice_order_key", None)
        seed = int(self.cfg.seed)

        # Natural sequential slicing if dataset exposes an ordering attribute (e.g. ScienceQA grade_nums)
        order_vals = None
        if order_key is not None and hasattr(dataset, order_key):
            order_vals = list(getattr(dataset, order_key))
        elif hasattr(dataset, "slice_order_values"):
            order_vals = list(getattr(dataset, "slice_order_values"))

        if order_vals is not None and len(order_vals) == n_total:
            unique_vals = sorted(set(order_vals))
            if len(unique_vals) == n_slices:
                by_val = defaultdict(list)
                for idx, val in enumerate(order_vals):
                    by_val[val].append(idx)
                return [by_val[v] for v in unique_vals if by_val[v]]
            # Otherwise sort stably by order value and split into n_slices contiguous chunks
            ordered = sorted(range(n_total), key=lambda idx: (order_vals[idx], idx))
            slices = []
            for s in range(n_slices):
                lo = (s * n_total) // n_slices
                hi = ((s + 1) * n_total) // n_slices
                if hi > lo:
                    slices.append(ordered[lo:hi])
            return slices

        # Deterministic stratified random slicing across classes (or uniform fallback)
        rng = random.Random(seed)
        indices = list(range(n_total))
        rng.shuffle(indices)
        slices = [[] for _ in range(n_slices)]
        for i, idx in enumerate(indices):
            slices[i % n_slices].append(idx)
        return [s for s in slices if s]

    def _make_subset_loader(self, dataset, indices: List[int], batch_size: int) -> DataLoader:
        sub = Subset(dataset, indices)
        if hasattr(dataset, "labels"):
            sub.labels = dataset.labels
        return DataLoader(
            sub,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            collate_fn=self.trainloader.collate_fn,
        )

    def _ensure_posterior_loaded(self):
        if self._posterior_state is not None:
            return
        post_path = os.path.join(self.expdir, "seq_lora_state.pt")
        if os.path.exists(post_path):
            self._posterior_state = torch.load(post_path, map_location="cpu", weights_only=False)
            self._runtime_cache = None
            print(
                f"[SeqLoRA] Loaded {post_path} "
                f"(modules={len(self._posterior_state['modules'])}, tau={self._posterior_state['tau']:.4f})"
            )

    def _build_runtime_cache(self) -> List[Dict]:
        if self._runtime_cache is not None:
            return self._runtime_cache
        self._ensure_posterior_loaded()
        if self._posterior_state is None:
            return []

        cache = []
        for entry in self._posterior_state["modules"]:
            mod = self.model.get_submodule(entry["name"])
            weight = mod.weight
            cache.append(
                {
                    "name": entry["name"],
                    "weight": weight,
                    "shape": tuple(weight.shape),
                    "U_lora": entry["U_lora"].to(device=self.device, dtype=torch.float32),
                    "m_T": entry["m_T"].to(device=self.device, dtype=torch.float32),
                    "L_cov_T": entry["L_cov_T"].to(device=self.device, dtype=torch.float32),
                }
            )
        self._runtime_cache = cache
        return cache

    @torch.no_grad()
    def _sample_deltas(self, cache: List[Dict], tau: float) -> List[torch.Tensor]:
        deltas = []
        tau_f = float(tau)
        for item in cache:
            m_T = item["m_T"]
            L_cov = item["L_cov_T"]
            z = torch.randn_like(m_T)
            x_s = m_T + L_cov @ z
            delta_vec = (item["U_lora"] @ x_s) * tau_f
            deltas.append(delta_vec.view(item["shape"]).to(dtype=item["weight"].dtype))
        return deltas

    @torch.no_grad()
    def _eval_anchor_tau(
        self,
        anchor_loader: DataLoader,
        tau: float,
        n_samples: int,
        ref_map_probs: Optional[torch.Tensor] = None,
    ) -> Tuple[Dict[str, float], torch.Tensor]:
        self.model.eval()
        cache = self._build_runtime_cache()
        eps = 1e-12
        all_logits = []
        all_labels = []

        for batch in anchor_loader:
            batch = move_to_device(batch, self.device)
            inputs, labels, _ = batch
            if tau == 0.0 or n_samples <= 1:
                feats = self.compute_feats(inputs)
                logits = self.model.lm_head(feats).unsqueeze(1)
            else:
                sample_logits = []
                saved_weights = [item["weight"].data.clone() for item in cache]
                try:
                    for _ in range(int(n_samples)):
                        deltas = self._sample_deltas(cache, tau=tau)
                        for item, orig_w, delta in zip(cache, saved_weights, deltas):
                            item["weight"].data.copy_(orig_w + delta)
                        feats = self.compute_feats(inputs)
                        sample_logits.append(self.model.lm_head(feats))
                finally:
                    for item, orig_w in zip(cache, saved_weights):
                        item["weight"].data.copy_(orig_w)
                logits = torch.stack(sample_logits, dim=1)
            all_logits.append(logits.detach().cpu().to(torch.float64))
            all_labels.append(labels.detach().cpu().long())

        logits_cat = torch.cat(all_logits, dim=0)
        labels_cat = torch.cat(all_labels, dim=0)
        log_probs = average_log_probs(logits_cat)
        probs = torch.exp(log_probs).clamp_min(eps)

        acc = float((probs.argmax(dim=-1) == labels_cat).float().mean().item())
        nll = float(F.nll_loss(log_probs, labels_cat, reduction="mean").item())

        if ref_map_probs is None:
            kl = 0.0
        else:
            p_map = ref_map_probs.clamp_min(eps)
            kl = float((p_map * (torch.log(p_map) - torch.log(probs))).sum(dim=-1).mean().item())

        return {"acc_bayes": acc, "nll_bayes": nll, "kl_map_to_bayes": kl}, probs

    def compute_logits(self, inputs):
        if self.model.training:
            return super().compute_logits(inputs)

        cache = self._build_runtime_cache()
        if not cache:
            return super().compute_logits(inputs)

        tau = float(self._posterior_state["tau"])
        backbone_samples = int(self.cfg.samples.test.backbone)
        last_layer_samples = int(self.cfg.samples.test.last_layer)

        if tau == 0.0:
            return super().compute_logits(inputs)

        saved_weights = [item["weight"].data.clone() for item in cache]
        logits = []
        try:
            for _ in range(backbone_samples):
                deltas = self._sample_deltas(cache, tau=tau)
                for item, orig_w, delta in zip(cache, saved_weights, deltas):
                    item["weight"].data.copy_(orig_w + delta)
                feats = self.compute_feats(inputs)
                for _ in range(last_layer_samples):
                    logits.append(self.model.lm_head(feats))
        finally:
            for item, orig_w in zip(cache, saved_weights):
                item["weight"].data.copy_(orig_w)

        return torch.stack(logits, dim=1)

    def save_model(self, output_dir=None):
        if output_dir is None:
            output_dir = self.expdir
        os.makedirs(output_dir, exist_ok=True)
        if self._posterior_state is not None:
            post_path = os.path.join(output_dir, "seq_lora_state.pt")
            torch.save(self._posterior_state, post_path)
            print(f"[SeqLoRA] Saved posterior state to {post_path}")
        super().save_model(output_dir=output_dir)

    def train(self, save=True, use_wandb=True):
        # If not starting from an existing MLE checkpoint, fit MLE first
        if not self.cfg.lora.load_mle_checkpoint:
            super().train(save=False, use_wandb=use_wandb)
        else:
            _ = self.model  # trigger lazy model + MLE LoRA load

        dataset = self.trainloader.dataset
        slice_indices = self._build_slice_indices(dataset)
        T = len(slice_indices)
        kfac_bsz = int(self.cfg.optim.get("kfac_batch_size", self.cfg.optim.batch_size))
        max_kfac_per_slice = int(self.cfg.optim.get("max_kfac_samples_per_slice", 256))
        n_kfac = self.cfg.optim.get("n_kfac", 8)
        n_kfac = None if n_kfac is None else int(n_kfac)
        lr_threshold = int(self.cfg.optim.get("lr_threshold", 256))
        subspace_dim = int(self.cfg.optim.get("subspace_dim_per_module", 64))
        lambda_damp = float(self.cfg.optim.get("lambda_damp", 1e-4))
        mu_obs_batches = int(self.cfg.optim.get("mu_obs_batches", 32))
        mu_obs_scale = float(self.cfg.optim.get("mu_obs_scale", 2.0))
        q_mode = str(self.cfg.optim.get("q_mode", "module_constant"))
        s_q = float(self.cfg.optim.get("s_q", 1.0))
        p1_var = float(self.cfg.optim.get("p1_var", 1.0))
        q_clip_min = float(self.cfg.optim.get("module_q_clip_min", 0.5))
        q_clip_max = float(self.cfg.optim.get("module_q_clip_max", 2.0))
        q_shrink = float(self.cfg.optim.get("module_q_shrink_exponent", 0.05))
        disable_dropout = bool(self.cfg.optim.get("disable_dropout", True))

        print(f"[SeqLoRA] Extracting exact-GGN K-FAC across T={T} slices...")
        slice_loaders: List[DataLoader] = []
        per_module_H: Dict[str, List[torch.Tensor]] = defaultdict(list)
        per_module_G: Dict[str, List[torch.Tensor]] = defaultdict(list)
        module_names: List[str] = []

        for t, idxs in enumerate(slice_indices):
            capped = idxs[:max_kfac_per_slice] if max_kfac_per_slice > 0 else idxs
            loader_t = self._make_subset_loader(dataset, capped, batch_size=kfac_bsz)
            slice_loaders.append(loader_t)
            factors_t = calculate_kronecker_factors(
                self.model,
                loader_t,
                self.device,
                n_kfac=n_kfac,
                lr_threshold=lr_threshold,
                disable_dropout=disable_dropout,
            )
            if t == 0:
                module_names = list(factors_t.keys())
            for name in module_names:
                h_f, g_f = factors_t[name]
                per_module_H[name].append(h_f)
                per_module_G[name].append(g_f)

        print(f"[SeqLoRA] Building Kronecker eigenspace (L<={subspace_dim}) for {len(module_names)} LoRA-A modules...")
        module_subspace_info: Dict[str, Dict[str, torch.Tensor]] = {}
        module_R_lists: Dict[str, List[torch.Tensor]] = {}
        module_specs: List[Dict] = []
        offset = 0

        for name in module_names:
            H_bar = materialize_mean_psd_from_factors(
                per_module_H[name], device=torch.device("cpu"), dtype=torch.float32
            )
            G_bar = materialize_mean_psd_from_factors(
                per_module_G[name], device=torch.device("cpu"), dtype=torch.float32
            )
            sub_info = build_global_kronecker_eigenspace(
                [H_bar], [G_bar], subspace_dim=subspace_dim
            )
            _, R_list = project_curvature_factors_to_subspace(
                per_module_H[name],
                per_module_G[name],
                sub_info,
                lambda_damp=lambda_damp,
                work_device=torch.device("cpu"),
                out_device=torch.device("cpu"),
                dtype=torch.float64,
                return_h_x=False,
            )
            Lm = int(sub_info["U_lora"].shape[1])
            module_subspace_info[name] = sub_info
            module_R_lists[name] = R_list
            module_specs.append({"name": name, "offset": offset, "L": Lm})
            offset += Lm

        print(f"[SeqLoRA] Computing slice pseudo-observations (L_total={offset})...")
        mu_global_list_raw = estimate_mu_global_list_from_slice_grads(
            self.model,
            slice_loaders,
            module_names,
            module_subspace_info,
            module_R_lists,
            self.device,
            n_batches_per_slice=mu_obs_batches,
            dtype=torch.float64,
            disable_dropout=disable_dropout,
        )
        mu_global_list = [mu_obs_scale * mu_t for mu_t in mu_global_list_raw]

        use_mod_q = q_mode == "module_constant"
        module_q_scales = (
            build_module_constant_q_scales(
                module_specs,
                module_R_lists,
                mu_global_list_raw,
                clip_min=q_clip_min,
                clip_max=q_clip_max,
                shrink_exponent=q_shrink,
            )
            if use_mod_q
            else {}
        )

        print(f"[SeqLoRA] Running per-module float64 Kalman filter (q_mode={q_mode}, s_q={s_q})...")
        cpu = torch.device("cpu")
        saved_modules = []
        for spec in module_specs:
            name = spec["name"]
            off = int(spec["offset"])
            Lm = int(spec["L"])
            mu_mod_list = [mu_t[off : off + Lm].to(device=cpu, dtype=torch.float64) for mu_t in mu_global_list]
            H_obs_list, y_list = prepare_lgssm_observations(module_R_lists[name], mu_list=mu_mod_list)
            m1 = torch.zeros(Lm, device=cpu, dtype=torch.float64)
            P1 = p1_var * torch.eye(Lm, device=cpu, dtype=torch.float64)
            q_scale = float(module_q_scales.get(name, 1.0)) if use_mod_q else 1.0
            Q_list = materialize_scalar_Q_list([s_q * q_scale] * T, L=Lm, device=cpu, dtype=torch.float64)

            x_filt, P_filt, _, _ = kalman_filter(H_obs_list, y_list, Q_list, m1, P1)
            m_T = x_filt[-1]
            P_T = 0.5 * (P_filt[-1] + P_filt[-1].T)
            eye = torch.eye(Lm, device=cpu, dtype=torch.float64)
            # Robust lower Cholesky factor of terminal covariance P_T
            jitter = 1e-6
            L_cov_T = None
            for _ in range(8):
                try:
                    L_cov_T = torch.linalg.cholesky(P_T + jitter * eye)
                    break
                except torch.linalg.LinAlgError:
                    jitter *= 10.0
            if L_cov_T is None:
                evals, evecs = torch.linalg.eigh(P_T)
                L_cov_T = evecs * torch.sqrt(evals.clamp_min(1e-6)).unsqueeze(0)

            saved_modules.append(
                {
                    "name": name,
                    "U_lora": module_subspace_info[name]["U_lora"].cpu().to(torch.float32),
                    "m_T": m_T.cpu().to(torch.float32),
                    "L_cov_T": L_cov_T.cpu().to(torch.float32),
                }
            )

        tau = float(self.cfg.optim.get("posterior_tau", 0.625))
        self._posterior_state = {"tau": tau, "T": T, "modules": saved_modules}
        self._runtime_cache = None

        if bool(self.cfg.optim.get("auto_tau", True)):
            anchor_size = int(self.cfg.optim.get("tau_anchor_size", 500))
            anchor_n_samples = int(self.cfg.optim.get("tau_anchor_n_samples", 16))
            tau_max = float(self.cfg.optim.get("tau_search_max", 2.0))
            kl_low = float(self.cfg.optim.get("kl_target_low", 0.05))
            kl_high = float(self.cfg.optim.get("kl_target_high", 0.0525))

            rng = random.Random(int(self.cfg.seed))
            all_idxs = list(range(len(dataset)))
            if len(all_idxs) > anchor_size:
                rng.shuffle(all_idxs)
                all_idxs = all_idxs[:anchor_size]
            eval_bs = int(self.cfg.get("evaluation_batch_size") or self.cfg.optim.batch_size)
            anchor_loader = self._make_subset_loader(dataset, all_idxs, batch_size=eval_bs)

            ref_holder: Dict[str, Optional[torch.Tensor]] = {"map_probs": None}

            def _eval_tau(cand_tau: float, cand_samples: int, desc: str) -> Dict[str, float]:
                del desc
                metrics, probs = self._eval_anchor_tau(
                    anchor_loader,
                    tau=cand_tau,
                    n_samples=cand_samples,
                    ref_map_probs=ref_holder["map_probs"],
                )
                if cand_tau == 0.0 and ref_holder["map_probs"] is None:
                    ref_holder["map_probs"] = probs
                return metrics

            tau_info = fit_posterior_scale_from_anchor_kl(
                _eval_tau,
                tau_max=tau_max,
                anchor_n_samples=anchor_n_samples,
                kl_target_low=kl_low,
                kl_target_high=kl_high,
            )
            self._posterior_state["tau"] = float(tau_info["optimal_posterior_tau"])
            self._posterior_state["tau_info"] = tau_info

        if save:
            self.save_model()
