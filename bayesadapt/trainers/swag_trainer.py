import math
import os
from typing import Dict, List, Optional, Tuple

import torch
import wandb
from torch.optim.swa_utils import SWALR
from tqdm import trange

from bayesadapt.calibration import ValCalibrationMixin
from bayesadapt.utils import cycle, move_to_device
from .trainer import Trainer


class SWAGTrainer(ValCalibrationMixin, Trainer):
    """Generic SWAG trainer over trainable parameters (LoRA-XS -> B-LoRA-XS, LoRA -> SWAG-LoRA).

    Trains with the standard NLL schedule up to `swag_start_step`, then transitions to
    `SWALR` and collects periodic weight snapshots into running first/second moments and
    a circular low-rank deviation buffer (`swag_max_rank`). At evaluation time, draws
    MC weight samples from the Gaussian SWAG posterior and restores the posterior mean.
    """

    def __init__(self, cfg):
        super().__init__(cfg)
        self._swag_state: Optional[Dict] = None
        self._swag_param_names: List[str] = []

    @property
    def wrapper_name(self):
        base = super().wrapper_name
        if base in ("mle", "map"):
            return "swag"
        return f"{base}_swag"

    def _get_swag_params(self) -> List[Tuple[str, torch.nn.Parameter]]:
        if self._swag_param_names:
            name_set = set(self._swag_param_names)
            param_map = dict(self.model.named_parameters())
            return [(n, param_map[n]) for n in self._swag_param_names if n in param_map]
        return [(n, p) for n, p in self.model.named_parameters() if p.requires_grad]

    def _init_swag_buffers(self):
        params = [(n, p) for n, p in self.model.named_parameters() if p.requires_grad]
        self._swag_param_names = [n for n, _ in params]
        self._swag_state = {
            "n_models": 0,
            "param_names": list(self._swag_param_names),
            "mean": {n: torch.zeros_like(p.data, dtype=torch.float32, device="cpu") for n, p in params},
            "sq_mean": {n: torch.zeros_like(p.data, dtype=torch.float32, device="cpu") for n, p in params},
            "cov_mat_sqrt": {n: [] for n, _ in params},
        }

    @torch.no_grad()
    def collect_swag_snapshot(self):
        if self._swag_state is None:
            self._init_swag_buffers()

        max_rank = int(self.cfg.optim.get("swag_max_rank", 20))
        use_cov = bool(self.cfg.optim.get("swag_cov_mat", True))
        n = int(self._swag_state["n_models"])

        for name, param in self._get_swag_params():
            w = param.detach().to(dtype=torch.float32, device="cpu")
            mean = self._swag_state["mean"][name]
            sq_mean = self._swag_state["sq_mean"][name]

            new_mean = (mean * n + w) / (n + 1.0)
            new_sq_mean = (sq_mean * n + w * w) / (n + 1.0)
            self._swag_state["mean"][name] = new_mean
            self._swag_state["sq_mean"][name] = new_sq_mean

            if use_cov and max_rank > 0:
                dev = (w - new_mean).reshape(-1)
                buf = self._swag_state["cov_mat_sqrt"][name]
                buf.append(dev)
                if len(buf) > max_rank:
                    buf.pop(0)

        self._swag_state["n_models"] = n + 1

    def _finalize_swag_state(self) -> Dict:
        assert self._swag_state is not None
        cov_tensors = {}
        for name in self._swag_state["param_names"]:
            buf = self._swag_state["cov_mat_sqrt"][name]
            if isinstance(buf, torch.Tensor):
                cov_tensors[name] = buf
            elif len(buf) > 0:
                cov_tensors[name] = torch.stack(buf, dim=0)  # (K, numel)
            else:
                numel = self._swag_state["mean"][name].numel()
                cov_tensors[name] = torch.empty((0, numel), dtype=torch.float32)
        return {
            "n_models": int(self._swag_state["n_models"]),
            "param_names": list(self._swag_state["param_names"]),
            "mean": self._swag_state["mean"],
            "sq_mean": self._swag_state["sq_mean"],
            "cov_mat_sqrt": cov_tensors,
        }

    def _ensure_swag_loaded(self):
        if self._swag_state is not None:
            return
        swag_path = os.path.join(self.expdir, "swag_state.pt")
        if os.path.exists(swag_path):
            state = torch.load(swag_path, map_location="cpu", weights_only=False)
            self._swag_param_names = list(state["param_names"])
            self._swag_state = state
            print(
                f"[SWAG] Loaded {swag_path} (n_models={state['n_models']}, "
                f"n_params={len(self._swag_param_names)})"
            )

    @torch.no_grad()
    def set_mean_weights(self):
        self._ensure_swag_loaded()
        if self._swag_state is None or self._swag_state["n_models"] == 0:
            return
        for name, param in self._get_swag_params():
            mean = self._swag_state["mean"][name]
            param.data.copy_(mean.to(device=param.device, dtype=param.dtype))

    @torch.no_grad()
    def sample_swag_weights(
        self,
        scale: Optional[float] = None,
        cov: Optional[bool] = None,
        var_clamp: float = 1e-30,
    ):
        self._ensure_swag_loaded()
        if self._swag_state is None or self._swag_state["n_models"] == 0:
            return

        if scale is None:
            scale = float(self.cfg.optim.get("swag_scale", 1.0))
        if cov is None:
            cov = bool(self.cfg.optim.get("swag_cov_mat", True))
        use_half_cov = bool(self.cfg.optim.get("swag_half_cov", True))

        state = self._finalize_swag_state()
        params = self._get_swag_params()

        # Draw shared low-rank normal vector across all parameters (full-rank SWAG)
        first_cov = state["cov_mat_sqrt"][params[0][0]] if params else torch.empty((0, 0))
        rank = first_cov.shape[0]
        use_low_rank = cov and rank >= 2
        if use_low_rank:
            z_low = torch.randn(rank, dtype=torch.float32)
            denom = math.sqrt(max(1, rank - 1))
            factor = math.sqrt(0.5 * scale) if use_half_cov else math.sqrt(scale)
        else:
            z_low = None
            denom = 1.0
            factor = math.sqrt(scale)

        for name, param in params:
            mean = state["mean"][name]
            sq_mean = state["sq_mean"][name]
            var = torch.clamp(sq_mean - mean * mean, min=var_clamp)
            diag_sample = torch.sqrt(var) * torch.randn_like(mean)

            if use_low_rank:
                cov_sqrt = state["cov_mat_sqrt"][name]  # (rank, numel)
                low_sample = (cov_sqrt.t() @ z_low).view_as(mean) / denom
                w_sample = mean + factor * (diag_sample + low_sample)
            else:
                w_sample = mean + factor * diag_sample

            param.data.copy_(w_sample.to(device=param.device, dtype=param.dtype))

    def save_model(self, output_dir=None):
        if output_dir is None:
            output_dir = self.expdir
        if self._swag_state is not None and self._swag_state["n_models"] > 0:
            self.set_mean_weights()
            swag_state = self._finalize_swag_state()
            os.makedirs(output_dir, exist_ok=True)
            swag_path = os.path.join(output_dir, "swag_state.pt")
            torch.save(swag_state, swag_path)
            print(f"[SWAG] Saved SWAG state ({swag_state['n_models']} snapshots) to {swag_path}")
        super().save_model(output_dir=output_dir)

    def compute_logits(self, inputs):
        if self.model.training:
            return super().compute_logits(inputs)

        self._ensure_swag_loaded()
        if self._swag_state is None or self._swag_state["n_models"] == 0:
            return super().compute_logits(inputs)

        backbone_samples = int(self.cfg.samples.test.backbone)
        last_layer_samples = int(self.cfg.samples.test.last_layer)
        use_mean_only = bool(self.cfg.optim.get("swag_eval_mean_only", False))

        logits = []
        try:
            for _ in range(backbone_samples):
                if use_mean_only:
                    self.set_mean_weights()
                else:
                    self.sample_swag_weights()
                feats = self.compute_feats(inputs)
                for _ in range(last_layer_samples):
                    logits.append(self.model.lm_head(feats))
        finally:
            self.set_mean_weights()
        return torch.stack(logits, dim=1)

    def train(self, save=True, use_wandb=True):
        self.load_optimizer()
        self._init_swag_buffers()

        max_steps = int(self.cfg.optim.max_train_steps)
        start_ratio = float(self.cfg.optim.get("swag_start_ratio", 0.5))
        cfg_start_step = self.cfg.optim.get("swag_start_step", None)
        swag_start_step = int(cfg_start_step) if cfg_start_step is not None else int(start_ratio * max_steps)
        swag_start_step = max(0, min(swag_start_step, max(0, max_steps - 1)))
        collect_freq = max(1, int(self.cfg.optim.get("swag_collect_freq", 100)))
        swag_lr = float(self.cfg.optim.get("swag_lr", self.cfg.optim.nll_optimizer.lr))
        swag_anneal_steps = max(1, int(self.cfg.optim.get("swag_anneal_steps", 200)))
        anneal_strategy = str(self.cfg.optim.get("swag_anneal_strategy", "linear"))
        swag_scheduler = None

        if use_wandb:
            wandb.init(
                project=self.cfg.wandb.project,
                name=self.expdir.replace("logs/", "").replace("/", "_"),
                entity=os.environ.get("WANDB_ENTITY", None),
                config=dict(self.cfg),
            )

        self.model.train()
        dataloader = cycle(self.trainloader)
        for step in trange(max_steps, desc="Step", disable=not self.cfg.pbar):
            if step == swag_start_step and swag_scheduler is None:
                swag_scheduler = SWALR(
                    self.nll_optimizer,
                    anneal_strategy=anneal_strategy,
                    anneal_epochs=swag_anneal_steps,
                    swa_lr=swag_lr,
                )

            batch = next(dataloader)
            batch = move_to_device(batch, self.device)

            self.nll_optimizer.zero_grad()
            inputs, labels, _ = batch
            logits = self.compute_logits(inputs)
            log_probs = torch.log_softmax(logits, dim=-1)
            B, num_samples, num_classes = logits.shape
            labels_exp = labels.unsqueeze(-1).expand(B, num_samples)
            acc = (log_probs.argmax(dim=-1) == labels_exp).float().mean()
            nll_loss = torch.nn.functional.nll_loss(
                log_probs.view(B * num_samples, num_classes),
                labels_exp.reshape(B * num_samples),
                reduction="mean",
            )
            nll_loss.backward()
            self.nll_optimizer.step()

            if step < swag_start_step:
                self.nll_scheduler.step()
            else:
                swag_scheduler.step()
                if (step - swag_start_step) % collect_freq == 0 or step == max_steps - 1:
                    self.collect_swag_snapshot()

            log = {
                "train/nll_loss": nll_loss.item(),
                "train/acc": acc.item(),
                "train/nll_lr": self.nll_optimizer.param_groups[0]["lr"],
                "train/swag_n_models": self._swag_state["n_models"],
            }
            if use_wandb:
                wandb.log(log)

        del dataloader
        if self._swag_state["n_models"] == 0:
            self.collect_swag_snapshot()
        self.set_mean_weights()

        if use_wandb:
            wandb.finish()
        if save:
            self.save_model()
