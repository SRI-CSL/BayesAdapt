import json
import math
import os
import random
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import wandb
from hydra.errors import InstantiationException
from hydra.utils import instantiate
from torch.utils.data import DataLoader, Subset
from torchmetrics.functional import accuracy, calibration_error
from tqdm import trange

from bayesadapt.lorawrappers import VILoraWrapper
from bayesadapt.utils import average_log_probs, brier_score, cycle, move_to_device


def compute_classification_metrics(
    logits: torch.Tensor,
    labels: torch.Tensor,
    num_classes: int,
) -> Dict[str, float]:
    """Compute BAG classification & calibration metrics from (N, S, C) or (N, C) logits."""
    if logits.ndim == 2:
        logits = logits.unsqueeze(1)
    logits64 = logits.to(torch.float64)
    labels = labels.long()
    logprobs = average_log_probs(logits64)
    probs = torch.exp(logprobs)
    preds = logprobs.argmax(dim=-1)
    metric_kwargs = {"task": "multiclass", "num_classes": num_classes}
    return {
        "ACC": accuracy(preds, labels, **metric_kwargs).item(),
        "BalancedACC": accuracy(preds, labels, average="macro", **metric_kwargs).item(),
        "ECE": calibration_error(probs, labels, n_bins=15, **metric_kwargs).item(),
        "NLL": F.nll_loss(logprobs, labels, reduction="mean").item(),
        "Brier": brier_score(probs, labels).item(),
    }


def fit_temperature_bma(
    val_logits: torch.Tensor,
    val_labels: torch.Tensor,
    init_temp: float = 1.5,
    lr: float = 0.1,
    max_iter: int = 50,
    min_temp: float = 1e-2,
    max_temp: float = 100.0,
) -> Tuple[float, float, float]:
    """Fit a scalar temperature T > 0 on validation logits (N, S, C) or (N, C) via L-BFGS.

    Minimizes the NLL of the BMA predictive distribution average_log_probs(logits / T).
    Returns (temperature, nll_before, nll_after).
    """
    if val_logits.ndim == 2:
        val_logits = val_logits.unsqueeze(1)
    logits64 = val_logits.detach().to(dtype=torch.float64, device="cpu")
    labels = val_labels.detach().long().to(device="cpu")

    with torch.no_grad():
        nll_before = F.nll_loss(average_log_probs(logits64), labels, reduction="mean").item()

    log_temp = nn.Parameter(torch.tensor(math.log(max(init_temp, min_temp)), dtype=torch.float64))
    log_min, log_max = math.log(min_temp), math.log(max_temp)

    optimizer = torch.optim.LBFGS(
        [log_temp],
        lr=lr,
        max_iter=max_iter,
        line_search_fn="strong_wolfe",
    )

    def closure():
        optimizer.zero_grad()
        temp = torch.exp(log_temp.clamp(log_min, log_max))
        loss = F.nll_loss(average_log_probs(logits64 / temp), labels, reduction="mean")
        loss.backward()
        return loss

    optimizer.step(closure)

    with torch.no_grad():
        temp_val = float(torch.exp(log_temp.clamp(log_min, log_max)).item())
        nll_after = F.nll_loss(average_log_probs(logits64 / temp_val), labels, reduction="mean").item()

    # Safety fallback: never return a worse temperature than T=1.0
    if not math.isfinite(nll_after) or nll_after > nll_before:
        return 1.0, nll_before, nll_before
    return temp_val, nll_before, nll_after


class ValCalibrationMixin:
    """Opt-in mixin providing validation checkpoint selection and post-hoc BMA temperature scaling.

    Controlled by `cfg.val_calib` (completely inactive if absent or `val_calib.enabled=false`).
    Raw uncalibrated metrics in `evaldir/metrics.json` are never altered; calibrated metrics are
    saved alongside them in `evaldir/metrics_val_calibrated.json`.
    """

    def _val_calib_cfg(self):
        return self.cfg.get("val_calib", None)

    @property
    def _val_calib_enabled(self) -> bool:
        vc = self._val_calib_cfg()
        return bool(vc is not None and vc.get("enabled", False))

    def _build_val_loader(self) -> Optional[DataLoader]:
        if getattr(self, "_cached_val_loader", None) is not None:
            return self._cached_val_loader

        vc = self._val_calib_cfg()
        if not self._val_calib_enabled:
            return None

        val_dataset = None
        try:
            val_dataset = instantiate(self.cfg.train_dataset, split="validation")
        except (ValueError, KeyError, InstantiationException) as exc:
            ratio = float(vc.get("fallback_split_ratio", 0.15))
            if ratio <= 0.0:
                return None
            print(f"[ValCalib] Native validation split unavailable ({exc}); using {ratio:.0%} fallback train split.")
            base_ds = self.trainloader.dataset
            n_total = len(base_ds)
            n_val = max(1, int(round(n_total * ratio)))
            rng = random.Random(int(vc.get("val_seed", 0)))
            indices = list(range(n_total))
            rng.shuffle(indices)
            val_indices = indices[:n_val]
            train_indices = indices[n_val:]
            val_dataset = Subset(base_ds, val_indices)
            if hasattr(base_ds, "labels"):
                val_dataset.labels = base_ds.labels
            new_train_ds = Subset(base_ds, train_indices)
            if hasattr(base_ds, "labels"):
                new_train_ds.labels = base_ds.labels
            self.update_dataloaders(train_dataset=new_train_ds)

        max_val = vc.get("max_val_samples", 500)
        if max_val is not None and len(val_dataset) > int(max_val):
            rng = random.Random(int(vc.get("val_seed", 0)))
            indices = list(range(len(val_dataset)))
            rng.shuffle(indices)
            sub = Subset(val_dataset, indices[: int(max_val)])
            if hasattr(val_dataset, "labels"):
                sub.labels = val_dataset.labels
            val_dataset = sub

        eval_bs = self.cfg.get("evaluation_batch_size") or self.cfg.optim.batch_size
        self._cached_val_loader = DataLoader(
            val_dataset,
            batch_size=eval_bs,
            shuffle=False,
            num_workers=0,
            collate_fn=self.build_collate_fn(self.cfg.test_image_transform),
        )
        return self._cached_val_loader

    def _set_vi_sampling(self, status: bool):
        for module in self.model.modules():
            if isinstance(module, VILoraWrapper):
                module.sample(status)

    def _collect_loader_logits_and_labels(
        self,
        dataloader: DataLoader,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        was_training = self.model.training
        self.model.eval()
        orig_bb = self.cfg.samples.test.backbone
        orig_ll = self.cfg.samples.test.last_layer
        if deterministic:
            self._set_vi_sampling(False)
            self.cfg.samples.test.backbone = 1
            self.cfg.samples.test.last_layer = 1
        all_logits, all_labels = [], []
        try:
            for batch in dataloader:
                batch = move_to_device(batch, self.device)
                inputs, labels, _ = batch
                with torch.no_grad():
                    logits = self.compute_logits(inputs)
                all_logits.append(logits.detach().cpu())
                all_labels.append(labels.detach().cpu())
        finally:
            if deterministic:
                self.cfg.samples.test.backbone = orig_bb
                self.cfg.samples.test.last_layer = orig_ll
                self._set_vi_sampling(True)
            if was_training:
                self.model.train()
        return torch.cat(all_logits, dim=0), torch.cat(all_labels, dim=0)

    def _init_val_checkpoint_state(self):
        self._best_val_score = float("inf")
        self._best_lora_state = None
        self._best_val_step = -1
        self._val_temperature = None

    def _maybe_update_val_checkpoint(self, step: int) -> Optional[Dict[str, float]]:
        vc = self._val_calib_cfg()
        if not (self._val_calib_enabled and vc.get("early_stop", False)):
            return None
        eval_per_steps = int(vc.get("eval_per_steps", 250))
        if eval_per_steps <= 0 or (step + 1) % eval_per_steps != 0:
            return None

        val_loader = self._build_val_loader()
        if val_loader is None:
            return None

        val_logits, val_labels = self._collect_loader_logits_and_labels(
            val_loader,
            deterministic=bool(vc.get("early_stop_deterministic", False)),
        )
        metrics = compute_classification_metrics(val_logits, val_labels, len(self.class_ids))
        criterion = str(vc.get("criterion", "nll"))
        acc_thresh = float(vc.get("acc_thresh", 0.0))

        if criterion == "nll":
            score = metrics["NLL"]
        elif criterion == "acc_ece":
            score = (1.0 - metrics["ACC"]) * (metrics["ECE"] * 100.0)
        else:
            raise ValueError(f"Unknown val_calib criterion: {criterion}")

        if metrics["ACC"] >= acc_thresh and score < self._best_val_score:
            self._best_val_score = score
            self._best_val_step = step + 1
            self._best_lora_state = {
                k: v.detach().cpu().clone()
                for k, v in self.model.state_dict().items()
                if "lora_" in k
            }
            print(
                f"[ValCalib] step={step + 1} new best ({criterion}={score:.4f}, "
                f"ACC={metrics['ACC']:.4f}, ECE={metrics['ECE']:.4f}, NLL={metrics['NLL']:.4f})"
            )
        return metrics

    def _restore_best_val_checkpoint(self):
        if getattr(self, "_best_lora_state", None) is not None:
            self.model.load_state_dict(self._best_lora_state, strict=False)
            print(f"[ValCalib] Restored best validation checkpoint from step {self._best_val_step}")

    def train(self, save=True, use_wandb=True):
        vc = self._val_calib_cfg()
        if self._val_calib_enabled:
            # Always construct val_loader BEFORE training so any fallback train/val split
            # holds out validation examples before the model ever sees them.
            self._build_val_loader()
        if not (self._val_calib_enabled and vc.get("early_stop", False)):
            return super().train(save=save, use_wandb=use_wandb)

        self._init_val_checkpoint_state()
        self.load_optimizer()
        if use_wandb:
            wandb.init(
                project=self.cfg.wandb.project,
                name=self.expdir.replace("logs/", "").replace("/", "_"),
                entity=os.environ.get("WANDB_ENTITY", None),
                config=dict(self.cfg),
            )
        self.model.train()
        dataloader = cycle(self.trainloader)
        for step in trange(self.cfg.optim.max_train_steps, desc="Step", disable=not self.cfg.pbar):
            batch = next(dataloader)
            batch = move_to_device(batch, self.device)
            log = self.train_step(batch)
            val_metrics = self._maybe_update_val_checkpoint(step)
            if val_metrics is not None:
                log.update({f"val/{k}": v for k, v in val_metrics.items()})
            if use_wandb:
                wandb.log(log)
        del dataloader
        self._restore_best_val_checkpoint()
        if use_wandb:
            wandb.finish()
        if save:
            self.save_model()

    def _fit_or_get_val_temperature(self) -> Dict[str, float]:
        if getattr(self, "_val_temperature_info", None) is not None:
            return self._val_temperature_info

        vc = self._val_calib_cfg()
        val_loader = self._build_val_loader()
        if val_loader is None:
            return {"temperature": 1.0, "val_nll_before": float("nan"), "val_nll_after": float("nan")}

        temp_mode = str(vc.get("temp_mode", "bma"))
        deterministic = temp_mode == "mean_logit"
        val_logits, val_labels = self._collect_loader_logits_and_labels(
            val_loader,
            deterministic=deterministic,
        )
        temp, nll_before, nll_after = fit_temperature_bma(
            val_logits,
            val_labels,
            init_temp=float(vc.get("init_temp", 1.5)),
            lr=float(vc.get("temp_lr", 0.1)),
            max_iter=int(vc.get("temp_max_iter", 50)),
        )
        self._val_temperature_info = {
            "temperature": temp,
            "temp_mode": temp_mode,
            "val_nll_before": nll_before,
            "val_nll_after": nll_after,
        }
        print(
            f"[ValCalib] Fitted T={temp:.4f} ({temp_mode}): "
            f"val NLL {nll_before:.4f} -> {nll_after:.4f}"
        )
        return self._val_temperature_info

    def _collect_test_labels_by_id(self) -> Dict:
        id_to_label = {}
        for batch in self.testloader:
            _, labels, qids = batch
            for qid, lbl in zip(qids, labels.tolist()):
                id_to_label[qid] = lbl
        return id_to_label

    def evaluate(self, use_train=False, save=True, verbose=True):
        results, logits_dict = super().evaluate(use_train=use_train, save=save, verbose=verbose)
        vc = self._val_calib_cfg()
        if use_train or not (self._val_calib_enabled and vc.get("temp_scale", False)):
            return results, logits_dict

        temp_info = self._fit_or_get_val_temperature()
        temp = temp_info["temperature"]
        id_to_label = self._collect_test_labels_by_id()
        ordered_qids = list(logits_dict.keys())
        test_logits = torch.stack([logits_dict[q] for q in ordered_qids], dim=0)
        test_labels = torch.tensor([id_to_label[q] for q in ordered_qids], dtype=torch.long)

        cal_metrics = compute_classification_metrics(
            test_logits / temp,
            test_labels,
            len(self.class_ids),
        )
        cal_record = {
            "seed": self.cfg.seed,
            **temp_info,
            **cal_metrics,
        }
        if verbose:
            print("[ValCalib] Test calibrated:", cal_record)
        if save:
            os.makedirs(self.evaldir, exist_ok=True)
            cal_path = os.path.join(self.evaldir, "metrics_val_calibrated.json")
            with open(cal_path, "w") as f:
                json.dump([cal_record], f)
                f.write("\n")
        return results, logits_dict
