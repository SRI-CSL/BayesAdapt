import math

import torch
import torch.nn.functional as F

from bayesadapt.calibration import ValCalibrationMixin
from bayesadapt.lorawrappers.inducing_flow import InducingFlowLoraWrapper
from .vi_trainer import VITrainer


class InducingFlowTrainer(ValCalibrationMixin, VITrainer):
    """Trainer for Inducing-Flow Bayesian-LoRA (`sgp`, ICML 2026).

    Matches upstream `train_script.py`:
    - Calls `reset_cache()` on every `InducingFlowLoraWrapper` before each training step
      and before each MC evaluation sample.
    - Optimizes all variational + MAF parameters jointly with a single AdamW optimizer.
    - Supports upstream's label smoothing (0.05), negative entropy bonus (0.05),
      KL weight (0.1 / len(trainloader)), and KL warmup (first 1/3 of steps)—all
      independently toggleable via Hydra overrides.
    """

    def __init__(self, cfg):
        super().__init__(cfg)
        self._step_count = 0

    def _reset_inducing_caches(self):
        for module in self.model.modules():
            if isinstance(module, InducingFlowLoraWrapper):
                module.reset_cache()

    def load_optimizer(self, num_training_samples=None):
        # Joint single AdamW optimization over all trainable parameters (no separate SGD KL opt)
        super(VITrainer, self).load_optimizer(num_training_samples=num_training_samples)
        self._step_count = 0

    def compute_logits(self, inputs):
        if self.model.training:
            backbone_samples = int(self.cfg.samples.train.backbone)
            last_layer_samples = int(self.cfg.samples.train.last_layer)
        else:
            backbone_samples = int(self.cfg.samples.test.backbone)
            last_layer_samples = int(self.cfg.samples.test.last_layer)

        logits = []
        for _ in range(backbone_samples):
            self._reset_inducing_caches()
            feats = self.compute_feats(inputs)
            for _ in range(last_layer_samples):
                logits.append(self.model.lm_head(feats))
        return torch.stack(logits, dim=1)

    def train_step(self, batch):
        self.nll_optimizer.zero_grad(set_to_none=True)
        inputs, labels, _ = batch
        logits = self.compute_logits(inputs)  # calls _reset_inducing_caches() internally
        B, num_samples, num_classes = logits.shape

        logits_flat = logits.reshape(B * num_samples, num_classes)
        labels_flat = labels.unsqueeze(-1).expand(B, num_samples).reshape(B * num_samples)

        label_smoothing = float(self.cfg.optim.get("label_smoothing", 0.05))
        ce_loss = F.cross_entropy(logits_flat, labels_flat, label_smoothing=label_smoothing)

        log_probs = F.log_softmax(logits_flat, dim=-1)
        probs = log_probs.exp()
        entropy = (-(probs * log_probs).sum(dim=-1)).mean()
        acc = (log_probs.argmax(dim=-1) == labels_flat).float().mean()

        max_steps = int(self.cfg.optim.max_train_steps)
        warmup_cfg = self.cfg.optim.get("kl_warmup_steps", None)
        if warmup_cfg is not None:
            kl_warmup_steps = int(warmup_cfg)
        else:
            kl_warmup_steps = int(float(self.cfg.optim.get("kl_warmup_ratio", 1.0 / 3.0)) * max_steps)

        kl_weight = float(self.cfg.optim.get("kl_weight", 0.1))
        entropy_weight = float(self.cfg.optim.get("entropy_weight", 0.05))
        kl_scale = 1.0 / max(1, len(self.trainloader))

        kl_active = self._step_count >= kl_warmup_steps
        if kl_active and kl_weight > 0.0:
            kl_terms = [
                m.kl_div for m in self.model.modules() if isinstance(m, InducingFlowLoraWrapper)
            ]
            kl_raw = torch.stack(kl_terms).sum() if kl_terms else ce_loss.new_zeros(())
            kl_loss = kl_weight * kl_scale * kl_raw
        else:
            kl_raw = ce_loss.new_zeros(())
            kl_loss = ce_loss.new_zeros(())

        total_loss = ce_loss + kl_loss.to(ce_loss.dtype) - entropy_weight * entropy
        assert not math.isnan(total_loss.item()), "NaN encountered in InducingFlowTrainer loss"

        total_loss.backward()
        max_grad_norm = self.cfg.optim.get("max_grad_norm", None)
        if max_grad_norm is not None and float(max_grad_norm) > 0.0:
            torch.nn.utils.clip_grad_norm_(
                [p for p in self.model.parameters() if p.requires_grad], float(max_grad_norm)
            )
        self.nll_optimizer.step()
        self.nll_scheduler.step()
        self._reset_inducing_caches()
        self._step_count += 1

        return {
            "train/nll_loss": ce_loss.item(),
            "train/kl_loss": kl_loss.item(),
            "train/kl_raw": kl_raw.item(),
            "train/entropy": entropy.item(),
            "train/elbo": total_loss.item(),
            "train/acc": acc.item(),
            "train/nll_lr": self.nll_optimizer.param_groups[0]["lr"],
        }
