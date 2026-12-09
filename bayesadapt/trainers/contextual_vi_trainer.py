import math

import torch
import torch.nn.functional as F
from hydra.utils import instantiate

from bayesadapt.calibration import ValCalibrationMixin
from bayesadapt.lorawrappers.contextual_vi import ContextualVILoraWrapper
from .vi_trainer import VITrainer


class ContextualVITrainer(ValCalibrationMixin, VITrainer):
    """VI trainer for input-conditioned wrappers (C-LoRA, GPan-LoRA).

    Handles activation-dependent KL terms via a single combined backward pass over
    `nll_scale * nll_loss + kl_weight * kl_loss`, avoiding retain_graph overhead while
    preserving upstream disjoint optimization (AdamW on lora_A/B, SGD on lora_E*) or
    optional unified single-optimizer ELBO (`optim.dual_opt=false`).
    """

    def __init__(self, cfg):
        super().__init__(cfg)
        self._kl_step = 1
        self._kl_M = 1

    def _compute_kl_pi(self) -> float:
        use_exp = bool(self.cfg.optim.get("kl_reweighting", True))
        M = max(1, int(self._kl_M))
        if use_exp:
            i = M if (self._kl_step % M == 0) else (self._kl_step % M)
            self._kl_step += 1
            if M <= 1000:
                return float((2 ** i) / (2 ** (M + 1) - 1))
            exp_diff = i - M - 1
            return 0.0 if exp_diff < -1022 else math.ldexp(1.0, exp_diff)
        return 1.0 / M

    def load_optimizer(self, num_training_samples=None):
        if num_training_samples is None:
            num_training_samples = len(self.trainloader.dataset)

        gamma = float(self.cfg.optim.get("kl_gamma", 8.0))
        batch_size = int(self.cfg.optim.batch_size)
        if bool(self.cfg.optim.get("kl_reweighting", True)):
            self._kl_M = max(1, int(100 * (num_training_samples ** (math.pi / gamma)) / batch_size))
        else:
            self._kl_M = max(1, len(self.trainloader))
        self._kl_step = 1

        dual_opt = bool(self.cfg.optim.get("dual_opt", True))
        ctx_patterns = tuple(self.cfg.optim.get("contextual_param_patterns", ["lora_E"]))

        decay_params, no_decay_params, ctx_params = [], [], []
        for n, p in self.model.named_parameters():
            if not p.requires_grad:
                continue
            if dual_opt and any(pat in n for pat in ctx_patterns):
                ctx_params.append(p)
            elif any(nd in n for nd in self.cfg.optim.no_decay):
                no_decay_params.append(p)
            else:
                decay_params.append(p)

        nll_groups = [
            {"params": decay_params, "weight_decay": self.cfg.optim.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ]
        self.nll_optimizer = instantiate(self.cfg.optim.nll_optimizer, nll_groups)
        self.nll_scheduler = instantiate(self.cfg.optim.nll_scheduler, self.nll_optimizer)

        if dual_opt and ctx_params:
            self.kl_optimizer = instantiate(self.cfg.optim.kl_optimizer, ctx_params)
            self.kl_scheduler = instantiate(self.cfg.optim.kl_scheduler, self.kl_optimizer)
        else:
            self.kl_optimizer = None
            self.kl_scheduler = None

    def train_step(self, batch):
        self.nll_optimizer.zero_grad()
        if self.kl_optimizer is not None:
            self.kl_optimizer.zero_grad()

        for module in self.model.modules():
            if isinstance(module, ContextualVILoraWrapper):
                module.clear_kl_cache()

        inputs, labels, _ = batch
        logits = self.compute_logits(inputs)
        log_probs = torch.log_softmax(logits, dim=-1)
        B, num_samples, num_classes = logits.shape
        labels_exp = labels.unsqueeze(-1).expand(B, num_samples)
        acc = (log_probs.argmax(dim=-1) == labels_exp).float().mean()
        nll_vals = F.nll_loss(
            log_probs.view(B * num_samples, num_classes),
            labels_exp.reshape(B * num_samples),
            reduction="none",
        ).reshape(B, num_samples)
        raw_nll = nll_vals.mean()
        nll_scale = float(self.cfg.optim.get("nll_scale", 1.0))
        nll_loss = nll_scale * raw_nll

        kl_divs = []
        for module in self.model.modules():
            if isinstance(module, ContextualVILoraWrapper):
                kl_divs.append(module.kl_div)
                module.clear_kl_cache()

        kl_raw = torch.stack(kl_divs).sum() if kl_divs else raw_nll.new_zeros((), dtype=torch.float64)
        pi = self._compute_kl_pi()
        kl_scale = float(self.cfg.optim.get("kl_scale", 1e-4))
        kl_loss = kl_raw * (pi * kl_scale)

        assert not math.isnan(raw_nll.item()), "NaN encountered in NLL loss"
        assert not math.isnan(kl_loss.item()), "NaN encountered in KL loss"

        total_loss = nll_loss + kl_loss.to(nll_loss.dtype)
        total_loss.backward()

        self.nll_optimizer.step()
        self.nll_scheduler.step()
        if self.kl_optimizer is not None:
            self.kl_optimizer.step()
            self.kl_scheduler.step()

        log = {
            "train/nll_loss": raw_nll.item(),
            "train/kl_loss": kl_loss.item(),
            "train/kl_raw": kl_raw.item(),
            "train/kl_pi": pi,
            "train/elbo": (raw_nll + kl_loss.to(raw_nll.dtype)).item(),
            "train/acc": acc.item(),
            "train/nll_lr": self.nll_optimizer.param_groups[0]["lr"],
        }
        if self.kl_optimizer is not None:
            log["train/kl_lr"] = self.kl_optimizer.param_groups[0]["lr"]
        return log
