import torch
import torch.nn.functional as F
from hydra.utils import instantiate

from bayesadapt.lorawrappers.clora import ContextualLoraWrapper
from .trainer import Trainer


class ContextualVITrainer(Trainer):
    """Optimize both parameter groups using the same input-dependent VI loss."""

    def load_optimizer(self):
        self.context_layers = [
            layer for layer in self.model.modules() if isinstance(layer, ContextualLoraWrapper)
        ]
        if not self.context_layers:
            raise ValueError("Contextual VI requires a contextual LoRA wrapper")

        if self.cfg.optim.kl_reduction not in ("mean", "sum"):
            raise ValueError("kl_reduction must be 'mean' or 'sum'")

        context_params = {p for layer in self.context_layers for p in layer.contextual_parameters()}
        adapter, context = [], []
        for p in self.model.parameters():
            if p.requires_grad:
                group = context if p in context_params else adapter
                group.append(p)

        self.nll_optimizer = instantiate(
            self.cfg.optim.nll_optimizer, adapter, weight_decay=self.cfg.optim.weight_decay
        )
        self.context_optimizer = instantiate(self.cfg.optim.context_optimizer, context)
        self.nll_scheduler = instantiate(self.cfg.optim.nll_scheduler, self.nll_optimizer)
        self.context_scheduler = instantiate(self.cfg.optim.context_scheduler, self.context_optimizer)

        self.kl_scheduler = instantiate(
            self.cfg.optim.kl_scheduler, num_samples=len(self.trainloader.dataset)
        )

    def train_step(self, batch):
        self.nll_optimizer.zero_grad()
        self.context_optimizer.zero_grad()
        inputs, labels, _ = batch
        for layer in self.context_layers:
            layer.clear_kl()
        try:
            logits = self.compute_logits(inputs)
            # Each backbone draw can feed several head draws. Weight layers equally.
            layer_kls = torch.stack([layer.kl_div for layer in self.context_layers])
            kl = layer_kls.mean() if self.cfg.optim.kl_reduction == "mean" else layer_kls.sum()
        finally:
            for layer in self.context_layers:
                layer.clear_kl()

        targets = labels[:, None].expand(-1, logits.size(1))
        nll = F.cross_entropy(logits.float().transpose(1, 2), targets)
        weight = self.kl_scheduler.get_weight()
        kl_loss = self.cfg.optim.kl_scale * weight * kl
        loss = self.cfg.optim.nll_scale * nll + kl_loss
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite contextual VI loss")

        loss.backward()
        self.nll_optimizer.step()
        self.context_optimizer.step()
        self.nll_scheduler.step()
        self.context_scheduler.step()
        self.kl_scheduler.step()

        return {
            "train/nll_loss": nll.item(),
            "train/kl_loss": kl_loss.item(),
            "train/elbo": loss.item(),
            "train/acc": (logits.argmax(-1) == targets).float().mean().item(),
            "train/nll_lr": self.nll_optimizer.param_groups[0]["lr"],
            "train/context_lr": self.context_optimizer.param_groups[0]["lr"],
        }
