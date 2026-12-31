"""Train a MAP adapter in curriculum order with gradient accumulation."""

import torch
import torch.nn.functional as F
from transformers import get_linear_schedule_with_warmup

from bayesadapt.datasets.curriculum import curriculum_order
from .trainer import Trainer


class CurriculumTrainer(Trainer):
    def train_sampling(self, dataset):
        return {
            "sampler": curriculum_order(dataset, self.cfg.seed),
            "drop_last": len(dataset) >= self.cfg.optim.batch_size,
        }

    def load_optimizer(self):
        self.model.config.use_cache = False
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        self.nll_optimizer = torch.optim.AdamW(
            self.params, lr=self.cfg.optim.nll_optimizer.lr, weight_decay=self.cfg.optim.weight_decay,
        )
        steps = self.cfg.optim.max_train_steps
        self.nll_scheduler = get_linear_schedule_with_warmup(
            self.nll_optimizer, int(steps * self.cfg.optim.warmup_ratio), steps,
        )

    def next_train_batch(self, dataloader):
        next_batch = super().next_train_batch
        return [next_batch(dataloader) for _ in range(self.cfg.optim.grad_accum_steps)]

    def train_step(self, batches):
        self.nll_optimizer.zero_grad(set_to_none=True)
        loss = 0.
        for inputs, labels, _ in batches:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                logits = self.compute_logits(inputs)[:, 0].float()
            nll = F.cross_entropy(logits, labels) / len(batches)
            nll.backward()
            loss += nll.detach()
        torch.nn.utils.clip_grad_norm_(self.params, 1.0)
        self.nll_optimizer.step()
        self.nll_scheduler.step()
        return {"train/nll_loss": loss.item(), "train/nll_lr": self.nll_scheduler.get_last_lr()[0]}
