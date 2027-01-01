"""Fit SWAG to the optimization trajectory of a deterministic adapter.

With LoRA-XS this implements B-LoRA-XS from Marszałek et al.,
Minimal Ranks, Maximum Confidence (https://aclanthology.org/2025.findings-emnlp.66/).
"""

import math
from pathlib import Path

import torch

from bayesadapt.swag import SWAG
from bayesadapt.utils import mask_choices
from .trainer import Trainer


class SWAGTrainer(Trainer):
    def __init__(self, cfg, burn_in, interval, max_rank, covariance_scale):
        if "lora" not in cfg:
            raise ValueError("Select a LoRA adapter before fitting SWAG")
        if not 0 <= burn_in < 1 or not isinstance(interval, int) or interval < 1:
            raise ValueError("SWAG needs burn_in in [0, 1) and a positive snapshot interval")
        if not math.isfinite(covariance_scale) or covariance_scale < 0:
            raise ValueError("SWAG covariance_scale must be finite and nonnegative")
        self.burn_in_steps = int(cfg.optim.max_train_steps * burn_in)
        self.interval = interval
        self.max_rank = max_rank
        self.covariance_scale = covariance_scale
        self.posterior = None
        if cfg.samples.test.last_layer != 1 or cfg.samples.test.backbone < 1:
            raise ValueError("SWAG needs samples.test.backbone >= 1 and samples.test.last_layer=1")
        super().__init__(cfg)

    @property
    def wrapper_name(self):
        return f"swag_{super().wrapper_name}"

    def load_optimizer(self):
        if self.cfg.optim.max_train_steps - self.burn_in_steps < 2 * self.interval:
            raise ValueError("Schedule allows fewer than two SWAG snapshots. Reduce trainer.interval")
        super().load_optimizer()
        self.posterior = SWAG(self.model.named_parameters(), self.max_rank)
        self.step = 0

    def train_step(self, batch):
        log = super().train_step(batch)
        self.step += 1
        elapsed = self.step - self.burn_in_steps
        if elapsed > 0 and elapsed % self.interval == 0:
            self.posterior.collect()
        return log

    def save_model(self):
        torch.save(self.posterior.state_dict(), Path(self.expdir) / "swag.pt")
        super().save_model()

    def load_posterior(self):
        # train_and_evaluate may skip training when a checkpoint already exists.
        # The frozen projections must be restored along with the posterior.
        path = Path(self.expdir)
        if not self.cfg.load_pretrained_checkpoint:
            adapter = torch.load(path / "state_dict.pt", map_location="cpu", weights_only=True)
            self.model.load_state_dict(adapter, strict=False)
        posterior = SWAG(self.model.named_parameters(), self.max_rank)
        state = torch.load(path / "swag.pt", map_location="cpu", weights_only=True)
        posterior.load_state_dict(state)
        self.posterior = posterior

    def evaluate(self, *args, **kwargs):
        if self.posterior is None:
            self.load_posterior()
        return super().evaluate(*args, **kwargs)

    def compute_logits(self, inputs):
        if self.model.training:
            return super().compute_logits(inputs)

        # Recreate the same ensemble for every batch of a given evaluation trial.
        generator = torch.Generator(device=self.device).manual_seed(torch.initial_seed())
        num_choices = inputs.get("num_choices")
        if num_choices is not None:
            inputs = {k: v for k, v in inputs.items() if k != "num_choices"}
        logits = []
        for _ in range(self.cfg.samples.test.backbone):
            with self.posterior.sampled_weights(self.covariance_scale, generator):
                logits.append(self.model.lm_head(self.compute_feats(inputs)))
        return mask_choices(torch.stack(logits, dim=1), num_choices)
