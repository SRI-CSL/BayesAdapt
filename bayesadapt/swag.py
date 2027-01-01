"""Joint SWAG posterior over a chosen set of trainable tensors.

Maddox et al., A Simple Baseline for Bayesian Uncertainty in Deep Learning
(https://arxiv.org/abs/1902.02476).
"""

from collections import deque
from contextlib import contextmanager
import math

import torch


class SWAG:
    """Online diagonal moments plus a bounded history of joint deviations."""

    def __init__(self, named_parameters, max_rank=5):
        if max_rank < 0 or max_rank == 1:
            raise ValueError("Use rank 0 for diagonal SWAG or rank >= 2")
        self.parameters = {k: p for k, p in named_parameters if p.requires_grad}
        if not self.parameters:
            raise ValueError("SWAG needs trainable parameters")
        self.count = 0
        self.deviations = deque(maxlen=max_rank)
        self.shapes = [(k, tuple(p.shape)) for k, p in self.parameters.items()]
        self.mean = torch.zeros_like(self._vector(), dtype=torch.float32)
        self.m2 = torch.zeros_like(self.mean)

    def _vector(self):
        return torch.cat([p.detach().reshape(-1) for p in self.parameters.values()])

    @torch.no_grad()
    def collect(self):
        weights = self._vector().float()
        self.count += 1
        diff = weights - self.mean
        self.mean.add_(diff, alpha=1 / self.count)
        centered = weights - self.mean
        self.m2.addcmul_(diff, centered)
        self.deviations.append(centered)

    def sample(self, covariance_scale=0.5, generator=None):
        if self.count < 2:
            raise ValueError("Collect at least two SWAG snapshots before sampling")
        if not math.isfinite(covariance_scale) or covariance_scale < 0:
            raise ValueError("SWAG covariance_scale must be finite and nonnegative")
        if covariance_scale == 0:
            return self.mean
        std = (self.m2 / self.count).clamp_min(0).sqrt()
        noise = std * torch.randn(std.shape, device=std.device, dtype=std.dtype, generator=generator)
        k = len(self.deviations)
        if k:
            # The same coefficients across all layers retain cross-layer covariance.
            coeff = torch.randn(k, device=std.device, dtype=std.dtype, generator=generator)
            noise.addmv_(torch.stack(list(self.deviations), dim=1), coeff, alpha=1 / math.sqrt(k - 1))
        return self.mean + math.sqrt(covariance_scale) * noise

    @torch.no_grad()
    def _copy(self, vector):
        start = 0
        for p in self.parameters.values():
            p.copy_(vector[start:start + p.numel()].view_as(p))
            start += p.numel()

    @contextmanager
    def sampled_weights(self, covariance_scale=0.5, generator=None):
        """Temporarily install one draw without replacing parameter objects."""
        weights = self._vector()
        try:
            self._copy(self.sample(covariance_scale, generator))
            yield
        finally:
            self._copy(weights)

    def state_dict(self):
        return {
            "shapes": self.shapes,
            "count": self.count,
            "mean": self.mean,
            "m2": self.m2,
            "max_rank": self.deviations.maxlen,
            "deviations": list(self.deviations),
        }

    def load_state_dict(self, state):
        if state["shapes"] != self.shapes:
            raise ValueError("SWAG parameter names, order or shapes do not match the model")
        if state["max_rank"] != self.deviations.maxlen:
            raise ValueError("SWAG max_rank differs from checkpoint")
        if len(state["deviations"]) != min(state["count"], state["max_rank"]):
            raise ValueError("Inconsistent SWAG snapshot count")
        if any(v.shape != self.mean.shape for v in (state["mean"], state["m2"], *state["deviations"])):
            raise ValueError("SWAG vector size differs from model")
        self.count = state["count"]
        self.mean.copy_(state["mean"])
        self.m2.copy_(state["m2"])
        self.deviations.clear()
        self.deviations.extend(v.to(self.mean) for v in state["deviations"])
