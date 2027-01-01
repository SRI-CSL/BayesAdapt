"""BAG's mean-field VI variant of LoRA-XS (https://arxiv.org/abs/2405.17604).

This variant learns the Gaussian parameters of the core E during training.
The published B-LoRA-XS experiments use SWAG (see SWAGTrainer).
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .lora_xs import LoraXSWrapper
from .viwrapper import VILoraWrapper


class GaussianCore(nn.Module):
    """One weight draw per forward pass, shared by all examples and tokens."""

    def __init__(self, weight, init_std, prior_std):
        super().__init__()
        self.weight = weight
        self.log_std = nn.Parameter(
            torch.full_like(weight, math.log(init_std)), requires_grad=weight.requires_grad
        )
        self.log_prior_std = math.log(prior_std)
        self.sampling = True

    def forward(self, z):
        E = self.weight
        if self.sampling:
            E = E + self.log_std.exp() * torch.randn_like(E)
        return F.linear(z, E)

    @property
    def kl_div(self):
        # KL(q(E) || N(0, prior_std^2 I)), summed over the r x r core.
        log_ratio = self.log_std - self.log_prior_std
        scaled_mean = self.weight * math.exp(-self.log_prior_std)
        return 0.5 * (scaled_mean.square() + (2 * log_ratio).expm1() - 2 * log_ratio).sum()


class VILoraXSWrapper(LoraXSWrapper, VILoraWrapper):
    def __init__(self, lora_layer, posterior_std=0.01, prior_std=0.2, **kwargs):
        if not all(math.isfinite(s) and s > 0 for s in (posterior_std, prior_std)):
            raise ValueError("Gaussian standard deviations must be positive and finite")
        super().__init__(lora_layer, **kwargs)
        for name, core in self.lora_R.items():
            self.lora_R[name] = GaussianCore(core.weight, posterior_std, prior_std)

    def sample(self, status=True):
        for core in self.lora_R.values():
            core.sampling = status

    @property
    def kl_div(self):
        return torch.stack([self.lora_R[name].kl_div for name in self.active_adapters]).sum()
