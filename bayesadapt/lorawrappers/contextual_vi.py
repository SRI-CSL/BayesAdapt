import math
from typing import Any, Optional

import torch
from peft.tuners.lora import LoraLayer

from .viwrapper import VILoraWrapper


def kl_div_gaussian_stable(
    mu_q: torch.Tensor,
    sigma_q: torch.Tensor,
    mu_p: float,
    sigma_p: float,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Stable KL(N(mu_q, sigma_q^2) || N(mu_p, sigma_p^2)) computed in float64."""
    mu_q64 = mu_q.to(torch.float64)
    sigma_q64 = sigma_q.to(torch.float64)
    kl = (
        math.log(sigma_p + eps)
        - torch.log(sigma_q64 + eps)
        + (sigma_q64 ** 2 + (mu_q64 - mu_p) ** 2) / (2.0 * (sigma_p ** 2) + eps)
        - 0.5
    )
    return kl.sum()


def bound_scale_param(eg: torch.Tensor, bayes_eps: float) -> torch.Tensor:
    """Apply C-LoRA / GPan-LoRA bounding transform to raw scale outputs."""
    if 0.0 <= bayes_eps < 1.0:
        return torch.sigmoid(eg)
    if 1.0 <= bayes_eps < 2.0:
        return torch.tanh(eg)
    if bayes_eps > 2.0:
        return torch.clamp(eg, min=-1.0, max=1.0)
    return eg


def scale_param_to_sigma(eg: torch.Tensor, bayes_eps: float) -> torch.Tensor:
    """Map bounded scale parameter to positive standard deviation."""
    if bayes_eps < 0.0:
        return torch.log1p(torch.exp(eg))
    return eg ** 2


def flipout_signs(shape, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Sample Rademacher {-1, +1} Flipout sign mask of arbitrary leading shape."""
    return torch.where(
        torch.rand(shape, device=device) < 0.5,
        torch.tensor(-1.0, device=device, dtype=dtype),
        torch.tensor(1.0, device=device, dtype=dtype),
    )


class ContextualVILoraWrapper(VILoraWrapper):
    """Base class for input-conditioned VI LoRA wrappers (C-LoRA, GPan-LoRA).

    Subclasses compute input-conditioned variational parameters during forward() and
    cache the resulting KL tensor in `_cached_kl` when gradients are enabled so that
    `ContextualVITrainer` can differentiate the combined ELBO in a single backward pass.
    """

    def __init__(
        self,
        lora_layer: LoraLayer,
        eps: float = 0.05,
        beta: float = 0.2,
        blobsample: bool = True,
        *args: Any,
        **kwargs: Any,
    ):
        super().__init__(lora_layer, *args, **kwargs)
        self.bayes_eps = float(eps)
        self.bayes_beta = float(beta)
        self.blobsample = bool(blobsample)
        self._cached_kls = []

    def sample(self, status: bool = True):
        if self.training is True and status is False:
            raise ValueError("blobsample should be set to True only during training.")
        self.blobsample = status

    def clear_kl_cache(self):
        self._cached_kls = []

    def _record_kl(self, kl_val: torch.Tensor):
        self._cached_kls.append(kl_val)

    @property
    def kl_div(self) -> torch.Tensor:
        if not self._cached_kls:
            ref = next(self.parameters())
            return ref.new_zeros((), dtype=torch.float64)
        return torch.stack(self._cached_kls).mean()
