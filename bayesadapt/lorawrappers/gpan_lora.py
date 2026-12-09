from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft.tuners.lora import LoraLayer

from .contextual_vi import (
    ContextualVILoraWrapper,
    bound_scale_param,
    flipout_signs,
    kl_div_gaussian_stable,
    scale_param_to_sigma,
)
from .gpinfuser import KIU


class GPanContextualE(nn.Module):
    """Input-conditioned GELU MLP used in GPan-LoRA for mean and scale heads."""

    def __init__(
        self,
        in_feat: int,
        out_feat: int,
        hidden_dim: int = 64,
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.in_feat = in_feat
        self.out_feat = out_feat
        self.e1 = nn.Linear(in_feat, hidden_dim, device=device, dtype=dtype)
        self.e2 = nn.Linear(hidden_dim, out_feat, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.e2(F.gelu(self.e1(x), approximate="tanh"))


class GPanLoraWrapper(ContextualVILoraWrapper):
    """GPan-LoRA (ICML 2026): Sparse-GP kernel-induced contextual VI LoRA wrapper.

    Projects LoRA-A outputs through a KIU sparse-GP grid basis with residual connection
    and applies input-conditioned Gaussian weights (lora_E mean, lora_E_rho scale).
    Supports both 3D backbone tensors (B, T, d) and 2D lm_head tensors (B, d).
    """

    def __init__(
        self,
        lora_layer: LoraLayer,
        eps: float = 0.05,
        beta: float = 0.2,
        deg: int = 3,
        lengthscale: float = 1.0,
        grid_bounds: Sequence[float] = (-1.0, 1.0),
        hidden_dim: int = 64,
        blobsample: bool = True,
        *args: Any,
        **kwargs: Any,
    ):
        super().__init__(lora_layer, eps=eps, beta=beta, blobsample=blobsample, *args, **kwargs)
        self.lora_E = nn.ModuleDict()
        self.lora_E_rho = nn.ModuleDict()
        self.adapter_ranks = {}

        ref_param = next(self.lora_A.parameters())
        self.lora_gpan = KIU(
            deg=int(deg),
            lengthscale=float(lengthscale),
            grid_bounds=(float(grid_bounds[0]), float(grid_bounds[1])),
            device=ref_param.device,
            dtype=ref_param.dtype,
        )
        self.grid_size = self.lora_gpan.grid_size

        for adapter_name in self.active_adapters:
            if adapter_name not in self.lora_A:
                continue
            r = self.lora_A[adapter_name].out_features
            self.adapter_ranks[adapter_name] = r
            device = self.lora_A[adapter_name].weight.device
            dtype = self.lora_A[adapter_name].weight.dtype
            out_feat = r * r * self.grid_size
            self.lora_E[adapter_name] = GPanContextualE(
                in_feat=r, out_feat=out_feat, hidden_dim=hidden_dim, device=device, dtype=dtype
            )
            self.lora_E_rho[adapter_name] = GPanContextualE(
                in_feat=r, out_feat=out_feat, hidden_dim=hidden_dim, device=device, dtype=dtype
            )

    def forward(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        previous_dtype = x.dtype
        result = self.base_layer(x, *args, **kwargs)
        kl_terms = []

        for active_adapter in self.active_adapters:
            if active_adapter not in self.lora_A:
                continue
            lora_A = self.lora_A[active_adapter]
            lora_B = self.lora_B[active_adapter]
            lora_E = self.lora_E[active_adapter]
            lora_E_rho = self.lora_E_rho[active_adapter]
            dropout = self.lora_dropout[active_adapter]
            scaling = self.scaling[active_adapter]
            r = self.adapter_ranks[active_adapter]
            grid_size = self.grid_size

            x_cast = x.to(lora_A.weight.dtype)
            lead_shape = x_cast.shape[:-1]

            ax = lora_A(dropout(x_cast))  # (*lead, r)
            em = lora_E(torch.tanh(ax))  # (*lead, r^2 * grid_size)
            e_ax = em.reshape(*lead_shape, r * grid_size, r)

            oa = self.lora_gpan(self.lora_gpan.scale_to_bounds(ax), flat_last_dim=False)
            oa = oa.to(device=e_ax.device, dtype=e_ax.dtype)
            oa = (oa + ax.unsqueeze(-1)).flatten(start_dim=-2)  # (*lead, r * grid_size)
            my_output = (oa.unsqueeze(-2) @ e_ax).squeeze(-2)  # (*lead, r)
            result = result + lora_B(my_output).to(result.dtype) * scaling

            if self.blobsample:
                r_E = flipout_signs((*lead_shape, r * grid_size), x_cast.device, x_cast.dtype)
                s_E = flipout_signs((*lead_shape, r), x_cast.device, x_cast.dtype)

                ax_n = lora_A(dropout(x_cast))
                eg = bound_scale_param(lora_E_rho(torch.tanh(ax_n)), self.bayes_eps)
                e_sigma = scale_param_to_sigma(eg, self.bayes_eps)

                if torch.is_grad_enabled():
                    kl_terms.append(kl_div_gaussian_stable(em, e_sigma, 0.0, self.bayes_beta))

                lora_noise_E = (e_sigma * torch.randn_like(eg)).reshape(
                    *lead_shape, r * grid_size, r
                )
                oan = self.lora_gpan(self.lora_gpan.scale_to_bounds(ax_n), flat_last_dim=False)
                oan = oan.to(device=lora_noise_E.device, dtype=lora_noise_E.dtype) + ax_n.unsqueeze(
                    -1
                )
                oan = oan.flatten(start_dim=-2) * r_E
                noise = ((oan.unsqueeze(-2) @ lora_noise_E).squeeze(-2) * s_E) @ (
                    lora_B.weight.transpose(0, 1)
                )
                result = result + noise.to(result.dtype) * scaling

        if kl_terms:
            self._record_kl(torch.stack(kl_terms).sum())

        return result.to(previous_dtype)
