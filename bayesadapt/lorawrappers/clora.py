from typing import Any

import torch
import torch.nn as nn
from peft.tuners.lora import LoraLayer

from .contextual_vi import (
    ContextualVILoraWrapper,
    bound_scale_param,
    flipout_signs,
    kl_div_gaussian_stable,
    scale_param_to_sigma,
)


class ContextualE(nn.Module):
    """Input-conditioned MLP mapping LoRA-A activations (r) -> (2 * r^2) mean & scale."""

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
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.e2(self.relu(self.e1(x)))


class CLoraWrapper(ContextualVILoraWrapper):
    """C-LoRA (Contextual Low-Rank Adaptation, NeurIPS 2025).

    Inserts an input-conditioned stochastic r x r core matrix E(A x) ~ N(E_m(A x), E_g(A x)^2)
    between lora_A and lora_B, supporting both 3D backbone inputs (B, T, d) and 2D lm_head (B, d).
    """

    def __init__(
        self,
        lora_layer: LoraLayer,
        eps: float = 0.05,
        beta: float = 0.2,
        hidden_dim: int = 64,
        blobsample: bool = True,
        *args: Any,
        **kwargs: Any,
    ):
        super().__init__(lora_layer, eps=eps, beta=beta, blobsample=blobsample, *args, **kwargs)
        self.lora_E = nn.ModuleDict()
        self.adapter_ranks = {}

        for adapter_name in self.active_adapters:
            if adapter_name not in self.lora_A:
                continue
            r = self.lora_A[adapter_name].out_features
            self.adapter_ranks[adapter_name] = r
            device = self.lora_A[adapter_name].weight.device
            dtype = self.lora_A[adapter_name].weight.dtype
            self.lora_E[adapter_name] = ContextualE(
                in_feat=r,
                out_feat=2 * r * r,
                hidden_dim=hidden_dim,
                device=device,
                dtype=dtype,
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
            dropout = self.lora_dropout[active_adapter]
            scaling = self.scaling[active_adapter]
            r = self.adapter_ranks[active_adapter]

            x_cast = x.to(lora_A.weight.dtype)
            lead_shape = x_cast.shape[:-1]

            oA = lora_A(dropout(x_cast))  # (*lead, r)
            E = lora_E(oA)  # (*lead, 2 * r^2)
            em = E[..., : r * r]
            eg = bound_scale_param(E[..., r * r :], self.bayes_eps)
            e_sigma = scale_param_to_sigma(eg, self.bayes_eps)

            if torch.is_grad_enabled():
                kl_terms.append(kl_div_gaussian_stable(em, e_sigma, 0.0, self.bayes_beta))

            emm = em.reshape(*lead_shape, r, r)
            my_output = torch.matmul(emm, oA.unsqueeze(-1)).squeeze(-1)
            result = result + lora_B(my_output).to(result.dtype) * scaling

            if self.blobsample:
                r_E = flipout_signs((*lead_shape, r), x_cast.device, x_cast.dtype)
                s_E = flipout_signs((*lead_shape, r), x_cast.device, x_cast.dtype)

                lora_noise_E = (e_sigma * torch.randn_like(eg)).reshape(*lead_shape, r, r)
                oAn = lora_A(dropout(x_cast)) * r_E
                my_noise = torch.matmul(lora_noise_E, oAn.unsqueeze(-1)).squeeze(-1)
                noise = (my_noise * s_E) @ lora_B.weight.transpose(0, 1)
                result = result + noise.to(result.dtype) * scaling

        if kl_terms:
            self._record_kl(torch.stack(kl_terms).sum())

        return result.to(previous_dtype)
