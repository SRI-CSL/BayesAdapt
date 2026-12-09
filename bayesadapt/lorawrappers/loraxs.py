from typing import Any

import torch
import torch.nn as nn
from peft.tuners.lora import LoraLayer

from .lorawrapper import LoraWrapper


class LoRAXSWrapper(LoraWrapper):
    """LoRA-XS wrapper (used by B-LoRA-XS, EMNLP Findings 2025).

    Initializes frozen lora_B = U_r and lora_A = diag(S_r) V_r^T from the truncated SVD
    of the pretrained base_layer weight (clamping r_eff = min(r, out_features, in_features)
    so sliced lm_head layers work seamlessly), and inserts a trainable r_eff x r_eff
    `lora_core` linear mapping between lora_A and lora_B.
    """

    def __init__(
        self,
        lora_layer: LoraLayer,
        core_init_std: float = 1e-5,
        svd_n_iter: int = 10,
        svd_oversample: int = 16,
        exact_svd_threshold: int = 64,
        *args: Any,
        **kwargs: Any,
    ):
        super().__init__(lora_layer, *args, **kwargs)
        self.lora_core = nn.ModuleDict()
        self.adapter_ranks = {}

        base_weight = self._extract_base_weight()
        out_features, in_features = base_weight.shape
        min_dim = min(out_features, in_features)

        for adapter_name in self.active_adapters:
            if adapter_name not in self.lora_A:
                continue
            orig_a = self.lora_A[adapter_name]
            orig_b = self.lora_B[adapter_name]
            r_req = orig_a.out_features
            r_eff = min(r_req, min_dim)
            self.adapter_ranks[adapter_name] = r_eff

            device = orig_a.weight.device
            dtype = orig_a.weight.dtype

            u_r, s_r, vh_r = self._truncated_svd(
                base_weight,
                rank=r_eff,
                n_iter=int(svd_n_iter),
                oversample=int(svd_oversample),
                exact_threshold=int(exact_svd_threshold),
            )

            # Paper-faithful LoRA-XS: B = U_r (out, r_eff), A = diag(S_r) V_r^T (r_eff, in)
            new_a = nn.Linear(in_features, r_eff, bias=False, device=device, dtype=dtype)
            new_b = nn.Linear(r_eff, out_features, bias=False, device=device, dtype=dtype)
            with torch.no_grad():
                new_a.weight.copy_((s_r.unsqueeze(1) * vh_r).to(device=device, dtype=dtype))
                new_b.weight.copy_(u_r.to(device=device, dtype=dtype))
            new_a.weight.requires_grad_(False)
            new_b.weight.requires_grad_(False)

            self.lora_A[adapter_name] = new_a
            self.lora_B[adapter_name] = new_b

            core = nn.Linear(r_eff, r_eff, bias=False, device=device, dtype=dtype)
            nn.init.normal_(core.weight, mean=0.0, std=float(core_init_std))
            core.weight.requires_grad_(True)
            self.lora_core[adapter_name] = core

    def _extract_base_weight(self) -> torch.Tensor:
        w = self.base_layer.weight
        if hasattr(self.base_layer, "quant_state"):
            import bitsandbytes as bnb

            w = bnb.functional.dequantize_4bit(w.data, self.base_layer.quant_state)
        return w.detach().to(torch.float32)

    @staticmethod
    @torch.no_grad()
    def _truncated_svd(
        weight_fp32: torch.Tensor,
        rank: int,
        n_iter: int = 10,
        oversample: int = 16,
        exact_threshold: int = 64,
    ):
        min_dim = min(weight_fp32.shape)
        if min_dim <= exact_threshold or rank >= min_dim:
            u, s, vh = torch.linalg.svd(weight_fp32, full_matrices=False)
            return u[:, :rank], s[:rank], vh[:rank, :]
        q = min(rank + oversample, min_dim)
        u, s, v = torch.svd_lowrank(weight_fp32, q=q, niter=n_iter)
        return u[:, :rank], s[:rank], v[:, :rank].transpose(0, 1)

    def forward(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        previous_dtype = x.dtype
        result = self.base_layer(x, *args, **kwargs)
        for active_adapter in self.active_adapters:
            if active_adapter not in self.lora_A:
                continue
            lora_A = self.lora_A[active_adapter]
            lora_core = self.lora_core[active_adapter]
            lora_B = self.lora_B[active_adapter]
            dropout = self.lora_dropout[active_adapter]
            scaling = self.scaling[active_adapter]

            x_cast = x.to(lora_A.weight.dtype)
            hidden = lora_B(lora_core(lora_A(dropout(x_cast)))) * scaling
            result = result + hidden.to(result.dtype)
        return result.to(previous_dtype)
