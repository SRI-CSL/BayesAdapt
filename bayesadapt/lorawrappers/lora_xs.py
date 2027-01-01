"""LoRA-XS with fixed pretrained singular subspaces and a trainable square core.

Bałazy et al., LoRA-XS (https://arxiv.org/abs/2405.17604).
"""

import torch
from torch import nn

from .lorawrapper import LoraWrapper


@torch.no_grad()
def freeze_svd_projections(layer, *, niter=10, seed=42):
    """Set PEFT's input and output projections using a truncated SVD of W.T.

    The input projection includes singular values, as in the authors' encoder.
    This initializer does not depend on how the rank-space update is learned.
    """
    weight = layer.base_layer.weight
    if not weight.is_floating_point() or hasattr(weight, "quant_state") or hasattr(weight, "SCB"):
        raise ValueError("LoRA-XS needs unquantized pretrained weights for SVD")
    if niter < 0:
        raise ValueError("SVD iterations must be nonnegative")
    devices = [weight.device.index] if weight.is_cuda else []
    for name, A in layer.lora_A.items():
        B = layer.lora_B[name]
        r = A.out_features
        if r > min(weight.shape):
            raise ValueError(f"LoRA-XS rank {r} exceeds a dimension of {tuple(weight.shape)}")
        # Use a fixed projection seed without changing the training RNG stream.
        with torch.random.fork_rng(devices=devices):
            torch.random.default_generator.manual_seed(seed)
            if weight.is_cuda:
                torch.cuda.default_generators[weight.device.index].manual_seed(seed)
            W = weight.float()
            _, _, V = torch.svd_lowrank(W.T, q=min(r + 10, *W.shape), niter=niter)
        basis = V[:, :r]
        A.weight.copy_(basis.T @ W)
        B.weight.copy_(basis)
        A.requires_grad_(False)
        B.requires_grad_(False)


class LoraXSWrapper(LoraWrapper):
    def __init__(self, lora_layer, niter=10, seed=42, init_std=1e-5, **kwargs):
        super().__init__(lora_layer, **kwargs)
        trainable = {name: A.weight.requires_grad for name, A in self.lora_A.items()}
        freeze_svd_projections(self, niter=niter, seed=seed)
        self.lora_R = nn.ModuleDict()
        for name, A in self.lora_A.items():
            r = A.out_features
            core = nn.Linear(r, r, bias=False, device=A.weight.device, dtype=A.weight.dtype)
            nn.init.normal_(core.weight, std=init_std)
            core.requires_grad_(trainable[name])
            self.lora_R[name] = core

    def forward(self, x, *args, **kwargs):
        result = self.base_layer(x, *args, **kwargs)
        for name in self.active_adapters:
            if name in self.lora_R:
                A = self.lora_A[name]
                z = A(self.lora_dropout[name](x.to(A.weight.dtype)))
                delta = self.lora_B[name](self.lora_R[name](z))
                result = result + delta.to(result.dtype) * self.scaling[name]
        return result
