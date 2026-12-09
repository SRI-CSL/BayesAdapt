from __future__ import annotations

from contextlib import contextmanager
from typing import Callable, Dict, Iterable, List, Optional, Tuple
import zlib

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader

from asdl.core import extend
from asdl.fisher import FisherConfig, get_fisher_maker
from asdl.grad_maker import LOSS_CROSS_ENTROPY
from asdl.matrices import FISHER_EXACT, SHAPE_KRON
from asdl.operations import OP_BATCH_GRADS
import asdl.operations.linear as asdl_linear_ops

from bayesadapt.utils import move_to_device
from .subspace import solve_xhat_from_grad

KronBlock = List[Tensor]


def patch_asdl_linear_batch_grads_weight_dtype() -> None:
    """Make ASDL's Linear.batch_grads_weight safe under mixed bf16/fp32 activations."""
    current = getattr(asdl_linear_ops.Linear.batch_grads_weight, "__name__", "")
    if current == "_seq_lora_safe_batch_grads_weight":
        return

    def _seq_lora_safe_batch_grads_weight(
        module: nn.Module,
        in_data: Tensor,
        out_grads: Tensor,
    ) -> Tensor:
        del module
        if in_data.dtype != out_grads.dtype:
            common_dtype = torch.promote_types(in_data.dtype, out_grads.dtype)
            in_data = in_data.to(common_dtype)
            out_grads = out_grads.to(common_dtype)
        return torch.bmm(out_grads.unsqueeze(2), in_data.unsqueeze(1))

    asdl_linear_ops.Linear.batch_grads_weight = staticmethod(_seq_lora_safe_batch_grads_weight)


patch_asdl_linear_batch_grads_weight_dtype()


class SeqLoraForwardWrapper(nn.Module):
    """BAG-native forward wrapper exposing last-token classification logits for ASDL.

    Works uniformly for both text LLMs (`input_ids`, `attention_mask`) and VLMs
    (`pixel_values`, `image_grid_thw`, etc.).
    """

    def __init__(self, peft_model: nn.Module, force_fp32_output: bool = True):
        super().__init__()
        self.peft_model = peft_model
        self.force_fp32_output = bool(force_fp32_output)

    def forward(self, **inputs) -> Tensor:
        call_kwargs = {k: v for k, v in inputs.items() if k != "labels"}
        call_kwargs["use_cache"] = False
        out = self.peft_model(**call_kwargs)
        logits = out.logits[:, -1, :]
        if self.force_fp32_output:
            logits = logits.to(torch.float32)
        return logits


@contextmanager
def temporarily_select_lora_a_weights(model: nn.Module):
    """Temporarily enable requires_grad only on `lora_A.*.weight` parameters."""
    saved = []
    for name, param in model.named_parameters():
        saved.append((param, bool(param.requires_grad)))
        param.requires_grad = bool("lora_A." in name and name.endswith(".weight"))
    try:
        yield
    finally:
        for param, req_grad in saved:
            param.requires_grad = req_grad


def set_dropout_modules_training(model: nn.Module, enabled: bool) -> None:
    dropout_types = (
        nn.Dropout,
        nn.Dropout1d,
        nn.Dropout2d,
        nn.Dropout3d,
        nn.AlphaDropout,
        nn.FeatureAlphaDropout,
    )
    for module in model.modules():
        if isinstance(module, dropout_types):
            module.train(enabled)


def _trainable_local_param_flags(module: nn.Module) -> Tuple[bool, bool]:
    local_params = {
        name: param
        for name, param in module.named_parameters(recurse=False)
        if param.requires_grad
    }
    if not local_params:
        return False, False
    unsupported = [name for name in local_params if name not in {"weight", "bias"}]
    if unsupported:
        raise ValueError(
            f"Unsupported trainable local parameters for ASDL Kron extraction in "
            f"{module.__class__.__name__}: {unsupported}"
        )
    return ("weight" in local_params), ("bias" in local_params)


def iter_weight_block_module_names(wrapper: nn.Module) -> Iterable[str]:
    for name, module in wrapper.named_modules():
        if not name:
            continue
        has_weight, has_bias = _trainable_local_param_flags(module)
        if not has_weight and not has_bias:
            continue
        normalized_name = name
        if normalized_name.startswith("peft_model."):
            normalized_name = normalized_name[len("peft_model.") :]
        if has_weight:
            yield normalized_name
        if has_bias:
            raise RuntimeError(
                f"Unexpected trainable bias block in ASDL Kron extraction for {normalized_name}."
            )


def _module_kron_blocks(model: nn.Module, total_n: int) -> List[KronBlock]:
    """Extract ASDL Kron blocks onto CPU and clear GPU `module.fisher` buffers immediately."""
    blocks: List[KronBlock] = []
    for module in model.modules():
        stats = getattr(module, "fisher", None)
        if stats is None:
            continue
        has_weight, has_bias = _trainable_local_param_flags(module)
        if not has_weight and not has_bias:
            continue
        kron_stats = getattr(stats, "kron", None)
        if kron_stats is None:
            raise RuntimeError(f"Module {module.__class__.__name__} is missing ASDL Kron statistics.")
        if has_weight:
            p = int(kron_stats.B.numel())
            q = int(kron_stats.A.numel())
            if p == q == 1:
                blocks.append([(kron_stats.B * kron_stats.A).detach().to(device="cpu", dtype=torch.float32)])
            else:
                blocks.append(
                    [
                        kron_stats.B.detach().to(device="cpu", dtype=torch.float32),
                        kron_stats.A.detach().to(device="cpu", dtype=torch.float32).div_(float(total_n)),
                    ]
                )
        if has_bias:
            blocks.append([kron_stats.B.detach().to(device="cpu", dtype=torch.float32)])
        delattr(module, "fisher")
    return blocks


def _add_kron_blocks(total: Optional[List[KronBlock]], batch_blocks: List[KronBlock]) -> List[KronBlock]:
    if total is None:
        return [[factor.detach().clone() for factor in block] for block in batch_blocks]
    for total_block, batch_block in zip(total, batch_blocks):
        for idx, factor in enumerate(batch_block):
            total_block[idx].add_(factor)
    return total


def symmetrize(matrix: Tensor) -> Tensor:
    return 0.5 * (matrix + matrix.T)


def randomized_psd_low_rank_factor(
    matrix: Tensor,
    *,
    target_rank: int,
    tag: str,
    oversample: int = 8,
    n_power_iters: int = 2,
) -> Tensor:
    """Return F such that matrix ~= F F^T using deterministic randomized subspace iteration."""
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"Expected a square PSD matrix, got shape={tuple(matrix.shape)}")

    side = int(matrix.shape[0])
    rank = min(int(target_rank), side)
    if rank <= 0:
        raise ValueError(f"target_rank must be positive, got {target_rank}")
    if rank >= side:
        return symmetrize(matrix)

    sketch_dim = min(side, rank + max(int(oversample), 4))
    work_dtype = matrix.dtype if matrix.dtype in {torch.float32, torch.float64} else torch.float32
    work_matrix = symmetrize(matrix.detach().to(dtype=work_dtype))

    base_seed = int(torch.initial_seed())
    tag_seed = int(zlib.crc32(tag.encode("utf-8")))
    omega_gen = torch.Generator(device="cpu")
    omega_gen.manual_seed((base_seed + tag_seed) % (2 ** 63 - 1))
    omega = torch.randn((side, sketch_dim), generator=omega_gen, dtype=work_dtype).to(
        device=work_matrix.device, non_blocking=True
    )

    Q = torch.linalg.qr(work_matrix @ omega, mode="reduced").Q
    for _ in range(max(int(n_power_iters), 0)):
        Q = torch.linalg.qr(work_matrix @ Q, mode="reduced").Q

    B = symmetrize(Q.T @ work_matrix @ Q)
    evals, evecs = torch.linalg.eigh(B)
    evals = evals[-rank:].clamp_min(0.0)
    evecs = evecs[:, -rank:]
    U = Q @ evecs

    positive = evals > 0
    if not torch.any(positive):
        return torch.zeros((side, 1), device=matrix.device, dtype=work_dtype)
    evals = evals[positive]
    U = U[:, positive]
    factor = U * torch.sqrt(evals).unsqueeze(0)
    return factor.to(device=matrix.device, dtype=work_dtype).contiguous()


def compress_asdl_psd_factor(
    factor: Tensor,
    *,
    n_kfac: Optional[int],
    lr_threshold: int,
    tag: str,
) -> Tensor:
    side = int(factor.shape[0])
    if factor.shape[0] != factor.shape[1]:
        return factor.detach()
    if n_kfac is None or side < int(lr_threshold) or int(n_kfac) >= side:
        return symmetrize(factor.detach())
    return randomized_psd_low_rank_factor(factor, target_rank=int(n_kfac), tag=tag)


def calculate_kronecker_factors(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    n_kfac: Optional[int] = 8,
    lr_threshold: int = 256,
    disable_dropout: bool = True,
) -> Dict[str, Tuple[Tensor, Tensor]]:
    """Extract ASDL exact-GGN K-FAC blocks `(H_factor, G_factor)` for all `lora_A` weights."""
    n_samples = len(loader.dataset)
    if n_samples <= 0:
        raise ValueError("ASDL Kron extraction requires a non-empty dataset.")

    wrapper = SeqLoraForwardWrapper(model, force_fp32_output=True).to(device)
    wrapper.train()
    if disable_dropout:
        set_dropout_modules_training(wrapper, enabled=False)

    with temporarily_select_lora_a_weights(model):
        module_names = list(iter_weight_block_module_names(wrapper))
        if not module_names:
            raise RuntimeError("No trainable LoRA-A weight blocks found for ASDL Kron extraction.")

        kron_total = None
        for batch in loader:
            batch = move_to_device(batch, device)
            inputs, labels, _ = batch
            wrapper.zero_grad(set_to_none=True)
            cfg = FisherConfig(
                fisher_type=FISHER_EXACT,
                loss_type=LOSS_CROSS_ENTROPY,
                fisher_shapes=[SHAPE_KRON],
                data_size=1,
            )
            fisher_maker = get_fisher_maker(wrapper, cfg)
            fisher_maker.setup_model_call(wrapper, **inputs)
            fisher_maker.forward_and_backward()
            kron_batch = _module_kron_blocks(wrapper, total_n=n_samples)
            kron_total = _add_kron_blocks(kron_total, kron_batch)
            del kron_batch, fisher_maker
            wrapper.zero_grad(set_to_none=True)
            if device.type == "cuda":
                torch.cuda.empty_cache()

        if kron_total is None or len(kron_total) != len(module_names):
            raise RuntimeError(
                f"ASDL Kron block mismatch: got {0 if kron_total is None else len(kron_total)} "
                f"for {len(module_names)} LoRA-A modules."
            )

        factors: Dict[str, Tuple[Tensor, Tensor]] = {}
        for module_name, block in zip(module_names, kron_total):
            # ASDL stores [B (output grad cov G), A (input act cov H)]
            h_factor = compress_asdl_psd_factor(
                block[1], n_kfac=n_kfac, lr_threshold=lr_threshold, tag=f"{module_name}:H"
            ).cpu()
            g_factor = compress_asdl_psd_factor(
                block[0], n_kfac=n_kfac, lr_threshold=lr_threshold, tag=f"{module_name}:G"
            ).cpu()
            factors[module_name] = (h_factor, g_factor)
        return factors


def _asdl_batch_gradient(
    model: nn.Module,
    closure: Callable[[], object],
    batch_size: int,
) -> Tensor:
    """Compute per-example flattened gradients across all trainable modules via ASDL."""
    with extend(model, OP_BATCH_GRADS) as cxt:
        closure()
        grads = []
        for module in model.modules():
            g = cxt.batch_grads(module, flatten=True)
            if g is None:
                continue
            if g.shape[0] > batch_size:
                if g.shape[0] % batch_size != 0:
                    raise RuntimeError(
                        f"Per-example grad leading dim {g.shape[0]} not divisible by batch_size {batch_size}"
                    )
                seq_steps = g.shape[0] // batch_size
                grads.append(g.reshape(batch_size, seq_steps, -1).sum(-2))
            else:
                grads.append(g)
        return torch.cat(grads, dim=-1)


def estimate_mu_global_list_from_slice_grads(
    model: nn.Module,
    slice_loaders: List[DataLoader],
    module_names: List[str],
    module_subspace_info: Dict[str, Dict[str, Tensor]],
    module_R_lists: Dict[str, List[Tensor]],
    device: torch.device,
    *,
    n_batches_per_slice: int = 32,
    dtype: torch.dtype = torch.float64,
    disable_dropout: bool = True,
) -> List[Tensor]:
    """Compute per-slice pseudo-observations mu_t = -(H_t^(x))^{-1} g_t^(x) via ASDL batch grads."""
    wrapper = SeqLoraForwardWrapper(model, force_fp32_output=False).to(device)
    wrapper.train()
    if disable_dropout:
        set_dropout_modules_training(wrapper, enabled=False)

    mu_global_list: List[Tensor] = []

    with temporarily_select_lora_a_weights(model):
        asdl_module_names = list(iter_weight_block_module_names(wrapper))
        missing = sorted(set(module_names) - set(asdl_module_names))
        if missing:
            raise RuntimeError(f"ASDL gx module-name mismatch, missing: {missing[:5]}")

        block_slices: Dict[str, slice] = {}
        offset = 0
        for name in asdl_module_names:
            weight = model.get_submodule(name).weight
            numel = int(weight.numel())
            block_slices[name] = slice(offset, offset + numel)
            offset += numel

        cpu = torch.device("cpu")
        for t, loader in enumerate(slice_loaders):
            g_x_parts = [
                torch.zeros(int(module_subspace_info[name]["U_lora"].shape[1]), device=cpu, dtype=dtype)
                for name in module_names
            ]
            n_seen = 0

            for batch in loader:
                if n_seen >= int(n_batches_per_slice):
                    break
                batch = move_to_device(batch, device)
                inputs, labels, _ = batch
                batch_size = int(labels.shape[0])

                def closure():
                    wrapper.zero_grad(set_to_none=True)
                    logits = wrapper(**inputs)
                    loss = F.cross_entropy(logits.float(), labels, reduction="sum")
                    loss.backward()
                    return loss

                batch_grads = _asdl_batch_gradient(wrapper, closure, batch_size=batch_size)
                batch_mean_grad = batch_grads.mean(dim=0).detach().to(device=cpu, dtype=dtype)
                del batch_grads

                for mi, name in enumerate(module_names):
                    grad_block = batch_mean_grad[block_slices[name]]
                    u_lora = module_subspace_info[name]["U_lora"].to(device=cpu, dtype=dtype)
                    g_x_parts[mi] += u_lora.T @ grad_block

                n_seen += 1
                wrapper.zero_grad(set_to_none=True)
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            if n_seen == 0:
                raise RuntimeError(f"Slice {t} loader produced no batches.")

            mu_parts: List[Tensor] = []
            for mi, name in enumerate(module_names):
                g_x_avg = g_x_parts[mi] / float(n_seen)
                R_t = module_R_lists[name][t].to(device=cpu, dtype=dtype)
                mu_parts.append(solve_xhat_from_grad(R_t, g_x_avg))
            mu_global_list.append(torch.cat(mu_parts, dim=0).cpu())

    return mu_global_list
