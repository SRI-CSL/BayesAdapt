"""Collect exact classification GGN factors using BAG's Laplace backend."""

from contextlib import contextmanager
import zlib

import torch
import torch.nn.functional as F

from bayesadapt.laplace.curvature import AsdlGGN
from bayesadapt.laplace.utils import Kron
from bayesadapt.utils import move_to_device
from .posterior import compress


@contextmanager
def only_lora_a(model):
    layers = {k: v for k, v in model.named_modules()
              if ".lora_A." in k and isinstance(v, torch.nn.Linear)}
    if not layers:
        raise ValueError("Seq-LoRA needs a trained LoRA adapter")
    flags = {p: p.requires_grad for p in model.parameters()}
    training = model.training
    try:
        model.eval().requires_grad_(False)
        for layer in layers.values():
            layer.weight.requires_grad_(True)
        yield layers
    finally:
        model.zero_grad(set_to_none=True)
        for p, flag in flags.items():
            p.requires_grad_(flag)
        model.train(training)


def slice_stats(model, layers, loader, device, *, rank, threshold, gradient_batches, seed):
    """K-FAC uses every batch. Average the first gradient_batches mean CE gradients."""
    backend = AsdlGGN(model, "classification")
    total = Kron.init_from_model(model, device)
    gradients = [torch.zeros_like(m.weight, dtype=torch.float32) for m in layers.values()]
    for i, batch in enumerate(loader):
        inputs, labels, _ = move_to_device(batch, device)
        model.zero_grad(set_to_none=True)
        _, kron, _ = backend.kron(dict(inputs, labels=labels), N=len(loader.dataset))
        if len(kron.kfacs) != len(layers):
            raise ValueError("Expected one K-FAC block per LoRA-A matrix")
        total += kron
        del kron
        if i < gradient_batches:
            model.zero_grad(set_to_none=True)
            F.cross_entropy(model(**inputs).float(), labels).backward()
            for grad, module in zip(gradients, layers.values(), strict=True):
                grad.add_(module.weight.grad.detach())

    stats = {}
    for name, (g, h), grad in zip(layers, total.kfacs, gradients, strict=True):
        if h.size(0) >= threshold and h.size(0) > rank:
            tag = name.removeprefix("model.") + ":H"
            generator = torch.Generator().manual_seed(seed + zlib.crc32(tag.encode()))
            h = compress(h, rank, generator)
        stats[name] = (g.cpu(), h.cpu(), (grad / min(gradient_batches, len(loader))).cpu())
    return stats
