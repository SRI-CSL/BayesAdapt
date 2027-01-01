"""CPU tests for fixed subspaces and rank-space adaptation."""

import pytest
import torch
from peft import LoraConfig, get_peft_model
from torch import nn

from bayesadapt.lorawrappers.clora import CLoraWrapper
from bayesadapt.lorawrappers.lora_xs import LoraXSWrapper, freeze_svd_projections


def linear(rank=2):
    model = nn.Sequential(nn.Linear(5, 3, bias=False))
    config = LoraConfig(r=rank, lora_alpha=2 * rank, target_modules=["0"])
    layer = get_peft_model(model, config).base_model.model[0]
    with torch.no_grad():
        layer.base_layer.weight.copy_(torch.tensor([
            [0., 5., 0., 0., 0.],
            [0., 0., 0., 3., 0.],
            [1., 0., 0., 0., 0.],
        ]))
    return layer


def test_xs_projection_orientation_and_rank():
    layer = LoraXSWrapper(linear())
    A = layer.lora_A.default.weight
    B = layer.lora_B.default.weight
    # B is orthonormal. A incorporates the singular values.
    torch.testing.assert_close(B.T @ B, torch.eye(2))
    torch.testing.assert_close(A @ A.T, torch.diag(torch.tensor([25., 9.])))
    truncated = layer.base_layer.weight.clone()
    truncated[-1].zero_()
    torch.testing.assert_close(B @ A, truncated)
    x = torch.randn(2, 4, 5)
    with torch.no_grad():
        layer.lora_R.default.weight.copy_(torch.eye(2))
    torch.testing.assert_close(layer(x), x @ (layer.base_layer.weight + 2 * truncated).T)


def test_xs_only_trains_core():
    layer = LoraXSWrapper(linear())
    core = layer.lora_R.default.weight
    assert [name for name, p in layer.named_parameters() if p.requires_grad] == ["lora_R.default.weight"]
    assert 0 < core.abs().max() < 1e-3
    layer(torch.randn(4, 5)).sum().backward()
    assert torch.isfinite(core.grad).all() and core.grad.abs().sum() > 0


def test_projection_is_independent_of_the_core_and_training_rng():
    layer = CLoraWrapper(linear())
    before = torch.random.get_rng_state()
    freeze_svd_projections(layer)
    assert torch.equal(torch.random.get_rng_state(), before)
    assert set(layer.contextual_parameters()) == {p for p in layer.parameters() if p.requires_grad}
    layer(torch.randn(2, 5)).sum().backward()
    assert layer.lora_E.default[0].weight.grad is not None


def test_rank_cannot_exceed_classifier_dimension():
    with pytest.raises(ValueError, match="rank"):
        LoraXSWrapper(linear(rank=4))


def test_frozen_adapter_stays_frozen():
    layer = LoraXSWrapper(linear().requires_grad_(False))
    assert not any(p.requires_grad for p in layer.parameters())
