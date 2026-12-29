"""CPU checks for the C-LoRA layer. No model or dataset downloads."""

from types import SimpleNamespace

import pytest
import torch
from peft import LoraConfig, get_peft_model
from torch import nn

from bayesadapt.lorawrappers.clora import CLoraWrapper
from bayesadapt.trainers.trainer import Trainer


@pytest.fixture
def layer():
    model = nn.Sequential(nn.Linear(3, 2, bias=False))
    config = LoraConfig(r=2, lora_alpha=4, target_modules=["0"])
    linear = get_peft_model(model, config).base_model.model[0]
    wrapper = CLoraWrapper(linear, hidden_dim=3).double()
    # Nonzero B lets gradients reach A and the contextual network immediately.
    with torch.no_grad():
        for p in wrapper.parameters():
            p.copy_(torch.linspace(-0.4, 0.6, p.numel(), dtype=p.dtype).view_as(p))
    return wrapper


X = torch.tensor([[1., -2., 0.5], [0., 1., 2.]], dtype=torch.float64)

# Reference forward pass and KL from ahra99/c_lora at e706627, using the
# fixture weights, a three-unit hidden layer and a singleton batch dimension.
EXPECTED = torch.tensor([
    [-0.0797783850931677, -0.26775850931677014],
    [0.39443478260869574, 1.5378716356107658],
], dtype=torch.float64)


@pytest.mark.parametrize("x", [X, X.unsqueeze(0)], ids=["classifier", "backbone"])
def test_clora_posterior_mean(layer, x):
    layer.eval()
    layer.sample(False)
    torch.testing.assert_close(layer(x), EXPECTED.reshape(*x.shape[:-1], 2))


def test_clora_kl(layer):
    layer(X)
    assert layer.kl_div.item() == pytest.approx(38.5707945722783)


@torch.no_grad()
def test_clora_sampling(layer):
    # Independent Gaussian entries are invariant to Flipout's sign changes.
    # Check the resulting output moments and independence across tokens.
    layer.eval()
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(7)
        draws = layer(X.expand(4096, -1, -1))

    # Propagate independent entry variances through E @ z and then B.
    z = layer.lora_A.default(X)
    raw_scale = layer.lora_E.default(z).chunk(2, dim=-1)[1]
    variance = raw_scale.sigmoid().pow(4).reshape(2, 2, 2)
    mixed_var = (variance * z.square().unsqueeze(-2)).sum(-1)
    std = layer.scaling["default"] * (mixed_var @ layer.lora_B.default.weight.square().T).sqrt()
    normalized = (draws - EXPECTED) / std
    assert normalized.mean(0).abs().max() < 0.08
    assert (normalized.std(0) - 1).abs().max() < 0.08
    assert (normalized[:, 0] * normalized[:, 1]).mean(0).abs().max() < 0.08


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_clora_gradients(layer, dtype):
    layer.to(dtype)
    output = layer(X.to(dtype))
    assert output.dtype == dtype
    (output.float().square().mean() + 0.01 * layer.kl_div).backward()
    for name, param in layer.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, name
            assert torch.isfinite(param.grad).all(), name
            assert param.grad.abs().sum() > 0, name


def test_clora_checkpoint(layer, tmp_path):
    Trainer.save_model(SimpleNamespace(model=layer, expdir=tmp_path))
    state = torch.load(tmp_path / "state_dict.pt", weights_only=True)
    with torch.no_grad():
        for param in layer.parameters():
            if param.requires_grad:
                param.zero_()
    missing, unexpected = layer.load_state_dict(state, strict=False)
    assert missing == ["base_layer.weight"]
    assert not unexpected
    layer.sample(False)
    torch.testing.assert_close(layer(X), EXPECTED)
    assert layer.kl_div.item() == pytest.approx(38.5707945722783)
