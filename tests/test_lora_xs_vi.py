import pytest
import torch
from hydra import compose, initialize
from hydra.utils import instantiate
from peft import LoraConfig, get_peft_model
from torch import nn
from torch.distributions import Normal, kl_divergence

from bayesadapt.lorawrappers.viwrapper import VILoraWrapper


@pytest.fixture
def layer():
    with initialize(config_path="../conf", version_base=None):
        cfg = compose(config_name="default", overrides=["+experiment=lora_xs_vi_slake"])
    assert cfg.trainer._target_ == "bayesadapt.trainers.VITrainer"
    model = nn.Sequential(nn.Linear(10, 8, bias=False))
    peft = get_peft_model(model, LoraConfig(r=8, target_modules=["0"]))
    return instantiate(cfg.lora.wrapper)(peft.base_model.model[0])


def test_xs_vi_kl_and_gradients(layer):
    assert isinstance(layer, VILoraWrapper)
    core = layer.lora_R.default
    assert {p for p in layer.parameters() if p.requires_grad} == {core.weight, core.log_std}
    assert core.log_std.shape == core.weight.shape == (8, 8)
    with torch.no_grad():
        core.weight.normal_()
        core.log_std.uniform_(-5, -1)
    q = Normal(core.weight, core.log_std.exp())
    torch.testing.assert_close(layer.kl_div, kl_divergence(q, Normal(0., 0.2)).sum())
    layer(torch.randn(3, 4, 10)).sum().backward()
    for p in core.parameters():
        assert torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0


def test_xs_vi_draw_is_shared_and_mean_is_deterministic(layer):
    layer.eval()
    x = torch.randn(1, 1, 10).expand(2, 4, -1)
    y = layer(x)
    torch.testing.assert_close(y, y[:1, :1].expand_as(y))
    assert not torch.equal(y, layer(x))
    layer.sample(False)
    core = layer.lora_R.default
    z = layer.lora_A.default(x)
    expected = layer.base_layer(x) + layer.scaling["default"] * layer.lora_B.default(z @ core.weight.T)
    torch.testing.assert_close(layer(x), expected)
    torch.testing.assert_close(layer(x), layer(x))
