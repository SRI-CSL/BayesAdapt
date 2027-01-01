"""Offline SWAG checks, including real PEFT wrapping on a tiny transformer."""

import pytest
import torch
from hydra import compose, initialize
from hydra.utils import instantiate
from torch import nn
from transformers import LlamaConfig, LlamaForCausalLM

from bayesadapt.swag import SWAG
from bayesadapt.trainers.trainer import Trainer


def test_joint_draw_and_online_moments():
    p, q = nn.Parameter(torch.zeros(1)), nn.Parameter(torch.zeros(1))
    s = SWAG([("p", p), ("q", q)], max_rank=2)
    for i in range(3):
        with torch.no_grad():
            p.fill_(i)
            q.fill_(2 * i)
        s.collect()
    torch.testing.assert_close(s.mean, torch.tensor([1., 2.]))
    torch.testing.assert_close(s.m2 / s.count, torch.tensor([2., 8.]) / 3)
    # Deviations from the running mean at snapshots 2 and 3.
    D = torch.tensor([[0.5, 1.], [1., 2.]])
    torch.testing.assert_close(torch.stack(list(s.deviations)), D)
    g = torch.Generator().manual_seed(17)
    noise = torch.tensor([2 / 3, 8 / 3]).sqrt() * torch.randn(2, generator=g)
    noise += D.T @ torch.randn(2, generator=g)
    draw = s.sample(generator=g.manual_seed(17))
    torch.testing.assert_close(draw, s.mean + noise / (2 ** 0.5))
    with pytest.raises(RuntimeError, match="interrupt"):
        with s.sampled_weights(0):
            assert p.item() == 1 and q.item() == 2
            raise RuntimeError("interrupt")
    assert p.item() == 2 and q.item() == 4


def test_diagonal_swag_and_checkpoint_order():
    m = nn.Linear(1, 2)
    s = SWAG(m.named_parameters(), max_rank=0)
    s.collect()
    with pytest.raises(ValueError, match="two"):
        s.sample()
    s.collect()
    assert len(s.deviations) == 0
    torch.testing.assert_close(s.sample(), s.mean)
    other = SWAG(reversed(list(m.named_parameters())), max_rank=0)
    with pytest.raises(ValueError, match="order"):
        other.load_state_dict(s.state_dict())


def test_diagonal_sample_restores_original_precision():
    p = nn.Parameter(torch.tensor([1.], dtype=torch.float64))
    s = SWAG([("p", p)], max_rank=0)
    s.collect()
    with torch.no_grad():
        p.fill_(3.00000000001)
    s.collect()
    original = p.detach().clone()
    with s.sampled_weights(1, torch.Generator().manual_seed(0)):
        expected = 2 + torch.randn(1, generator=torch.Generator().manual_seed(0))
        torch.testing.assert_close(p.float(), expected)
    assert torch.equal(original, p)


def test_insufficient_snapshot_schedule(monkeypatch):
    with initialize(config_path="../conf", version_base=None):
        cfg = compose(config_name="default", overrides=["+experiment=b_lora_xs", "optim.max_train_steps=99"])
    monkeypatch.setattr(Trainer, "__init__", lambda self, cfg: setattr(self, "cfg", cfg))
    trainer = instantiate(cfg.trainer, cfg=cfg)
    with pytest.raises(ValueError, match="two SWAG snapshots"):
        trainer.load_optimizer()


@pytest.mark.parametrize("xs", [True, False])
def test_trainer_round_trip(xs, tmp_path, monkeypatch):
    overrides = ["+experiment=b_lora_xs"] if xs else ["+lora=default", "trainer=swag", "optim=lora_xs"]
    overrides += ["optim.max_train_steps=4", "trainer.interval=1", "samples.test.backbone=3"]
    with initialize(config_path="../conf", version_base=None):
        cfg = compose(config_name="default", overrides=overrides)

    def tiny_model(self):
        torch.manual_seed(2)
        config = LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32,
                             num_attention_heads=2, num_hidden_layers=1, use_cache=False)
        self._model = LlamaForCausalLM(config)
        self._model.lm_head = nn.Linear(16, 3, bias=False)

    def init(self, cfg):
        self.cfg = cfg
        self.device = torch.device("cpu")
        self._model = None

    monkeypatch.setattr(Trainer, "__init__", init)
    monkeypatch.setattr(Trainer, "expdir", tmp_path)
    monkeypatch.setattr(Trainer, "load_model", tiny_model)
    trainer = instantiate(cfg.trainer, cfg=cfg)
    trainer.load_optimizer()
    trainer.model.train()
    inputs = {"input_ids": torch.tensor([[1, 2, 3], [1, 5, 4]]), "num_choices": torch.tensor([2, 3])}
    for step in range(4):
        trainer.train_step((inputs, torch.tensor([0, 1]), [0, 1]))
        assert trainer.posterior.count == max(0, step - 1)
    if xs:
        assert trainer.posterior.mean.numel() == 2 * 8**2
    else:
        assert any("lora_B" in k for k in trainer.posterior.parameters)
    trainer.model.eval()
    trainer.save_model()
    saved = {k: p.clone() for k, p in trainer.posterior.parameters.items()}
    with torch.inference_mode():
        torch.manual_seed(7)
        expected = trainer.compute_logits(inputs)
        assert expected.shape == (2, 3, 3)
        assert torch.all(expected[0, :, 2] == torch.finfo(expected.dtype).min)
        assert not torch.equal(expected[1, 0], expected[1, 1])
        for k, p in trainer.posterior.parameters.items():
            torch.testing.assert_close(p, saved[k])
        cfg.load_pretrained_checkpoint = xs
        loaded = instantiate(cfg.trainer, cfg=cfg)
        loaded.load_posterior()
        loaded.model.eval()
        torch.manual_seed(7)
        torch.testing.assert_close(loaded.compute_logits(inputs), expected)
