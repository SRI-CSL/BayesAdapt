from types import SimpleNamespace

import pytest
import torch
from hydra import compose, initialize
from hydra.utils import get_class
from transformers import LlamaConfig, LlamaForCausalLM


@pytest.fixture
def trainer(request):
    experiment = getattr(request, "param", "clora")
    with initialize(config_path="../conf", version_base=None):
        cfg = compose(config_name="default", overrides=[f"+experiment={experiment}"])

    # Skip downloading the backbone and data. Use BAG's real PEFT and wrapper setup.
    cls = get_class(cfg.trainer._target_)
    trainer = cls.__new__(cls)
    trainer.cfg = cfg
    trainer.device = torch.device("cpu")
    trainer.trainloader = SimpleNamespace(dataset=range(512))
    config = LlamaConfig(
        vocab_size=32, hidden_size=16, intermediate_size=32,
        num_attention_heads=2, num_hidden_layers=1, use_cache=False,
    )
    trainer._model = LlamaForCausalLM(config).to(trainer.torch_dtype)
    trainer._model.lm_head = torch.nn.Linear(16, 2, bias=False, dtype=trainer.torch_dtype)
    trainer.load_lora()
    trainer.wrap_lora_layers()
    trainer.load_optimizer()
    return trainer


def test_contextual_vi_training(trainer):
    assert trainer.torch_dtype == torch.bfloat16
    assert trainer.quantization_config is None
    assert len(trainer.context_layers) == 3
    adapter = set(trainer.nll_optimizer.param_groups[0]["params"])
    context = set(trainer.context_optimizer.param_groups[0]["params"])
    assert adapter.isdisjoint(context)
    assert adapter | context == {p for p in trainer.model.parameters() if p.requires_grad}

    before = {p: p.detach().clone() for p in adapter | context}
    inputs = {"input_ids": torch.tensor([[1, 4, 8], [1, 3, 5]])}
    batch = (inputs, torch.tensor([0, 1]), ["a", "b"])
    trainer.model.train()
    for _ in range(3):
        log = trainer.train_step(batch)
        assert log["train/elbo"] == pytest.approx(2 * log["train/nll_loss"] + log["train/kl_loss"])
        assert all(layer.kl_div is None for layer in trainer.context_layers)

    assert any(not torch.equal(before[p], p) for p in adapter)
    assert any(not torch.equal(before[p], p) for p in context)
    trainer.model.eval()
    with torch.no_grad():
        assert trainer.compute_logits(inputs).shape == (2, 10, 2)


@pytest.mark.parametrize("trainer", ["clora", "clora_slake"], indirect=True)
def test_multiple_training_draws(trainer, monkeypatch):
    trainer.cfg.samples.train.backbone = 2
    trainer.cfg.samples.train.last_layer = 3
    trainer.trainloader.dataset = range(1)
    trainer.cfg.optim.batch_size = 64
    trainer.load_optimizer()
    trainer.model.train()
    for layer in trainer.context_layers:
        torch.nn.init.normal_(layer.lora_B.default.weight, std=0.1)

    logits, draws = [], []
    compute_logits = trainer.compute_logits

    def capture(inputs):
        result = compute_logits(inputs)
        logits.extend(result.detach().float().unbind(1))
        for layer in trainer.context_layers:
            draws.append([kl.item() for kl in layer._kl_draws])
        return result

    monkeypatch.setattr(trainer, "compute_logits", capture)
    inputs = {"input_ids": torch.tensor([[1, 4, 8], [1, 3, 5]])}
    labels = torch.tensor([0, 1])
    log = trainer.train_step((inputs, labels, ["a", "b"]))

    assert sorted(map(len, draws)) == [2, 2, 6]
    assert len(logits) == 6
    nll = sum(torch.nn.functional.cross_entropy(x, labels).item() for x in logits) / 6
    kl = sum(sum(values) / len(values) for values in draws)
    if trainer.cfg.optim.kl_reduction == "mean":
        kl /= len(draws)
    assert log["train/nll_loss"] == pytest.approx(nll)
    assert log["train/kl_loss"] == pytest.approx(trainer.cfg.optim.kl_scale * 2 / 3 * kl)
    assert all(layer.kl_div is None for layer in trainer.context_layers)


def test_slake_experiment():
    with initialize(config_path="../conf", version_base=None):
        cfg = compose(config_name="default", overrides=["+experiment=clora_slake"])

    assert cfg.hf_model == "Qwen/Qwen3-VL-8B-Instruct"
    assert cfg.train_dataset == cfg.test_dataset
    assert cfg.train_dataset._target_ == "bayesadapt.datasets.slake.SLAKE"
    assert cfg.collate_fn._target_ == "bayesadapt.datasets.collate.vlm_collate_fn"
    assert cfg.lora.wrapper._target_ == "bayesadapt.lorawrappers.clora.CLoraWrapper"
    assert cfg.optim.kl_reduction == "sum"
    assert cfg.optim.batch_size == 8
    assert cfg.optim.context_scheduler == cfg.optim.nll_scheduler
    assert cfg.optim.nll_scheduler.num_training_steps == cfg.optim.max_train_steps == 2000
    assert cfg.samples.test.backbone == 10


def test_kl_reaches_both_parameter_groups(trainer):
    # Isolate the KL contribution at the peak of the weighting cycle.
    trainer.cfg.optim.nll_scale = 0.0
    for _ in range(trainer.kl_scheduler.period - 1):
        trainer.kl_scheduler.step()
    trainer.model.train()
    inputs = {"input_ids": torch.tensor([[1, 4, 8], [1, 3, 5]])}
    log = trainer.train_step((inputs, torch.tensor([0, 1]), ["a", "b"]))
    assert log["train/kl_loss"] > 0
    assert trainer.kl_scheduler.get_weight() == 2 / (2 ** (trainer.kl_scheduler.period + 1) - 1)
    for layer in trainer.context_layers:
        assert layer.lora_A.default.weight.grad.abs().sum() > 0
        assert layer.lora_E.default[-1].weight.grad.abs().sum() > 0
