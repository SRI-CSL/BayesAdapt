import pytest
import torch
from torch import nn

from bayesadapt.seq_lora.posterior import compress, fit_modules, kalman_filter, project_slice_stats
from bayesadapt.seq_lora.predictive import draw_deltas, sample_logits, select_tau


@pytest.mark.parametrize("compressed", [False, True])
def test_projection_matches_dense_kronecker(compressed):
    gen = torch.Generator().manual_seed(7)
    root = torch.randn(3, 6, 2, generator=gen, dtype=torch.double)
    h = root @ root.mT
    g = torch.randn(3, 2, 2, generator=gen, dtype=torch.double)
    g = g @ g.mT
    gradients = torch.randn(3, 2, 6, generator=gen, dtype=torch.double)
    left, right, precision, locations = project_slice_stats(
        g, root if compressed else h, gradients, 4, 0.01
    )
    basis = torch.einsum('ik,jk->ijk', left, right).flatten(0, 1)
    for t in range(3):
        dense = torch.kron(g[t], h[t])
        projected = basis.T @ dense @ basis + 0.01 * torch.eye(4, dtype=torch.double)
        torch.testing.assert_close(projected, precision[t])
        torch.testing.assert_close(projected @ locations[t], -basis.T @ gradients[t].flatten())
    reduced = compress(h[0], 2, gen)
    torch.testing.assert_close(reduced @ reduced.T, h[0])


def test_zero_drift_matches_pooled_laplace():
    h = torch.tensor([[[2., .1], [.1, 1.]], [[3., .5], [.5, 2.]]], dtype=torch.double)
    z = torch.tensor([[1., -1.], [0., 2.]], dtype=torch.double)
    mean, cov = kalman_filter(h, z, process_var=0.)
    target = torch.linalg.inv(torch.eye(2) + h.sum(0))
    torch.testing.assert_close(cov, target)
    torch.testing.assert_close(mean, target @ torch.einsum("tij,tj->i", h, z))
    forward = kalman_filter(h, z, 1.)[0]
    reverse = kalman_filter(h.flip(0), z.flip(0), 1.)[0]
    assert not torch.allclose(forward, reverse)


def test_posterior_draws_restore_weights_on_exception():
    model = nn.Sequential(nn.Linear(3, 2, bias=False))
    stats = {"0": (torch.eye(2), torch.eye(3), torch.ones(2, 3))}
    posterior = fit_modules([stats], dimension=5)
    deltas = draw_deltas(posterior, 3, 42, "cpu")
    original = model[0].weight.detach().clone()
    x = {"input": torch.ones(2, 3)}
    torch.testing.assert_close(sample_logits(model, x, deltas, 0), model(**x)[:, None])
    logits = sample_logits(model, x, deltas, .5)
    assert logits.shape == (2, 3, 2) and logits.std(1).mean() > 0
    assert torch.equal(original, model[0].weight)
    with pytest.raises(RuntimeError):
        sample_logits(model, {"input": torch.ones(2, 4)}, deltas, 1)
    assert torch.equal(original, model[0].weight)


def test_tau_training_kl():
    assert select_tau(lambda t: 0.8*t**2) == pytest.approx(.25)
    assert select_tau(lambda t: .001*t) == 1


def test_fit_and_reload_from_map(tmp_path, monkeypatch):
    from copy import deepcopy
    from hydra import initialize, compose
    from hydra.utils import get_class
    from transformers import LlamaConfig, LlamaForCausalLM
    from torch.utils.data import DataLoader

    torch.manual_seed(1)
    base = LlamaForCausalLM(LlamaConfig(
        vocab_size=32, hidden_size=16, intermediate_size=32,
        num_attention_heads=2, num_hidden_layers=1, use_cache=False,
    ))
    base.lm_head = nn.Linear(16, 4, bias=False)

    class Dataset:
        def __len__(self):
            return 8

        def __getitem__(self, i):
            return {"input_ids": torch.tensor([1, i + 2]), "num_choices": 2 + i % 3}, i % 2, i

    def make_trainer(experiment, *args):
        with initialize(config_path="../conf", version_base=None):
            cfg = compose(config_name="default", overrides=[f"+experiment={experiment}", *args])
        cls = get_class(cfg.trainer._target_)
        monkeypatch.setattr(cls, "expdir", tmp_path)
        t = cls.__new__(cls)
        t.cfg = cfg
        t.device = torch.device("cpu")
        t._model = deepcopy(base)
        t.load_lora()
        dataset = Dataset()
        if experiment == "scienceqa_map":
            dataset.curriculum_levels = [3, 2] * 4
        t.trainloader = DataLoader(dataset, batch_size=4, **t.train_sampling(dataset))
        return t

    anchor = make_trainer("scienceqa_map", "optim.max_train_steps=2")
    assert [i % 2 for i in anchor.trainloader.sampler] == [1] * 4 + [0] * 4
    anchor.train(use_wandb=False)
    args = ["seq_lora", f"lora.checkpoint={tmp_path}", "optim.n_slices=2",
            "samples.test.backbone=3", "optim.filter.dimension=4"]
    seq = make_trainer(*args)
    # Exercise the generic partition path on a dataset without prompts.
    seq.train()
    inputs, _, _ = next(iter(seq.trainloader))
    scores = seq.compute_logits(inputs)
    assert scores.shape == (4, 3, 4)
    assert torch.isfinite(seq.predictive_log_probs(scores)).all()
    assert torch.equal(scores, make_trainer(*args).compute_logits(inputs))
    for k, p in seq.model.named_parameters():
        assert torch.equal(p, anchor.model.get_parameter(k))
    bad = make_trainer(*args)
    with torch.no_grad():
        next(p for p in bad.model.parameters() if p.requires_grad).add_(1)
    with pytest.raises(ValueError, match="different MAP"):
        bad.compute_logits(inputs)


def test_roundoff_in_curvature_keeps_filter_positive():
    # A small negative eigenvalue can be amplified by a large input factor.
    g = torch.tensor([[[1., 0.], [0., -2e-7]], [[1., 0.], [0., .25]]], dtype=torch.double)
    h = 1e6 * torch.ones(2, 1, 1, dtype=torch.double)
    grad = torch.ones(2, 2, 1, dtype=torch.double)
    _, _, precision, locations = project_slice_stats(g, h, grad, 2, 1e-4)
    assert torch.linalg.eigvalsh(precision[0])[0].item() == pytest.approx(1e-4)
    torch.testing.assert_close(precision[1], g[1] * 1e6 + 1e-4 * torch.eye(2, dtype=torch.double))
    mean, cov = kalman_filter(precision, locations, 1.)
    assert torch.isfinite(mean).all()
    torch.linalg.cholesky(cov)
