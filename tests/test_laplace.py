from types import SimpleNamespace

import torch
from torch import nn

from bayesadapt.laplace import Laplace
from bayesadapt.laplace.curvature import AsdlGGN
from bayesadapt.trainers.laplace_trainer import WrappedModel, sample_logits


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(3, 2, bias=False)

    def forward(self, input_ids):
        return SimpleNamespace(logits=self.linear(input_ids))


def test_asdl_factors_and_jacobian():
    model = WrappedModel(Toy())
    model.output_size = 2
    backend = AsdlGGN(model, "classification")
    x = torch.tensor([[[1., 2., 3.]], [[0., 1., -2.]]])
    y = torch.tensor([0, 1])
    _, kron, logits = backend.kron(dict(input_ids=x, labels=y), N=2)
    out, inputs = kron.kfacs[0]
    probs = logits.softmax(-1)
    torch.testing.assert_close(out, torch.diag(probs.sum(0)) - probs.T @ probs)
    torch.testing.assert_close(inputs, x[:, 0].T @ x[:, 0] / 2)
    jac, _ = backend.jacobians(dict(input_ids=x))
    expected = torch.stack([torch.kron(torch.eye(2), row) for row in x])
    torch.testing.assert_close(jac, expected)


def test_laplace_fits_and_predicts():
    model = WrappedModel(Toy())
    x = torch.randn(3, 2, 3)
    class Loader:
        dataset = range(3)
        def __iter__(self):
            yield {"input_ids": x}, torch.tensor([1, 0, 1]), [0, 1, 2]

    la = Laplace(model, "classification", subset_of_weights="all", hessian_structure="kron")
    la.fit(Loader())
    mu, cov = la._glm_predictive_distribution({"input_ids": x})
    torch.testing.assert_close(mu, model(input_ids=x))
    assert cov.shape == (3, 2, 2)
    assert (torch.linalg.eigvalsh(cov) >= -1e-6).all()
    draws = sample_logits(mu, cov, 50)
    assert draws.shape == (3, 50, 2) and torch.isfinite(draws).all()


def test_accumulated_factors_match_one_batch():
    model = WrappedModel(Toy())
    backend = AsdlGGN(model, "classification")
    x = torch.randn(5, 1, 3)
    y = torch.tensor([1, 0, 1, 0, 1])

    def factors(idx):
        return backend.kron(dict(input_ids=x[idx], labels=y[idx]), N=len(y))[1]

    expected = factors(slice(None))
    running = factors(slice(2))
    ptr = running.kfacs[0][1].data_ptr()
    running += factors(slice(2, None))
    assert running.kfacs[0][1].data_ptr() == ptr
    torch.testing.assert_close(running.kfacs, expected.kfacs)
    assert not hasattr(model.model.linear, "fisher")


def test_jacobians_sum_token_contributions():
    class Pooled(Toy):
        def forward(self, input_ids):
            return SimpleNamespace(logits=self.linear(input_ids).sum(1, keepdim=True))

    model = WrappedModel(Pooled())
    model.output_size = 2
    x = torch.randn(3, 4, 3)
    jac, _ = AsdlGGN(model, "classification").jacobians({"input_ids": x})
    expected = torch.stack([torch.kron(torch.eye(2), row) for row in x.sum(1)])
    torch.testing.assert_close(jac, expected)


def test_linear_batch_gradient_matches_autograd():
    from bayesadapt.laplace.curvature.asdl import batch_gradient

    torch.manual_seed(2)
    first = nn.Linear(5, 5, bias=False)
    model = nn.Sequential(first, nn.Tanh(), first, nn.Linear(5, 3, bias=False))
    inputs = torch.randn(4, 7, 5)
    expected = []
    for x in inputs:
        grads = torch.autograd.grad(model(x).square().sum(), tuple(model.parameters()))
        expected.append(torch.cat([g.flatten() for g in grads]))
    actual = batch_gradient(model, lambda: model(inputs).square().sum().backward(), inputs.shape)
    torch.testing.assert_close(actual, torch.stack(expected))
    assert not first._forward_hooks
