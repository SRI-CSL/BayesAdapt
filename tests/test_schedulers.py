import math

import pytest
import torch

from bayesadapt.schedulers import BLoBKLScheduler, BLoBNLLScheduler, KLWeightScheduler, blob_kl_weight


def test_blob_nll_warms_up_then_decays_to_zero():
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=0.1)
    scheduler = BLoBNLLScheduler(optimizer, warmup_ratio=0.5, total_steps=4)

    rates = []
    for _ in range(4):
        rates.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()

    assert rates == pytest.approx([0.05, 0.1, 0.05, 0.0])


@pytest.mark.parametrize("exponential, weights", [
    (True, [2 / 15, 4 / 15, 8 / 15, 2 / 15]),
    (False, [1 / 3] * 4),
])
def test_blob_kl_cycle(exponential, weights):
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=0.1)
    scheduler = BLoBKLScheduler(
        optimizer, warmup_ratio=0, total_steps=8, num_samples=1,
        batch_size=32, gamma=8, use_exponential=exponential,
    )
    kl = KLWeightScheduler(num_samples=1, batch_size=32, gamma=8, use_exponential=exponential)
    for step, weight in enumerate(weights):
        assert kl.get_weight() == scheduler.last_pi
        kl.step()
        assert scheduler.last_pi == pytest.approx(weight)
        assert optimizer.param_groups[0]["lr"] == pytest.approx(0.1 * (1 - step / 8) * weight)
        optimizer.step()
        scheduler.step()


def test_blob_kl_long_cycle():
    assert blob_kl_weight(9999, 10000) == 0.5


@pytest.mark.parametrize("lr", [0.01, 0.2], ids=["blob", "scalabl"])
def test_kl_lr_matches_original_schedule_exactly(lr):
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=lr)
    scheduler = BLoBKLScheduler(
        optimizer, warmup_ratio=0.06, total_steps=5000,
        num_samples=640, batch_size=4, gamma=8.0,
    )
    period = int(100 * (640 ** (math.pi / 8.0)) / 4)
    denom = 2 ** (period + 1) - 1
    assert scheduler.M == period
    assert scheduler.state_dict()["_denom"] == denom
    for step in range(5001):
        linear = step / 300 if step < 300 else (5000 - step) / 4700
        pi = 2 ** ((step % period) + 1) / denom
        assert scheduler.last_pi == pi
        assert optimizer.param_groups[0]["lr"] == lr * (linear * pi)
        optimizer.step()
        scheduler.step()
