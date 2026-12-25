import pytest
import torch

from bayesadapt.schedulers import BLoBNLLScheduler


def test_blob_nll_warms_up_then_decays_to_zero():
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=0.1)
    scheduler = BLoBNLLScheduler(optimizer, warmup_ratio=0.5, total_steps=4)

    rates = []
    for _ in range(4):
        rates.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()

    assert rates == pytest.approx([0.05, 0.1, 0.05, 0.0])
