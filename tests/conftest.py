import os

import pytest


def pytest_addoption(parser):
    parser.addoption("--run-training", action="store_true", help="Run GPU training tests")


@pytest.fixture
def training_gpu(pytestconfig):
    """Give each pytest-xdist worker a different GPU for its training subprocess."""
    if not pytestconfig.getoption("--run-training"):
        pytest.skip("Pass --run-training to train and evaluate models")

    import torch

    count = torch.cuda.device_count()
    if not count:
        pytest.skip("Training requires a CUDA GPU")

    workers = int(os.environ.get("PYTEST_XDIST_WORKER_COUNT", "1"))
    if workers > count:
        pytest.fail(f"Use at most {count} pytest workers for {count} visible GPUs")

    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = visible.split(",") if visible else list(map(str, range(count)))
    worker = os.environ.get("PYTEST_XDIST_WORKER", "gw0")
    return devices[int(worker.removeprefix("gw"))].strip()
