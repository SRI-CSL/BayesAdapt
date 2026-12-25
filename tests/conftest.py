import pytest


def pytest_addoption(parser):
    parser.addoption("--run-training", action="store_true", help="Run GPU training tests")


@pytest.fixture
def training_gpu(pytestconfig):
    if not pytestconfig.getoption("--run-training"):
        pytest.skip("Pass --run-training to train and evaluate models")

    import torch

    if not torch.cuda.is_available():
        pytest.skip("Training requires a CUDA GPU")
