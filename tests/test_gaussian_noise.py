import numpy as np
import pytest
from hydra import compose, initialize
from hydra.utils import instantiate
from PIL import Image

from bayesadapt.datasets.transforms import GaussianNoise, ResizeImage


def test_noise_shared_across_channels_and_clipped(monkeypatch):
    def fixed_noise(mean, sigma, size):
        assert (mean, sigma, size) == (0, 16, (1, 2, 1))
        return np.array([[[-20], [20]]])

    monkeypatch.setattr(np.random, "normal", fixed_noise)
    pixels = np.array([[[10, 30, 50], [220, 240, 250]]], dtype=np.uint8)
    sample = {"image": Image.fromarray(pixels), "label": 1}
    result = GaussianNoise(16)(sample)
    np.testing.assert_array_equal(result["image"], [[[0, 10, 30], [240, 255, 255]]])
    assert result["label"] == 1


@pytest.mark.parametrize("mode", ["L", "RGB"])
def test_noise_preserves_image_mode_and_size(mode):
    image = Image.new(mode, (16, 12))
    result = GaussianNoise(32)({"image": image})["image"]
    assert result.mode == mode
    assert result.size == image.size


def test_noise_can_vary_by_channel(monkeypatch):
    monkeypatch.setattr(np.random, "normal", lambda *args, size: np.arange(3).reshape(size))
    result = GaussianNoise(16, per_channel=True)({"image": Image.new("RGB", (1, 1))})
    assert result["image"].getpixel((0, 0)) == (0, 1, 2)


def test_noise_noop_and_invalid_sigma():
    image = Image.new("RGB", (2, 2))
    assert GaussianNoise(0)({"image": image})["image"] is image
    assert GaussianNoise(16)({"prompt": "Hello"}) == {"prompt": "Hello"}
    with pytest.raises(ValueError, match="sigma"):
        GaussianNoise(-1)


def test_noisy_slake_applies_noise_only_before_test_resize():
    with initialize(config_path="../conf", version_base=None):
        cfg = compose(config_name="default", overrides=[
            "+experiment=noisy_slake",
            "test_transforms.transforms.0.sigma=128",
        ])

    assert cfg.train_dataset._target_ == cfg.test_dataset._target_ == "bayesadapt.datasets.slake.SLAKE"
    assert cfg.eval_name == "noisy_slake128"
    assert cfg.n_eval_trials == 10
    train_resize, = instantiate(cfg.train_transforms).transforms
    noise, test_resize = instantiate(cfg.test_transforms).transforms
    assert isinstance(train_resize, ResizeImage)
    assert isinstance(noise, GaussianNoise) and noise.sigma == 128
    assert isinstance(test_resize, ResizeImage)
    assert train_resize.max_size == test_resize.max_size == 224
