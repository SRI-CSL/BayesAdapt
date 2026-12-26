import numpy as np
from PIL import Image


class Compose:
    """Apply transforms to a sample dictionary in order."""

    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, sample):
        for transform in self.transforms:
            sample = transform(sample)
        return sample


class ResizeImage:
    """Limit the longest side without upscaling. Leave text-only samples unchanged."""

    def __init__(self, max_size=224):
        self.max_size = max_size

    def __call__(self, sample):
        if "image" not in sample:
            return sample

        image = sample["image"]
        width, height = image.size
        scale = self.max_size / max(width, height)
        if scale >= 1:
            return sample

        size = (max(1, int(width * scale)), max(1, int(height * scale)))
        sample["image"] = image.resize(size, Image.Resampling.LANCZOS)
        return sample


class GaussianNoise:
    """Add Gaussian noise in 0–255 pixel units before resizing."""

    def __init__(self, sigma, per_channel=False):
        if sigma < 0:
            raise ValueError("sigma must be non-negative")
        self.sigma = sigma
        self.per_channel = per_channel

    def __call__(self, sample):
        if self.sigma == 0 or "image" not in sample:
            return sample

        pixels = np.asarray(sample["image"], dtype=np.float32)
        shape = pixels.shape
        if pixels.ndim == 3 and not self.per_channel:
            shape = (*shape[:2], 1)

        noise = np.random.normal(0, self.sigma, size=shape).astype(np.float32)
        noisy = np.clip(pixels + noise, 0, 255).astype(np.uint8)
        sample["image"] = Image.fromarray(noisy)
        return sample
