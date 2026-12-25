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
