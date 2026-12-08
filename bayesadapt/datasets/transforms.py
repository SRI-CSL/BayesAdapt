from PIL import Image


class ResizeLongestSide:
    def __init__(self, max_size=224):
        self.max_size = max_size

    def __call__(self, image):
        width, height = image.size
        scaling_factor = min(1.0, self.max_size / width, self.max_size / height)

        if scaling_factor == 1.0:
            return image

        new_width = int(width * scaling_factor)
        new_height = int(height * scaling_factor)
        return image.resize((new_width, new_height), Image.Resampling.LANCZOS)
