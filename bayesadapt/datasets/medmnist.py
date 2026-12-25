from string import ascii_uppercase

import medmnist
from datasets import Dataset as HFDataset
from torch.utils.data import Dataset


class MedMNIST(Dataset):
    """Single-label 2D MedMNIST datasets, treating RetinaMNIST grades as classes."""

    def __init__(self, name, split="train", transforms=None, root=None, download=True):
        if name not in medmnist.INFO:
            raise ValueError(f"Unknown MedMNIST dataset: {name}")
        if name == "chestmnist":
            raise NotImplementedError("ChestMNIST requires multi-label classification")
        if name.endswith("3d"):
            raise NotImplementedError(f"{name} requires 3D image support")

        if split == "validation":
            split = "val"
        if split not in ("train", "val", "test"):
            raise ValueError(f"Unknown split: {split}")

        self.transforms = transforms
        info = medmnist.INFO[name]
        self.classes = [info["label"][str(i)] for i in range(len(info["label"]))]
        self.labels = list(ascii_uppercase[:len(self.classes)])
        choices = [f"{letter}) {label}" for letter, label in zip(self.labels, self.classes, strict=True)]
        self.prompt = (
            "Which class best describes the medical image? Output the letter of your choice only.\n"
            "Choices:\n" + "\n".join(choices)
        )

        # Select the 224px source archive. BAG transforms handle any resizing.
        dataset_class = getattr(medmnist, info["python_class"])
        self.source = dataset_class(
            split=split, size=224, as_rgb=True, download=download,
            root=root if root is not None else medmnist.info.DEFAULT_ROOT,
        )

        # Active learning filters self.data. Keep indices into the original image array.
        self.data = HFDataset.from_dict({
            "source_index": range(len(self.source)),
            "question_id": [f"{name}_{split}_{i}" for i in range(len(self.source))],
        })

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        image, target = self.source[item["source_index"]]
        sample = {
            "prompt": self.prompt,
            "label": target.item(),
            "image": image,
            "question_id": item["question_id"],
        }
        if self.transforms is not None:
            sample = self.transforms(sample)
        return sample
