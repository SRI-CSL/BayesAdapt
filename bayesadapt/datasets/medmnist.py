import os
import shutil
from pathlib import Path

import numpy as np
from datasets import Dataset as HFDataset
from datasets import DownloadConfig, DownloadManager
from PIL import Image
from torch.utils.data import Dataset
from .utils import construct_choices_string, letters_to_classes


prompt_template = """Which class best describes the medical image? Output the letter of your choice only
Choices:
{choices}"""


class MedMNIST(Dataset):
    name = None
    classes = None
    urls = {
        64: "https://zenodo.org/records/10519652/files/{name}_64.npz?download=1",
        128: "https://zenodo.org/records/10519652/files/{name}_128.npz?download=1",
        224: "https://zenodo.org/records/10519652/files/{name}_224.npz?download=1",
    }

    def __init__(self, split="train", size=64, root=None, download=True):
        if split == "validation":
            split = "val"
        if split not in ["train", "val", "test"]:
            raise ValueError(f"Unknown split: {split}")
        if size not in self.urls:
            raise ValueError(f"Unsupported image size: {size}")

        if root is None:
            data_root = os.environ.get("BAYESADAPT_DATA_DIR", "~/.cache/bayesadapt")
            root = os.path.join(os.path.expanduser(data_root), "medmnist")


        path = self._download(size, os.path.expanduser(root), download)
        data = np.load(path)
        self.images = data[f"{split}_images"]
        self.targets = data[f"{split}_labels"].reshape(-1)
        self.split = split

        question_ids = [f"{self.name}_{self.split}_{i}" for i in range(len(self.targets))]
        self.data = HFDataset.from_dict({
            "source_index": np.arange(len(self.targets)),
            "label": self.targets,
            "question_id": question_ids
        })

        self.labels = list(letters_to_classes(self.classes))
        choices = construct_choices_string(self.classes)
        self.prompt = prompt_template.format(choices=choices)

    def _download(self, size, root, download):
        root = Path(root)
        path = root / f"{self.name}_{size}.npz"
        if path.exists():
            return path
        if not download:
            raise FileNotFoundError(f"Dataset not found at {path}")

        root.mkdir(parents=True, exist_ok=True)
        download_config = DownloadConfig(
            cache_dir=str(root / "downloads"),
            resume_download=True,
        )
        download_manager = DownloadManager(
            dataset_name=self.name,
            download_config=download_config,
        )
        downloaded_path = download_manager.download(
            self.urls[size].format(name=self.name)
        )
        shutil.copyfile(downloaded_path, path)
        return path

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        item = self.data[index]
        source_index = item["source_index"]
        image = Image.fromarray(self.images[source_index]).convert("RGB")
        return {
            "prompt": self.prompt,
            "label": item["label"],
            "image": image,
            "question_id": item["question_id"],
        }


class PathMNIST(MedMNIST):
    name = "pathmnist"
    classes = [
        "Adipose tissue",
        "Background",
        "Debris",
        "Lymphocytes",
        "Mucus",
        "Smooth muscle",
        "Normal colon mucosa",
        "Cancer-associated stroma",
        "Colorectal adenocarcinoma epithelium",
    ]


class BloodMNIST(MedMNIST):
    name = "bloodmnist"
    classes = [
        "Basophil",
        "Eosinophil",
        "Erythroblast",
        "Immature granulocyte",
        "Lymphocyte",
        "Monocyte",
        "Neutrophil",
        "Platelet",
    ]
