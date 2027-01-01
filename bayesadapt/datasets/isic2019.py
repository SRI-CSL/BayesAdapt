import csv
import json
import os
from pathlib import Path

from datasets import Dataset as HFDataset
from datasets import DownloadConfig, DownloadManager
from PIL import Image
from torch.utils.data import Dataset


prompt_template = """Which diagnosis best describes the skin lesion in the provided dermoscopic image? Output the letter of your choice only.
Choices:
{choices}"""


class ISIC2019(Dataset):
    """Eight-class ISIC 2019 task with unknown test cases separated out.

    The optional 'ood' split uses label -1 for unknown diagnoses. Use it for
    uncertainty scoring only, since it has no in-distribution target class.
    """

    labels = ["A", "B", "C", "D", "E", "F", "G", "H"]
    diagnoses = [
        ("MEL", "Melanoma"),
        ("NV", "Melanocytic nevus"),
        ("BCC", "Basal cell carcinoma"),
        ("AK", "Actinic keratosis"),
        ("BKL", "Benign keratosis"),
        ("DF", "Dermatofibroma"),
        ("VASC", "Vascular lesion"),
        ("SCC", "Squamous cell carcinoma"),
    ]
    urls = {
        "train": {
            "images": "https://isic-archive.s3.amazonaws.com/challenges/2019/ISIC_2019_Training_Input.zip",
            "labels": "https://isic-archive.s3.amazonaws.com/challenges/2019/ISIC_2019_Training_GroundTruth.csv",
            "metadata": "https://isic-archive.s3.amazonaws.com/challenges/2019/ISIC_2019_Training_Metadata.csv",
        },
        "test": {
            "images": "https://isic-archive.s3.amazonaws.com/challenges/2019/ISIC_2019_Test_Input.zip",
            "labels": "https://isic-archive.s3.amazonaws.com/challenges/2019/ISIC_2019_Test_GroundTruth.csv",
            "metadata": "https://isic-archive.s3.amazonaws.com/challenges/2019/ISIC_2019_Test_Metadata.csv",
        },
    }

    def __init__(
        self,
        split="train",
        root=None,
        download=True,
        download_timeout=7200,
        include_metadata=False,
        transforms=None,
    ):
        if split not in ["train", "test", "ood"]:
            raise ValueError(f"Unknown split: {split}")

        if root is None:
            data_root = os.environ.get("BAYESADAPT_DATA_DIR", "~/.cache/bayesadapt")
            root = os.path.join(os.path.expanduser(data_root), "isic2019")
        root = os.path.expanduser(root)

        source_split = "train" if split == "train" else "test"
        paths = self._download(source_split, root, download, download_timeout)
        self.image_dir = self._find_image_dir(paths["images"], source_split)
        metadata = self._read_metadata(paths["metadata"])
        self.data = HFDataset.from_list(
            self._read_labels(paths["labels"], metadata, split)
        )
        self.split = split
        self.include_metadata = include_metadata
        self.transforms = transforms

        choices = []
        for label, (_, diagnosis) in zip(self.labels, self.diagnoses):
            choices.append(f"{label}) {diagnosis}")
        self.prompt = prompt_template.format(choices="\n".join(choices))

    @classmethod
    def _download(cls, split, root, download, download_timeout):
        download_config = DownloadConfig(
            cache_dir=root,
            local_files_only=not download,
            resume_download=True,
            storage_options={"https": {"timeout": download_timeout}},
        )
        download_manager = DownloadManager(
            dataset_name="isic2019",
            download_config=download_config,
        )
        urls = cls.urls[split]
        if download:
            return download_manager.download_and_extract(urls)

        # DownloadManager stores the source URL next to each cached file.
        cached = {}
        for sidecar in Path(root).glob("*.json"):
            payload = sidecar.with_suffix("")
            if not payload.is_file():
                continue
            try:
                with sidecar.open() as f:
                    metadata = json.load(f)
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
            if isinstance(metadata, dict) and metadata.get("url") in urls.values():
                cached[metadata["url"]] = str(payload.resolve())

        paths = {}
        for name, url in urls.items():
            if url not in cached:
                raise FileNotFoundError(
                    f"{url.rsplit('/', 1)[-1]} is missing from the ISIC cache at {root}. "
                    "Run with download=True to populate the cache."
                )
            paths[name] = cached[url]
        paths["images"] = download_manager.extract(paths["images"])
        return paths

    @staticmethod
    def _find_image_dir(extracted_path, split):
        extracted_path = Path(extracted_path)
        split_name = "Training" if split == "train" else "Test"
        directory_name = f"ISIC_2019_{split_name}_Input"
        image_dir = extracted_path / directory_name

        if image_dir.is_dir():
            return image_dir
        if next(extracted_path.glob("*.jpg"), None) is not None:
            return extracted_path

        matches = list(extracted_path.glob(f"**/{directory_name}"))
        if len(matches) == 1:
            return matches[0]
        raise FileNotFoundError(f"Could not find {directory_name} in {extracted_path}")

    @staticmethod
    def _read_metadata(metadata_path):
        metadata = {}
        with open(metadata_path, newline="") as file:
            for row in csv.DictReader(file):
                metadata[row["image"]] = {
                    "age_approx": row.get("age_approx") or None,
                    "anatom_site_general": row.get("anatom_site_general") or None,
                    "lesion_id": row.get("lesion_id") or None,
                    "sex": row.get("sex") or None,
                }
        return metadata

    @classmethod
    def _read_labels(cls, label_path, metadata, split):
        records = []
        with open(label_path, newline="") as file:
            for row in csv.DictReader(file):
                if row["image"] not in metadata:
                    raise ValueError(f"Missing metadata for {row['image']}")

                record_metadata = metadata[row["image"]]
                is_ood = float(row["UNK"]) == 1.0
                if split == "ood":
                    if is_ood:
                        records.append({
                            "question_id": row["image"],
                            "image_id": row["image"],
                            "label": -1,
                            "diagnosis": "UNK",
                            **record_metadata,
                        })
                    continue
                if is_ood:
                    continue

                positive_labels = []
                for index, (column, _) in enumerate(cls.diagnoses):
                    if float(row[column]) == 1.0:
                        positive_labels.append(index)
                if len(positive_labels) != 1:
                    raise ValueError(
                        f"Expected one diagnosis for {row['image']}, found {len(positive_labels)}"
                    )

                label = positive_labels[0]
                records.append({
                    "question_id": row["image"],
                    "image_id": row["image"],
                    "label": label,
                    "diagnosis": cls.diagnoses[label][0],
                    **record_metadata,
                })
        return records

    @staticmethod
    def _metadata_prompt(item):
        fields = []
        if item["age_approx"] is not None:
            age = float(item["age_approx"])
            fields.append(f"Approximate age: {age:g}")
        if item["sex"] is not None:
            fields.append(f"Sex: {item['sex']}")
        if item["anatom_site_general"] is not None:
            fields.append(f"Anatomical site: {item['anatom_site_general']}")
        if not fields:
            return ""
        return "Patient metadata:\n" + "\n".join(fields)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        item = self.data[index]
        with Image.open(self.image_dir / f"{item['image_id']}.jpg") as image:
            image = image.convert("RGB")

        prompt = self.prompt
        if self.include_metadata:
            metadata_prompt = self._metadata_prompt(item)
            if metadata_prompt:
                prompt = f"{metadata_prompt}\n\n{prompt}"

        sample = {
            "prompt": prompt.strip(),
            "label": item["label"],
            "image": image,
            "question_id": item["question_id"],
            "age_approx": item["age_approx"],
            "anatom_site_general": item["anatom_site_general"],
            "lesion_id": item["lesion_id"],
            "sex": item["sex"],
        }
        if self.transforms is not None:
            sample = self.transforms(sample)
        return sample
