from datasets import load_dataset
from torch.utils.data import Dataset


prompt_template = """Which land-use or land-cover class best describes the satellite image? Output the letter of your choice only.
Choices:
{choices}"""


class EuroSAT(Dataset):
    labels = list("ABCDEFGHIJ")
    # Match the integer label order in blanchon/EuroSAT_RGB.
    classes = [
        "Annual crop",
        "Forest",
        "Herbaceous vegetation",
        "Highway",
        "Industrial buildings",
        "Pasture",
        "Permanent crop",
        "Residential buildings",
        "River",
        "Sea or lake",
    ]

    def __init__(self, split="train", transforms=None):
        if split not in ("train", "validation", "test"):
            raise ValueError(f"Unknown split: {split}")

        self.transforms = transforms
        self.data = load_dataset("blanchon/EuroSAT_RGB", split=split)
        self.data = self.data.rename_column("filename", "question_id")
        choices = [f"{letter}) {name}" for letter, name in zip(self.labels, self.classes, strict=True)]
        self.prompt = prompt_template.format(choices="\n".join(choices))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        sample = {
            "prompt": self.prompt,
            "label": item["label"],
            "image": item["image"].convert("RGB"),
            "question_id": item["question_id"],
        }

        if self.transforms is not None:
            sample = self.transforms(sample)

        return sample
