from datasets import load_dataset
from torch.utils.data import Dataset
from .utils import construct_choices_string


prompt_template = """Which land-use or land-cover class best describes the satellite image? Output the letter of your choice only
Choices:
{choices}"""


class EuroSAT(Dataset):
    labels = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"]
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

    def __init__(self, split="train"):
        if split not in ["train", "validation", "test"]:
            raise ValueError(f"Unknown split: {split}")

        self.data = load_dataset("blanchon/EuroSAT_RGB", split=split)
        self.data = self.data.add_column("question_id", self.data["filename"])

        # choices = []
        # for label, class_name in zip(self.labels, self.classes):
            # choices.append(f"{label}) {class_name}")
        choices = construct_choices_string(self.classes)
        self.prompt = prompt_template.format(choices=choices)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        item = self.data[index]
        return {
            "prompt": self.prompt,
            "label": item["label"],
            "image": item["image"].convert("RGB"),
            "question_id": item["question_id"],
        }
