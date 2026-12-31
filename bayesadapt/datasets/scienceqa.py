"""Text-only closed-choice tasks using the Seq-LoRA evaluation prompt."""

import gzip
import hashlib
import json
import random

import numpy as np
from datasets import load_dataset
from torch.utils.data import Dataset

from .collate import base_prompt


class ClosedChoice(Dataset):
    labels = ["A", "B", "C", "D"]

    def __init__(self, transforms=None):
        self.transforms = transforms
        self.rows = []

    def add(self, question, choices, answer, letters=None):
        if not 2 <= len(choices) <= len(self.labels):
            return
        letters = letters or self.labels[:len(choices)]
        label = answer if isinstance(answer, int) else letters.index(answer)
        if not 0 <= label < len(choices):
            raise ValueError(f"Answer {answer!r} outside available choices")
        options = " ".join(f"{k}. {v}" for k, v in zip(letters, choices, strict=True))
        self.rows.append({
            "prompt": "Select one of the choices that answers the following question:\n"
                      f"{question} Choices: {options}",
            "answer_separator": " ",
            "label": label,
            "question_id": len(self.rows),
            "num_choices": len(choices),
        })

    def batch_order(self, indices, tokenizer, max_length):
        """Group similar prompt lengths within the selected examples."""
        prompts = [base_prompt(self.rows[i]) for i in indices]
        tokens = tokenizer(prompts, truncation=max_length is not None, max_length=max_length)
        lengths = dict(zip(indices, map(len, tokens["input_ids"]), strict=True))
        return sorted(indices, key=lengths.__getitem__)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        item = self.rows[idx].copy()
        return self.transforms(item) if self.transforms is not None else item


class ScienceQA(ClosedChoice):
    """Grades 2–11 are ID. The Grade 12 test pools all three Grade 12 splits."""

    def __init__(self, split="train", grade12=False, transforms=None, paper_orders=None):
        super().__init__(transforms)
        if grade12 and split != "test":
            raise ValueError("The pooled Grade 12 set is evaluation-only")
        data = load_dataset("tcallens/scienceqa-text-only")
        self.curriculum_levels = []
        raw = []
        for part in (["train", "validation", "test"] if grade12 else [split]):
            for row in data[part]:
                if row["task"].strip().lower() != "closed choice":
                    continue
                grade = int(row["grade"].removeprefix("grade"))
                if grade not in ([12] if grade12 else range(2, 12)):
                    continue
                choices = [v.strip() for v in row["choices"] if v.strip()]
                if 2 <= len(choices) <= 4:
                    self.add(row["question"], choices, row["answer"])
                    self.curriculum_levels.append(grade)
                    if paper_orders and split == "train":
                        raw.append(dict(row, grade_num=grade, num_choices=len(choices)))
        if paper_orders and split == "train":
            self._load_orders(paper_orders, raw)

    def _load_orders(self, path, raw):
        """Order within grades affects the first batches used for the gradient."""
        with gzip.open(path, "rt") as f:
            spec = json.load(f)
        rows = (json.dumps([row[k] for k in spec["digest_columns"]], ensure_ascii=False,
                           sort_keys=True) for row in raw)
        if hashlib.sha256("\n".join(rows).encode()).hexdigest() != spec["train_sha256"]:
            raise ValueError("ScienceQA split differs from the Seq-LoRA paper")
        self.paper_orders = spec["sets"]

    def predefined_slices(self, count):
        if not hasattr(self, "paper_orders"):
            return None
        order = self.paper_orders[f"t_ablation/T{count}"]
        boundaries = np.cumsum(order["slice_sizes"])
        if boundaries[-1] != len(self):
            raise ValueError("Invalid ScienceQA slice sizes")
        return [part.tolist() for part in np.split(order["index"], boundaries[:-1])]


class ScienceTransfer(ClosedChoice):
    """Four-label transfer protocol, separate from BAG's standard task prompts."""

    def __init__(self, task, split="test", transforms=None, seed=0):
        super().__init__(transforms)
        if task in ("arc_c", "arc_e", "obqa"):
            name, subset = {
                "arc_c": ("ai2_arc", "ARC-Challenge"),
                "arc_e": ("ai2_arc", "ARC-Easy"),
                "obqa": ("openbookqa", "main"),
            }[task]
            for row in load_dataset(name, subset, split=split):
                choices = row["choices"]
                self.add(row.get("question_stem", row.get("question")), choices["text"],
                         row["answerKey"], choices["label"])
        elif task in ("high_school", "college"):
            subjects = {f"{task}_{s}" for s in ("physics", "chemistry", "biology")}
            for row in load_dataset("cais/mmlu", "all", split=split):
                if row["subject"] in subjects:
                    self.add(row["question"], row["choices"], row["answer"])
        elif task == "gpqa":
            if split != "test":
                raise ValueError("GPQA Main is evaluation-only")
            rng = random.Random(seed)
            for row in load_dataset("Idavidrein/gpqa", "gpqa_main", split="train"):
                options = [row[f"Incorrect Answer {i}"] for i in (1, 2, 3)] + [row["Correct Answer"]]
                order = list(range(4))
                rng.shuffle(order)
                self.add(row["Question"], [options[i] for i in order], order.index(3))
        else:
            raise ValueError(f"Unknown science transfer task: {task}")
