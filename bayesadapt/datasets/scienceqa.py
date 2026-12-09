from datasets import concatenate_datasets, load_dataset
from torch.utils.data import Dataset

SCIENCEQA_DATASET_NAME = "tcallens/scienceqa-text-only"
PROMPT_TEMPLATE = (
    "Answer the multiple choice question below. Output the letter of your choice only.\n"
    "{question}\nChoices:\n"
)


def _parse_grade_num(grade_val) -> int:
    text = str(grade_val).strip().lower()
    if text.startswith("grade"):
        return int(text.replace("grade", ""))
    raise ValueError(f"Unexpected ScienceQA grade: {grade_val}")


def _clean_choices(choices_obj):
    if hasattr(choices_obj, "tolist"):
        values = choices_obj.tolist()
    elif isinstance(choices_obj, (list, tuple)):
        values = list(choices_obj)
    else:
        values = []
    return [str(v).strip() for v in values if str(v).strip()]


def _parse_answer_index(ans_val, num_choices: int) -> int:
    if isinstance(ans_val, int):
        idx = int(ans_val)
    else:
        text = str(ans_val).strip().upper()
        letters = ["A", "B", "C", "D"]
        if text in letters:
            idx = letters.index(text)
        elif text.isdigit():
            idx = int(text)
        else:
            return -1
    return idx if 0 <= idx < num_choices else -1


class ScienceQA(Dataset):
    """Text-only closed-choice ScienceQA curriculum benchmark (used in Seq-LoRA, NeurIPS 2026).

    Grades 2-11 form the ID train/validation/test curriculum splits (exposing `grade_nums`
    for natural sequential slicing), while `grade_min=12, grade_max=12` yields Grade 12 OOD.
    """

    labels = ["A", "B", "C", "D"]

    def __init__(self, split: str = "train", grade_min: int = 2, grade_max: int = 11):
        if split not in ("train", "validation", "test"):
            raise ValueError(f"Unknown split: {split}")
        self.grade_min = int(grade_min)
        self.grade_max = int(grade_max)

        raw = load_dataset(SCIENCEQA_DATASET_NAME)
        if self.grade_min == 12 and self.grade_max == 12 and split == "test":
            # Matches Seq-LoRA's Grade 12 OOD protocol (all closed-choice Grade 12 rows)
            parts = [raw[s] for s in ("train", "validation", "test") if s in raw]
            ds = concatenate_datasets(parts) if len(parts) > 1 else parts[0]
        else:
            ds = raw[split]

        def _keep(ex) -> bool:
            if str(ex.get("task", "")).strip().lower() != "closed choice":
                return False
            try:
                g = _parse_grade_num(ex["grade"])
            except Exception:
                return False
            if not (self.grade_min <= g <= self.grade_max):
                return False
            choices = _clean_choices(ex["choices"])
            if not (2 <= len(choices) <= 4):
                return False
            return _parse_answer_index(ex["answer"], len(choices)) >= 0

        self.data = ds.filter(_keep)
        self.grade_nums = [_parse_grade_num(g) for g in self.data["grade"]]
        self.slice_order_values = self.grade_nums

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        choices = _clean_choices(item["choices"])
        prompt = PROMPT_TEMPLATE.format(question=str(item["question"]).strip())
        for letter, text in zip(self.labels, choices):
            prompt += f"{letter}) {text}\n"
        return {
            "prompt": prompt.strip(),
            "label": _parse_answer_index(item["answer"], len(choices)),
            "question_id": idx,
        }
