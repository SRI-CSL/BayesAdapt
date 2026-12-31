import pytest
import torch
from hydra import compose, initialize
from hydra.utils import instantiate

from bayesadapt.datasets import scienceqa
from bayesadapt.datasets.collate import base_collate_fn
from bayesadapt.utils import mask_choices


def test_scienceqa_grade_split_and_mask(monkeypatch):
    row = dict(question="Which?", task="closed choice", choices=["a", "b"], answer=1)
    train = [dict(row, grade="grade2"), dict(row, grade="grade12"),
             dict(row, grade="grade3", task="open"), dict(row, grade="grade11", choices=list("abcd"))]
    data = {"train": train, "validation": [train[1]], "test": [train[1]]}
    monkeypatch.setattr(scienceqa, "load_dataset", lambda name: data)
    ds = scienceqa.ScienceQA()
    assert ds.curriculum_levels == [2, 11]
    assert ds[0]["prompt"].endswith("Which? Choices: A. a B. b")
    assert scienceqa.ScienceQA("test", grade12=True).curriculum_levels == [12] * 3
    with pytest.raises(ValueError):
        scienceqa.ScienceQA("train", grade12=True)

    class Tokenizer:
        def __call__(self, prompts, **kwargs):
            assert prompts[0] == ds[0]["prompt"] + " Answer:"
            assert kwargs["truncation"] and kwargs["max_length"] == 300
            return {"input_ids": [[1] for p in prompts]}

        def pad(self, tokens, **kwargs):
            assert kwargs["pad_to_multiple_of"] == 8
            return {"input_ids": torch.tensor(tokens["input_ids"])}

    assert ds.batch_order([0, 1], Tokenizer(), 300) == [0, 1]
    inputs, labels, ids = base_collate_fn(Tokenizer(), [ds[0], ds[1]], max_length=300,
                                          pad_to_multiple_of=8)
    assert labels.tolist() == [1, 1] and ids == [0, 1]
    for shape in [(2, 4), (2, 3, 4)]:
        probs = mask_choices(torch.zeros(shape), inputs["num_choices"]).softmax(-1)
        assert (probs[0, ..., 2:] == 0).all()
        assert (probs[1] == .25).all()


@pytest.mark.parametrize("experiment", ["scienceqa_map", "scienceqa_laplace", "seq_lora"])
def test_scienceqa_uses_base_collator(experiment):
    with initialize(config_path="../conf", version_base=None):
        cfg = compose(config_name="default", overrides=[f"+experiment={experiment}"])
    collate = instantiate(cfg.collate_fn)
    assert collate.func is base_collate_fn
    assert collate.keywords == {"max_length": 300, "pad_to_multiple_of": 8}


def test_transfer_protocol(monkeypatch):
    def source(name, subset, split):
        if name == "ai2_arc":
            return [{"question": "Q", "choices": {"text": list("abcd"), "label": list("1234")},
                     "answerKey": "3"}]
        if name == "cais/mmlu":
            return [dict(subject=subject, question="Q", choices=list("abcd"), answer=2)
                    for subject in ("college_physics", "high_school_biology", "college_math")]
        assert name == "Idavidrein/gpqa" and split == "train"
        return [{"Question": "Q", "Correct Answer": "right",
                 **{f"Incorrect Answer {i}": "wrong" for i in range(1, 4)}}]

    monkeypatch.setattr(scienceqa, "load_dataset", source)
    assert scienceqa.ScienceTransfer("arc_c")[0]["label"] == 2
    assert len(scienceqa.ScienceTransfer("college")) == 1
    gpqa = scienceqa.ScienceTransfer("gpqa", seed=7)
    row = gpqa[0]
    assert f'{gpqa.labels[row["label"]]}. right' in row["prompt"]
    assert row == scienceqa.ScienceTransfer("gpqa", seed=7)[0]
