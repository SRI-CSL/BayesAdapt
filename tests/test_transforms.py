import pytest
from hydra import compose, initialize
from hydra.utils import instantiate
from PIL import Image

from bayesadapt.datasets.boolq import BoolQ
from bayesadapt.datasets.transforms import Compose, ResizeImage


@pytest.mark.parametrize(
    "size, expected",
    [
        ((800, 400), (224, 112)),
        ((400, 800), (112, 224)),
        ((224, 224), (224, 224)),
        ((28, 28), (28, 28)),
    ],
)
def test_resize_preserves_aspect_ratio_without_upscaling(size, expected):
    sample = {"image": Image.new("RGB", size), "label": 3}
    result = ResizeImage()(sample)
    assert result["image"].size == expected
    assert result["label"] == 3


def test_resize_leaves_text_unchanged():
    sample = {"prompt": "Hello", "label": 1, "question_id": "train_0"}
    assert ResizeImage()(sample.copy()) == sample


def test_compose_passes_each_result_to_the_next_transform():
    transforms = Compose([
        lambda sample: {"prompt": sample["prompt"] + " world"},
        lambda sample: {"prompt": sample["prompt"].upper()},
    ])
    assert transforms({"prompt": "hello"}) == {"prompt": "HELLO WORLD"}


def test_dataset_with_and_without_transforms(monkeypatch):
    row = {"passage": "Snow is white.", "question": "Is snow white", "answer": True}
    monkeypatch.setattr("bayesadapt.datasets.boolq.load_dataset", lambda name: {"train": [row]})

    sample = BoolQ()[0]
    assert sample == {
        "prompt": (
            "Read the passage below and answer the question with the words 'true' or 'false'.\n"
            "Passage: Snow is white.\nQuestion: Is snow white?"
        ),
        "label": 1,
        "question_id": "train_0",
    }

    dataset = BoolQ(transforms=lambda item: {**item, "prompt": item["prompt"].upper()})
    assert dataset[0] == {**sample, "prompt": sample["prompt"].upper()}


def test_hydra_train_and_test_transforms_are_independent():
    with initialize(config_path="../conf", version_base=None):
        cfg = compose(config_name="default", overrides=["train_transforms.transforms.0.max_size=448"])

    train = instantiate(cfg.train_transforms)
    test = instantiate(cfg.test_transforms)
    image = Image.new("RGB", (800, 400))
    assert train({"image": image})["image"].size == (448, 224)
    assert test({"image": image})["image"].size == (224, 112)
