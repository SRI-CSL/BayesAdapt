import pytest
from datasets import Dataset
from hydra import compose, initialize
from hydra.utils import instantiate
from PIL import Image

from bayesadapt.datasets.eurosat import EuroSAT


@pytest.mark.parametrize("split", ["train", "validation", "test"])
def test_eurosat_sample(monkeypatch, split):
    def load_sample(name, **kwargs):
        assert name == "blanchon/EuroSAT_RGB"
        assert kwargs["split"] == split
        return Dataset.from_dict({
            "image": [Image.new("L", (64, 64))],
            "filename": ["SeaLake_1.tif"],
            "label": [9],
        })

    monkeypatch.setattr("bayesadapt.datasets.eurosat.load_dataset", load_sample)
    with initialize(config_path="../conf", version_base=None):
        cfg = compose(config_name="default", overrides=[
            "dataset@train_dataset=eurosat",
            "train_transforms.transforms.0.max_size=32",
        ])

    dataset = instantiate(cfg.train_dataset, split=split, transforms=instantiate(cfg.train_transforms))
    sample = dataset[0]
    assert len(dataset) == 1
    assert dataset.labels[sample["label"]] == "J"
    assert "A) Annual crop" in sample["prompt"]
    assert "J) Sea or lake" in sample["prompt"]
    assert sample["question_id"] == "SeaLake_1.tif"
    assert sample["image"].mode == "RGB"
    assert sample["image"].size == (32, 32)


def test_eurosat_rejects_unknown_split():
    with pytest.raises(ValueError, match="Unknown split"):
        EuroSAT(split="invalid")
