import medmnist
import numpy as np
import pytest
from hydra import compose, initialize
from hydra.utils import instantiate

from bayesadapt.datasets.medmnist import MedMNIST


@pytest.mark.parametrize("name, num_classes", [
    ("pathmnist", 9),
    ("dermamnist", 7),
    ("octmnist", 4),
    ("pneumoniamnist", 2),
    ("retinamnist", 5),
    ("breastmnist", 2),
    ("bloodmnist", 8),
    ("tissuemnist", 8),
    ("organamnist", 11),
    ("organcmnist", 11),
    ("organsmnist", 11),
])
def test_medmnist(name, num_classes, tmp_path, monkeypatch):
    # Exercise the official loader with a tiny local archive instead of downloading.
    monkeypatch.setitem(medmnist.INFO[name]["n_samples"], "val", 2)
    shape = (2, 224, 224)
    if medmnist.INFO[name]["n_channels"] == 3:
        shape += (3,)
    np.savez(
        tmp_path / f"{name}_224.npz",
        val_images=np.zeros(shape, dtype=np.uint8),
        val_labels=np.array([[0], [num_classes - 1]]),
    )
    with initialize(config_path="../conf", version_base=None):
        cfg = compose(config_name="default", overrides=[
            f"dataset@train_dataset={name}",
            "test_transforms.transforms.0.max_size=64",
        ])
    dataset = instantiate(
        cfg.test_dataset, split="validation", root=str(tmp_path), download=False,
        transforms=instantiate(cfg.test_transforms),
    )
    assert len(dataset) == 2
    assert len(dataset.labels) == num_classes
    assert dataset.source[0][0].size == (224, 224)

    dataset.data = dataset.data.select([1])
    sample = dataset[0]
    assert sample["question_id"] == f"{name}_val_1"
    assert sample["label"] == num_classes - 1
    assert sample["image"].mode == "RGB"
    assert sample["image"].size == (64, 64)
    last_class = medmnist.INFO[name]["label"][str(num_classes - 1)]
    assert sample["prompt"].endswith(f"{dataset.labels[-1]}) {last_class}")


@pytest.mark.parametrize("name", [name for name in medmnist.INFO if name.endswith("3d")])
def test_medmnist_3d_not_implemented(name):
    with pytest.raises(NotImplementedError, match="3D"):
        MedMNIST(name)


def test_chestmnist_not_implemented():
    with pytest.raises(NotImplementedError, match="multi-label"):
        MedMNIST("chestmnist")
