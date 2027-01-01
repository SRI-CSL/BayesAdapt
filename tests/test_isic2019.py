import json
from io import BytesIO
from zipfile import ZipFile

import pytest
from hydra import compose, initialize
from hydra.utils import instantiate
from PIL import Image

from bayesadapt.datasets.isic2019 import ISIC2019


@pytest.fixture
def cache(tmp_path):
    # Match DownloadManager's hashed payloads and URL sidecars without network access.
    image = BytesIO()
    Image.new("L", (600, 300)).save(image, format="JPEG")
    for split, urls in ISIC2019.urls.items():
        train = split == "train"
        for name, url in urls.items():
            path = tmp_path / f"{split}-{name}"
            path.with_suffix(".json").write_text(json.dumps({"url": url}))
            if name == "images":
                prefix = "ISIC_2019_Training_Input/" if train else ""
                with ZipFile(path, "w") as archive:
                    for key in (["a"] if train else ["b", "c"]):
                        archive.writestr(f"{prefix}{key}.jpg", image.getvalue())
            elif name == "metadata":
                path.write_text(
                    "image,age_approx,anatom_site_general,lesion_id,sex\na,50,back,lesion1,female\n"
                    if train else "image,age_approx,anatom_site_general,sex\nb,,,\nc,,,\n"
                )
            else:
                path.write_text(
                    "image,MEL,NV,BCC,AK,BKL,DF,VASC,SCC,UNK\n"
                    + ("a,1,0,0,0,0,0,0,0,0\n" if train else
                       "b,0,0,0,0,0,0,0,1,0\nc,0,0,0,0,0,0,0,0,1\n")
                )
    return tmp_path


def test_isic_hydra_and_transforms(cache):
    with initialize(config_path="../conf", version_base=None):
        cfg = compose(config_name="default", overrides=[
            "dataset@train_dataset=isic2019", "transforms@train_transforms=isic_basic",
        ])
    train = instantiate(cfg.train_dataset, split="train", root=str(cache), download=False,
                        transforms=instantiate(cfg.train_transforms))
    sample = train[0]
    assert sample["question_id"] == "a" and sample["label"] == 0
    assert sample["lesion_id"] == "lesion1"
    assert sample["image"].mode == "RGB" and sample["image"].size == (448, 224)
    assert "A) Melanoma" in sample["prompt"] and "Patient metadata" not in sample["prompt"]
    test = instantiate(cfg.test_dataset, split="test", root=str(cache), download=False,
                       transforms=instantiate(cfg.test_transforms))
    assert len(test) == 1
    assert test[0]["image"].size == (224, 112)
    assert test[0]["question_id"] == "b" and test[0]["label"] == 7
    assert test[0]["lesion_id"] is None


def test_isic_metadata_and_unknown_split(cache):
    train = ISIC2019(root=cache, download=False, include_metadata=True)
    assert "Approximate age: 50" in train[0]["prompt"]
    assert "lesion1" not in train[0]["prompt"]
    unknown = ISIC2019(split="ood", root=cache, download=False, include_metadata=True)
    assert len(unknown) == 1
    assert unknown[0]["question_id"] == "c" and unknown[0]["label"] == -1
    assert "Patient metadata" not in unknown[0]["prompt"]


def test_isic_rejects_invalid_split_and_missing_cache(tmp_path):
    with pytest.raises(ValueError, match="Unknown split"):
        ISIC2019(split="invalid")
    with pytest.raises(FileNotFoundError, match="ISIC cache"):
        ISIC2019(root=tmp_path, download=False)
