"""Opt-in training regressions. With pytest-xdist, use one worker per GPU:
python -m pytest tests/test_training.py --run-training -n 4 -v -k "not 2b"

Set CUDA_VISIBLE_DEVICES to a comma-separated list of GPU UUIDs to pin workers.
Each test writes training.log and logs/ under its own pytest temporary directory.
"""

import json
import math
import os
from pathlib import Path
import subprocess
import sys

import pytest


# Same VI settings as scripts/{scalabl,blob}/{vlm_id,id}_sweep.sh.
VI = ["trainer=vi", "optim=vi", "samples.test.backbone=10"]


def train_and_evaluate(tmp_path, gpu, dataset, *overrides, size="8B"):
    model = f"Qwen/Qwen3-VL-{size}-Instruct" if dataset == "slake" else f"Qwen/Qwen3-{size}"
    collate = "vlm" if dataset == "slake" else "instruct"
    script = Path(__file__).resolve().parents[1] / "train_and_evaluate.py"
    command = [
        sys.executable, str(script), "+lora=default",
        f"hf_model={model}", f"dataset@train_dataset={dataset}", f"collate_fn={collate}",
        "seed=0", "optim.max_train_steps=5000", "use_wandb=false", "log_root=logs",
        *overrides,
    ]
    # Each run starts fresh, including Hydra outputs, images and checkpoints.
    log = tmp_path / "training.log"
    with log.open("w") as output:
        result = subprocess.run(
            command, cwd=tmp_path, env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu},
            stdout=output, stderr=subprocess.STDOUT,
        )
    if result.returncode:
        pytest.fail(f"Training failed. See {log}\n{log.read_text()[-2000:]}")

    (metrics_file,) = (tmp_path / "logs").rglob("results/id/metrics.json")
    return json.loads(metrics_file.read_text())[0]


def check_metrics(metrics, reference, acc_tolerance=0.025):
    acc, ece, nll, brier = reference
    # One-sided allowances for seed variation. NLL varies most across methods.
    limits = {"ACC": acc - acc_tolerance, "ECE": ece + 0.025, "NLL": nll * 1.30, "Brier": brier + 0.04}
    failures = []
    for name, limit in limits.items():
        value = metrics[name]
        passed = value >= limit if name == "ACC" else value <= limit
        if not math.isfinite(value) or value < 0 or not passed:
            failures.append(f"{name}={value:.4f} (limit {limit:.4f})")
    assert not failures, ", ".join(failures)


# BAG in-distribution tables for Qwen3-VL-8B-Instruct and Qwen3-8B.
# References are the paper means for ACC, ECE, NLL and Brier, respectively.
@pytest.mark.parametrize("dataset, reference", [
    pytest.param("slake", (0.892, 0.100, 0.980, 0.202), id="slake"),
    pytest.param("winogrande_s", (0.760, 0.227, 2.614, 0.459), id="winogrande_s"),
])
def test_mle(training_gpu, tmp_path, dataset, reference):
    metrics = train_and_evaluate(tmp_path, training_gpu, dataset)
    check_metrics(metrics, reference)


@pytest.mark.parametrize("dataset, reference", [
    pytest.param("slake", (0.891, 0.109, 0.320, 0.190), id="slake"),
    pytest.param("winogrande_s", (0.760, 0.189, 0.605, 0.414), id="winogrande_s"),
])
def test_laplace(training_gpu, tmp_path, dataset, reference):
    # LaplaceTrainer trains the MLE adapter first, then fits curvature in evaluate().
    metrics = train_and_evaluate(tmp_path, training_gpu, dataset, "trainer=laplace", "optim=laplace")
    check_metrics(metrics, reference)


@pytest.mark.parametrize("dataset, reference", [
    pytest.param("slake", (0.887, 0.106, 1.061, 0.210), id="slake"),
    pytest.param("winogrande_s", (0.759, 0.225, 2.373, 0.456), id="winogrande_s"),
])
def test_mcdropout(training_gpu, tmp_path, dataset, reference):
    metrics = train_and_evaluate(
        tmp_path, training_gpu, dataset,
        "+lora/wrapper=mcdropout", "lora.config.lora_dropout=0.1", "samples.test.backbone=10",
    )
    check_metrics(metrics, reference)


@pytest.mark.parametrize("dataset, reference", [
    pytest.param("slake", (0.886, 0.049, 0.276, 0.161), id="slake"),
    pytest.param("winogrande_s", (0.771, 0.108, 0.613, 0.341), id="winogrande_s"),
])
def test_blob(training_gpu, tmp_path, dataset, reference):
    metrics = train_and_evaluate(
        tmp_path, training_gpu, dataset,
        "+lora/wrapper=blob", "optim.kl_optimizer.lr=0.01", *VI,
    )
    check_metrics(metrics, reference)


@pytest.mark.parametrize("dataset, reference", [
    pytest.param("slake", (0.877, 0.037, 0.265, 0.164), id="slake"),
    pytest.param("winogrande_s", (0.761, 0.125, 0.648, 0.366), id="winogrande_s"),
])
def test_scalabl(training_gpu, tmp_path, dataset, reference):
    metrics = train_and_evaluate(tmp_path, training_gpu, dataset, "+lora/wrapper=scalabl", *VI)
    check_metrics(metrics, reference)


def test_slake_mle_2b(training_gpu, tmp_path):
    metrics = train_and_evaluate(tmp_path, training_gpu, "slake", size="2B")
    check_metrics(metrics, (0.873, 0.117, 1.073, 0.235), acc_tolerance=0.02)
