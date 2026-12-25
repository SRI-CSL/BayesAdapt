"""Run with python -m pytest tests/test_slake_training.py --run-training -s."""

import json
from pathlib import Path
import subprocess
import sys


def test_slake_mle_accuracy(training_gpu, tmp_path):
    # Match scripts/mle/vlm_id_sweep.sh for the smallest Qwen3-VL model.
    # A fresh working directory isolates checkpoints, metrics and extracted images.
    script = Path(__file__).resolve().parents[1] / "train_and_evaluate.py"
    subprocess.run(
        [
            sys.executable,
            str(script),
            "+lora=default",
            "hf_model=Qwen/Qwen3-VL-2B-Instruct",
            "dataset@train_dataset=slake",
            "collate_fn=vlm",
            "seed=0",
            "optim.max_train_steps=5000",
            "use_wandb=false",
            "log_root=logs",
            "overwrite=true",
        ],
        cwd=tmp_path,
        check=True,
    )

    metrics_file, = (tmp_path / "logs").rglob("results/id/metrics.json")
    accuracy = json.loads(metrics_file.read_text())[0]["ACC"]
    # BAG paper, Qwen3-VL-2B-Instruct, SLAKE MLE: 87.3% ± 0.4%.
    # Allow a two percentage point drop for a single run.
    assert accuracy >= 0.873 - 0.02, f"SLAKE accuracy {accuracy:.2%} fell below 85.3%"
