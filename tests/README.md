# Running BayesAdapt tests

Run commands from the repository root. If you need to set up the environment,
`uv sync --dev` installs pytest and pytest-xdist alongside the project dependencies.
Activate it with `source .venv/bin/activate` before running the commands below.

## Quick tests

```bash
python -m pytest tests/ -q -rs
```

The default suite checks transforms, collation, metrics, batch splitting, and
learning rate scheduling on CPU. It skips model training. The `-rs` flag shows
why tests were skipped.

To run a single file or list the available training cases without running them.

```bash
python -m pytest tests/test_transforms.py -v
python -m pytest tests/test_training.py --collect-only -q
```

## GPU training tests

Each case trains a fresh LoRA adapter for 5,000 steps with seed 0, then evaluates
it. Training requires `--run-training` and a visible CUDA GPU. The first run may
download model weights and datasets. Set `HF_HUB_OFFLINE=1` to use cached files only.

Start with one case on one GPU.

```bash
python -m pytest 'tests/test_training.py::test_blob[slake]' --run-training -v
```

The 8B tests use Qwen3-VL-8B-Instruct on `slake` and Qwen3-8B on `winogrande_s`.
Choose `test_mle`, `test_laplace`, `test_mcdropout`, `test_blob`, or `test_scalabl`. Omit the
bracketed dataset to run both. A separate `test_slake_mle_2b` case uses
Qwen3-VL-2B-Instruct.

## Parallel runs

Use one pytest-xdist worker per available GPU. Omit `-n` to run sequentially.

```bash
# BLoB on both datasets using two GPUs
python -m pytest tests/test_training.py::test_blob --run-training -n 2 -v

# All eight 8B cases using four GPUs
python -m pytest tests/test_training.py --run-training -n 4 -v -k "not 2b"
```

Remove `-k "not 2b"` to include the 2B case. To select specific GPUs, run
`nvidia-smi -L` and set `CUDA_VISIBLE_DEVICES` to a comma-separated list of
GPU UUIDs. UUIDs avoid ambiguity when CUDA and nvidia-smi order GPUs differently.
The tests fail if the worker count exceeds the visible GPU count.

## Results and logs

Each case writes `training.log`, checkpoints, and `logs/**/results/id/metrics.json`
under its own pytest temporary directory (`tmp_path`). Existing project runs
are never reused. Use `-vl` to see local variables, including `tmp_path`, on failure.
Copy any results you want to keep before pytest cleans up older temporary runs.

The tests compare each metric against the corresponding [BAG paper](https://arxiv.org/abs/2606.22188)
mean. These one-sided tolerances allow for variation in a single training run.

| Metric | Allowed regression |
| --- | --- |
| Accuracy | Up to 2.5 percentage points lower (2 for the 2B case) |
| ECE | Up to 0.025 higher |
| NLL | Up to 30% higher |
| Brier score | Up to 0.04 higher |

See [test_training.py](test_training.py) for the reference values and method settings.

## Laplace paper checks

```bash
python -m pytest tests/test_training.py::test_laplace --run-training -v
```

Each case trains a fresh 8B MLE adapter, fits the Kronecker Laplace
approximation and checks all four metrics. The seed 0 runs below used
an RTX A6000 for WinoGrande Small and an 80 GB A100 for SLAKE.

| Dataset | Source | Accuracy | ECE | NLL | Brier |
|---|---|---:|---:|---:|---:|
| WinoGrande Small | BAG paper | 0.760 | 0.189 | 0.605 | 0.414 |
| WinoGrande Small | Seed 0 | 0.766 | 0.195 | 0.606 | 0.414 |
| SLAKE | BAG paper | 0.891 | 0.109 | 0.320 | 0.190 |
| SLAKE | Seed 0 | 0.893 | 0.113 | 0.331 | 0.196 |
