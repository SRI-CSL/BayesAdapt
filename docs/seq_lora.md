# Seq-LoRA in BAG

This implements the Qwen3-8B-Base ScienceQA experiment from
[Chen and Wang](https://openreview.net/forum?id=I7N01JSe99).
The reference is the [authors' implementation](https://github.com/toori999/seq-lora/tree/f3ea707).

## How it works

1. Train one ordinary LoRA adapter. This is the MAP checkpoint. Keep its weights fixed throughout the posterior fit.
2. Group training questions by grade. At the same MAP weights, estimate the loss curvature and gradient separately for each grade. Only the LoRA A matrices are uncertain. B stays fixed.
3. For each A matrix, find 64 shared directions where the average curvature is high. Project each grade's gradient and curvature into those directions. A local quadratic approximation gives a proposed change in the weights and an estimate of how precise that proposal is.
4. Process those proposals in grade order with a Kalman filter. Between grades, add uncertainty to allow the best weights to drift. Each grade then updates the mean and covariance. With zero drift this reduces to pooling the projected Gaussian observations, which is the connection to Laplace.
5. Draw 32 sets of adapter weights from the final distribution. Reuse the draws across questions and average their answer probabilities. Choose the perturbation scale on 500 training questions to target a KL divergence of about 0.05 from MAP. The reference also smooths the averaged probabilities with temperature 1.05. Set `optim.temperature=1` to disable smoothing.

The shared part of the two methods is the classification model and ASDL
Kronecker curvature calculation. BAG's Laplace baseline usually fits all
trainable adapter weights, optimizes a prior precision and samples logits
from a linearized model. Turning off drift alone does not reproduce that baseline.

## Run

Run these commands from the repository root with the project environment active.
The default benchmark uses CUDA and bfloat16. Each experiment uses seed 1.
Use a new log root for a different fit because BAG reuses existing outputs.

```bash
set -e
root=logs/scienceqa_run
model=Qwen/Qwen3-8B-Base  # or Qwen/Qwen3-8B
python train_and_evaluate.py +experiment=scienceqa_map hf_model="$model" log_root="$root" use_wandb=false
adapter="$root/$model/16bit/map/rank8/closed_choice/seed1/scienceqa"
python train_and_evaluate.py +experiment=seq_lora hf_model="$model" log_root="$root" lora.checkpoint="$adapter" use_wandb=false
for task in scienceqa_grade12 seq_obqa seq_arc_c seq_high_school seq_college seq_gpqa; do
    for method in scienceqa_map seq_lora; do
        python evaluate.py +experiment="$method" hf_model="$model" log_root="$root" \
            lora.checkpoint="$adapter" dataset@test_dataset="$task"
    done
done
# Optional ScienceQA baseline, tested on an 80 GB A100
python evaluate.py +experiment=scienceqa_laplace hf_model="$model" log_root="$root" lora.checkpoint="$adapter"
```

The MAP recipe uses 2,000 updates, two microbatches of four, and an increasing-grade curriculum.
An existing PEFT directory containing `adapter_model.safetensors` also works as
`lora.checkpoint`. Use the same backbone, answer token order, adapter rank and scaling.
To evaluate that checkpoint directly, use `evaluate.py +experiment=scienceqa_map`
with the same checkpoint and log root.

For the exact paper slices, append the following override to the Seq-LoRA fit,
pointing at a checkout of the reference code. BAG verifies the dataset checksum.
Without it, BAG preserves the source order within each grade before sorting
by token length. This can change which questions contribute to the first 32
gradient batches. Curvature uses every training example.

```bash
train_dataset.paper_orders=/path/to/seq-lora/seq_lora/data/paper_slice_orders.json.gz
```

The fit writes `posterior.pt` and `state_dict.pt` under the Seq-LoRA experiment
directory. Use `evaluate.py` with the same seed and log root to reuse them.
The saved logits are per draw, before averaging and smoothing. Metrics use
10 ECE bins for these experiments. BAG's other experiments default to 15.

| Test dataset override | Examples | Source |
|---|---:|---|
| scienceqa | 2,063 | Text-only closed-choice grades 2–11, test split |
| scienceqa_grade12 | 310 | All grade 12 splits |
| seq_obqa | 500 | OpenBookQA |
| seq_arc_c | 1,169 | ARC-Challenge |
| seq_high_school | 664 | MMLU high school physics, chemistry and biology |
| seq_college | 346 | MMLU college physics, chemistry and biology |
| seq_gpqa | 448 | GPQA Main, choices shuffled locally by seed |
| seq_arc_e | 2,372 | ARC-Easy, extra transfer task |

The shared four-token classifier masks unavailable answers. Questions with
more than four options are excluded. The transfer configurations use the
paper's prompts independently of existing BAG dataset configurations.

## Code guide

- `bayesadapt/datasets/scienceqa.py` builds prompts and keeps grade metadata.
- `bayesadapt/datasets/curriculum.py` defines the training order and slice boundaries.
- `bayesadapt/trainers/curriculum_trainer.py` trains the MAP adapter.
- `bayesadapt/trainers/seq_lora_trainer.py` orchestrates fitting, scale selection and evaluation.
- `bayesadapt/seq_lora/curvature.py` collects the per-slice statistics through BAG's Laplace backend.
- `bayesadapt/seq_lora/posterior.py` computes the shared basis and Kalman updates.
- `bayesadapt/seq_lora/predictive.py` samples and restores the adapter weights.

## Using another dataset

Choose a compatible collator, use the same model and answer labels for the
adapter and posterior, and set `optim.n_slices` for the posterior fit.
The dataset can be an ordinary BAG dataset. The default is a seeded shuffle
followed by approximately equal slices.

To define a curriculum, expose `dataset.curriculum_levels` as a sequence of
integers aligned with dataset indices. For example, levels `[2, 1, 2, 1]`
put examples 1 and 3 before examples 0 and 2. The curriculum trainer shuffles
within each level. With two slices, Seq-LoRA keeps each level together.
A dataset can optionally implement `predefined_slices(count)` to supply
exact index groups. Each index must appear exactly once.

The closed-choice datasets implement `batch_order(indices, tokenizer, max_length)`
to sort by token length within an existing group. This affects which examples
contribute to the gradient estimate. Other datasets keep their given order.

## BAG-only results

BAG trained both MAP adapters from scratch and constructed the ten slices from
the dataset's grades. Both models used seed 1 and the same plain prompts,
without a chat template. Three GPUs computed the independent slice statistics,
then BAG processed them in grade order. The commands above run sequentially.
The scale search selected 0.44559 for Base and 0.51259 for the instruction-tuned
model. The anchor KL values were 0.05190 and 0.05045 respectively.

Both models improved ECE and NLL on all seven tasks with Seq-LoRA relative to
MAP. Accuracy varied. Laplace had the lowest ScienceQA NLL on both models.
The paper reports 93.86% accuracy, 1.85% ECE and 0.14 NLL for Seq-LoRA on
ScienceQA with Base, averaged over five seeds. The instruction-tuned run
is an additional comparison.

Low-precision curvature factors occasionally produced small negative
eigenvalues. The BAG-only runs shift the affected projected matrices by
the magnitude of the negative minimum eigenvalue before applying damping.
The earlier reference-checkpoint run predates this correction.

### Qwen3-8B-Base

| Task | MAP acc % | ECE % | NLL | Brier | Seq acc % | ECE % | NLL | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ScienceQA | 94.04 | 3.73 | 0.177 | 0.086 | 93.84 | 1.56 | 0.142 | 0.083 |
| Grade 12 | 94.52 | 5.01 | 0.324 | 0.104 | 92.90 | 4.23 | 0.242 | 0.126 |
| OpenBookQA | 88.00 | 9.04 | 0.564 | 0.202 | 86.40 | 1.97 | 0.352 | 0.180 |
| ARC-Challenge | 92.04 | 6.80 | 0.426 | 0.145 | 91.62 | 1.38 | 0.241 | 0.123 |
| MMLU high school | 81.78 | 13.01 | 0.854 | 0.311 | 80.42 | 4.79 | 0.524 | 0.266 |
| MMLU college | 73.12 | 16.93 | 1.110 | 0.423 | 73.12 | 5.23 | 0.756 | 0.379 |
| GPQA Main | 34.38 | 35.78 | 2.092 | 0.926 | 34.60 | 22.06 | 1.548 | 0.795 |

Laplace on ScienceQA scored 94.13% accuracy, 1.08% ECE, 0.125 NLL and 0.074 Brier.

### Qwen3-8B

| Task | MAP acc % | ECE % | NLL | Brier | Seq acc % | ECE % | NLL | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ScienceQA | 94.33 | 4.24 | 0.214 | 0.095 | 93.80 | 1.27 | 0.139 | 0.083 |
| Grade 12 | 90.32 | 9.43 | 0.637 | 0.184 | 90.32 | 3.36 | 0.270 | 0.154 |
| OpenBookQA | 87.80 | 9.79 | 0.658 | 0.213 | 87.60 | 3.42 | 0.333 | 0.177 |
| ARC-Challenge | 91.19 | 7.53 | 0.558 | 0.165 | 91.70 | 2.64 | 0.256 | 0.128 |
| MMLU high school | 79.07 | 16.08 | 1.073 | 0.361 | 81.33 | 5.21 | 0.584 | 0.282 |
| MMLU college | 68.79 | 23.81 | 1.561 | 0.525 | 67.92 | 13.17 | 0.860 | 0.426 |
| GPQA Main | 31.25 | 44.36 | 2.473 | 1.025 | 32.59 | 28.30 | 1.719 | 0.849 |

Laplace on ScienceQA scored 94.28% accuracy, 1.15% ECE, 0.132 NLL and 0.079 Brier.

## Earlier comparison using the authors' MAP training script

The tables compare BAG on seed 1 with the [authors' five-seed results](https://github.com/toori999/seq-lora#main-results).
I trained the shared MAP checkpoint from scratch with their training script,
using the final update. I evaluated MAP and fit and evaluated Seq-LoRA in BAG.
Both use Qwen3-8B-Base in bfloat16, rank 8, and the same four answer tokens.
The authors' runner scored MAP at 94.38% on ScienceQA. BAG scored one more
question correctly on the same checkpoint.

The 5,991 training rows passed the paper's checksum. Independent curvature
estimates for the 10 grades ran across four GPUs. BAG combined them in
ascending grade order. The training KL was 0.0511 at tau 0.41186.
BAG stores a thin factorization of the input basis, solves the filter in
float64 and samples with its own seeded generator. The samples can differ
from the reference. The comparisons below use 32 draws and temperature 1.05.

Seq-LoRA improved NLL across all seven tasks. Grade 12 was the exception
for ECE and Brier. Its 310 examples make a small test set. The largest
ECE gap from the paper was MMLU high school. A single seed cannot establish
the size or stability of these differences.


### MAP

| Test | Acc % | ECE % | NLL | Brier |
|---|---:|---:|---:|---:|
| ScienceQA | 94.43 | 3.45 | 0.177 | 0.085 |
| Grade 12 | 93.87 | 4.97 | 0.336 | 0.105 |
| OpenBookQA | 88.40 | 8.41 | 0.546 | 0.196 |
| ARC-Challenge | 92.30 | 6.17 | 0.410 | 0.140 |
| MMLU high school | 81.48 | 13.30 | 0.845 | 0.308 |
| MMLU college | 73.12 | 16.79 | 1.103 | 0.426 |
| GPQA Main | 34.15 | 35.77 | 2.071 | 0.917 |

### Seq-LoRA

| Test | Acc % | ECE % | NLL | Brier | Paper acc % | Paper ECE % | Paper NLL |
|---|---:|---:|---:|---:|---:|---:|---:|
| ScienceQA | 94.04 | 1.62 | 0.135 | 0.079 | 93.86 | 1.85 | 0.14 |
| Grade 12 | 94.19 | 5.33 | 0.230 | 0.122 | 92.52 | 4.32 | 0.24 |
| OpenBookQA | 89.00 | 2.77 | 0.342 | 0.174 | 87.52 | 2.27 | 0.35 |
| ARC-Challenge | 92.30 | 1.08 | 0.231 | 0.118 | 91.50 | 1.47 | 0.24 |
| MMLU high school | 81.17 | 5.48 | 0.529 | 0.266 | 81.54 | 3.67 | 0.53 |
| MMLU college | 72.83 | 6.17 | 0.748 | 0.372 | 72.08 | 6.43 | 0.74 |
| GPQA Main | 35.94 | 20.51 | 1.534 | 0.782 | 35.04 | 20.73 | 1.52 |

### Smoothing check

Rescoring the saved Seq-LoRA logits at temperature 1.0 still gave lower NLL
than MAP on every task. ScienceQA ECE was 1.39% and NLL was 0.133.
On ARC-Challenge ECE was 1.43% and NLL was 0.233. This check held the
draws and tau fixed. The original scale search still used temperature 1.05.

### Independent checks

- Training a separate MAP adapter with BAG's `scienceqa_map` recipe from
  scratch for 2,000 steps gave 94.04% accuracy, 3.73% ECE, 0.176 NLL and
  0.086 Brier on ScienceQA. The comparison tables use the reference-trained
  adapter throughout.
- Re-evaluating the saved Seq-LoRA posterior on Grade 12 with the same
  RTX A6000 reproduced all four metrics. On an A100, one more question
  was wrong and accuracy was 93.87%. Expect small hardware-dependent differences.
- In small synthetic comparisons with the authors' implementation, the
  maximum absolute difference in the final weight-space posterior mean or
  covariance was below 0.000002 for both dense and compressed input factors.
  The unit tests also compare against explicit Kronecker matrices and the
  pooled solution with drift disabled.
- The shared Laplace backend accumulates curvature factors in place. For
  bias-free linear adapters it computes each example's gradient by multiplying
  the transposed output gradients by the inputs. This sums over tokens before
  storing the result. On the same 16-question batch, the first logit's
  gradient agreed with autograd to a relative error of about 1.2e-7.

### Laplace on ScienceQA

Using the same reference MAP checkpoint, BAG fit a Kronecker Laplace
approximation to all 146 trainable LoRA matrices. It used 1,000 marginal
likelihood steps and 1,000 logit samples per question. The full fit and
test ran on an A100 with 80 GB of memory.

| Method | Acc % | ECE % | NLL | Brier |
|---|---:|---:|---:|---:|
| MAP | 94.43 | 3.45 | 0.177 | 0.085 |
| Laplace | 94.33 | 0.94 | 0.127 | 0.075 |
| Seq-LoRA | 94.04 | 1.62 | 0.135 | 0.079 |

Laplace was best calibrated on the in-distribution test in this run.
The paper reports 94.03% accuracy, 1.20% ECE and 0.13 NLL for Laplace.
The transfer comparison above covers MAP and Seq-LoRA only.
