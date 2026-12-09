# BayesAdapt (BAG) — Research Context & Agent Handoff

## Project & Authorship Context
- This repo contains code I wrote for **Bayesian low-rank adaptation (LoRA)** — specifically **BAG (Bayesian Adaptation Gym)**, accepted as an **Oral paper at UAI 2026**, along with my **ScalaBL** paper (UAI 2025) and other Bayesian LoRA baselines.
- The original codebase was written by me (pre-agents, using an LLM only for line completion). I understand it deeply and value keeping that understanding, so **keep me in the loop for major architectural changes**.
- I am deeply experienced in Bayesian LoRA and want to use/extend this repo to write conference-quality papers over the next 1–2 months.
- **Target deadlines**:
  - IJCAI: Jan 4
  - ACL: Jan 4
  - ICML: mid-Jan
  - UAI: ~Feb
  - ICCV: March

## Hard Rules
- **Work on the `new_methods` branch** for now.
- **Do NOT push to GitHub.**
- **Do NOT modify existing BAG trainers, wrappers, or datasets** unless explicitly approved (keep new methods cleanly additive).
- **No 4-bit quantization** for main evaluations — run 16-bit (`quantize_bits=16`, `bfloat16`).
- **Never cite papers by bare arXiv IDs**; refer to them by title/name, authors, and venue.

## Research Ideas & Open Problems
- Does Bayesian LoRA really learn meaningful uncertainty? (I suspect some SoTA methods like BLoB do not.)
- Variational inference over singular values (a major SoTA family including my own ScalaBL, plus recent work like SVE / PoLAR-VBLL).
- Bayesian active learning (BAG worked well on its original setup, but reproducing strong gains on other datasets has been hard).
- Finding datasets/tasks hard enough to genuinely require adaptation.
- Information geometry of Bayesian LoRA (Fisher matrix, Jacobian, natural gradients, etc.).
- Personalization (patient-level datasets like ISIC2019), Bayesian depth estimation (`AerialMetric` + Bayesian LoRA), Bayesian CellGemma, Bayesian REVE (EEG foundation model with patient-level data).
- Bayesian LoRA theory, posterior correction + Bayesian LoRA, Bayesian experimental design, continual learning, agentic AI, and moving Bayesian LoRA beyond classification (open-ended generation).

---

## Completed Work on `new_methods` (Ready for Larger-GPU Evaluation)

### 1. Prior Work Refresh (`prior_work/`)
- Refreshed `prior_work/` and `prior_work/README.md` with late-2026 papers/code including `seq_lora/` (NeurIPS 2026 paper, poster, official code), `polar_vbll/` (NeurIPS 2026), `generalized_laplace_active_subspaces/`, `ecr_lora/`, `singular_value_ensembles/code/` (ICML 2026), `caliber/paper_v2_spectra.pdf` (SPECTRA, NeurIPS 2026), and late-2026 preprints in `nov2026/`.
- Audited upstream code for `c_lora`, `gpan_lora`, `b_lora_xs`, `seq_lora`, and `sgp` (upstream caveats are summarized in `prior_work/README.md` and below).

### 2. New Baselines, Validation Calibration, and Dataset Implemented
Zero edits were made to existing BAG trainers/wrappers/datasets (only minimal re-exports in `bayesadapt/lorawrappers/__init__.py` and `bayesadapt/trainers/__init__.py`):

1. **Reusable Validation Calibration (`ValCalibrationMixin`)**:
   - Code: `bayesadapt/calibration.py`, `bayesadapt/trainers/calibrated_trainer.py`
   - Configs: `conf/val_calib/{none,temp_scale,clora,gpan}.yaml`, `conf/trainer/{calibrated,calibrated_vi}.yaml`
   - Supports optional validation early-stopping (`nll` or C-LoRA's `(1 - acc) * ece * 100`) and post-hoc BMA / mean-logit temperature scaling (saved to `metrics_val_calibrated.json` alongside raw `metrics.json`). Uses native `split="validation"` when available, or holds out a deterministic fallback split from `train` *before* `super().train()` so there is zero leakage.
2. **C-LoRA** *(Rahmati et al., NeurIPS 2025)* & **GPan-LoRA** *(ICML 2026)*:
   - Code: `bayesadapt/lorawrappers/{contextual_vi,clora,gpinfuser,gpan_lora}.py`, `bayesadapt/trainers/contextual_vi_trainer.py`
   - Configs: `conf/lora/wrapper/{clora,gpan_lora}.yaml`, `conf/trainer/contextual_vi.yaml`, `conf/optim/{contextual_vi,clora,gpan_lora}.yaml`
   - Faithful dual-optimizer setup (AdamW on `lora_A`/`lora_B`/infuser + SGD `lr=0.02` on `lora_E`/`lora_E_rho`) with a single backward pass via linearity of differentiation; KIU GP infuser matches upstream to `atol=1e-5`.
3. **B-LoRA-XS** *(Marszałek et al., EMNLP Findings 2025)* & **SWAG-LoRA**:
   - Code: `bayesadapt/lorawrappers/loraxs.py`, `bayesadapt/trainers/swag_trainer.py`
   - Configs: `conf/lora/loraxs.yaml` (`r=16`, 7 attn+MLP proj + `lm_head`, ~23–46× fewer params than `r=8` LoRA), `conf/lora/wrapper/loraxs.yaml`, `conf/trainer/swag.yaml`, `conf/optim/{swag,loraxs_swag}.yaml`
   - `LoRAXSWrapper` freezes SVD $B = U_r, A = \Sigma_r V_r^\top$ with rank clamping `r_eff = min(r, out, in)` for sliced `lm_head`; `SWAGTrainer` constructs `SWALR` lazily at `swag_start_step`, collects circular low-rank covariance buffers, and saves/loads `swag_state.pt`.
4. **Seq-LoRA** *(NeurIPS 2026)* & **ScienceQA Dataset**:
   - Code: `bayesadapt/seq_lora/{__init__,kfac,subspace,lgssm,tau}.py`, `bayesadapt/trainers/seq_lora_trainer.py`, `bayesadapt/datasets/scienceqa.py`
   - Configs: `conf/trainer/seq_lora.yaml`, `conf/optim/seq_lora.yaml`, `conf/dataset/{scienceqa,scienceqa_grade12}.yaml`
   - Post-hoc sequential exact-GGN K-FAC (ASDL) on `lora_A` weights → shared top-$L$ Kronecker eigenspace → per-module float64 Kalman filter → training-anchor KL calibration of `tau`; saves/loads `seq_lora_state.pt` and reuses saved `mle` checkpoints via `lora.load_mle_checkpoint=true`.
   - `ScienceQA` loads `tcallens/scienceqa-text-only` (Grades 2–11 ID with `grade_nums` / `slice_order_values` for natural curriculum slicing + Grade 12 OOD).
5. **Inducing-Flow Bayesian-LoRA (`sgp`)** *(ICML 2026)*:
   - Code: `bayesadapt/lorawrappers/inducing_flow.py`, `bayesadapt/trainers/inducing_flow_trainer.py`
   - Configs: `conf/lora/wrapper/inducing_flow.yaml` (upstream-faithful `[lm_head, q_proj]`, leaving `v_proj` deterministic), `conf/lora/wrapper/inducing_flow_factor_a.yaml` (all-layer `factor_a` Bayesian ablation), `conf/trainer/inducing_flow.yaml`, `conf/optim/inducing_flow.yaml`
   - Uses non-syncing `torch.linalg.cholesky_ex`, cached identity buffers, and clean toggles (`fix_cholesky_cache`, `mode="both_ab"|"factor_a"`, `sqrt_width_scaling`).
6. **Tests**:
   - `tests/test_new_baselines.py`: **16/16 passing** (upstream numerical parity against `prior_work/`, 2D+3D `fp32`/`bf16`, gradients, stochastic eval, `'lora_'` checkpoint round-trip, mini end-to-end `Seq-LoRA`, `SWAG`, and `ValCalibrationMixin`).

---

## Verified Empirical Summary (0.6B, 4B LLM, 4B VLM, 8B ScalaBL)

All 6 new baselines were verified on small/medium models (`16bit`, `seed=0`). Every method exhibits active posterior variance (`pstd > 1e-4`), strictly increases predictive entropy under OOD/image corruption, and beats `MLE`:

- **`Qwen/Qwen3-4B` on `winogrande_s`** (RTX 3080 Ti; logs in `/home/csamplawski/four/bayesadapt_logs/Qwen/Qwen3-4B/`, `bayesadapt_4b_diag/`, `bayesadapt_4b_loraxs_fixed/`):
  - Existing BAG baselines: `MLE` `ACC 0.7206 / ECE 0.2561 / NLL 2.5239` | `MCDropout` `0.7111 / 0.2628 / 2.4591` | `ScalaBL` `0.7151 / 0.1026 / 0.6109` | `BLoB` `0.7269 / 0.0997 / 0.5851`.
  - New baselines:
    - `Inducing-Flow` (1500 steps): **`ACC 0.7435`** (highest overall!), `ECE 0.1726 / NLL 0.7209 / Brier 0.4269` (`factor_a` ablation: `0.7143 / 0.1979 / 0.7799`).
    - `GPan-LoRA`: raw `0.7206 / 0.2009 / 1.1958`; `+val_calib=temp_scale` (`T=7.85`): **`ECE 0.0470 / NLL 0.5540 / Brier 0.3706`** (beats both `BLoB` and `ScalaBL`).
    - `C-LoRA`: `+val_calib=temp_scale` (`T=19.01`): `ACC 0.6930 / ECE 0.0572 / NLL 0.5931 / Brier 0.4051` (beats `MLE` & `ScalaBL`).
    - `SWAG-LoRA` (1600 steps / 10 epochs, `swag_start_ratio=0.5, swag_lr=2e-4, scale=2.0`): **`ACC 0.7230 / ECE 0.1422 / NLL 0.6945 / Brier 0.4108`** (`pstd=0.1413`).
    - `Seq-LoRA` (post-hoc on `MLE`, `8.0 GB` peak VRAM): `ACC 0.7088 / ECE 0.1600 / NLL 1.0018 / Brier 0.4467` (`pstd=0.1915`).
    - `B-LoRA-XS` (`64.5K` params — 46× fewer than LoRA; `1600` steps, `lr=1.5e-4, swag_lr=1.5e-4, scale=2.0`): `ACC 0.6819 / ECE 0.1858 / NLL 0.7758 / Brier 0.4823` (`pstd=0.1211`).
- **`Qwen/Qwen3-VL-4B-Instruct` on `slake` → `noisy_slake128` & 8-class `bloodmnist`** (Colab L4; downloaded logs in `/home/csamplawski/four/bayesadapt_vlm_logs/`):
  - `slake` → `noisy_slake128` OOD: `MLE` gets ID `ACC 0.8901 / ECE 0.0437 / NLL 0.2641` and OOD `ACC 0.8085 / ECE 0.0922 / NLL 0.4793`. All 6 new methods beat `MLE` on OOD calibration and strictly increase predictive entropy $H$ & `pstd` under $\sigma=128$ noise: `SWAG-LoRA` (OOD `ACC 0.8141 / ECE 0.0533 / NLL 0.4073`), `Inducing-Flow` (OOD `ECE 0.0268 / NLL 0.4230`), `GPan-LoRA` (OOD `ECE 0.0506 / 0.0418 cal / NLL 0.4290`), `B-LoRA-XS` (`64.5K` params, `lr=1.5e-4`: ID `ECE 0.0221`, OOD `ECE 0.0418 / NLL 0.4398`), `C-LoRA` (ID `ECE 0.0298 / NLL 0.2619`, OOD `ECE 0.0692 / NLL 0.4200`), `Seq-LoRA` (ID `ECE 0.0210`, OOD `ECE 0.0744`).
  - `bloodmnist` (8-class, `50/class` = 400 train images): `MLE` `ACC 0.7793 / BalACC 0.7501 / NLL 0.5916`; **`Inducing-Flow`** `0.8407 / 0.8295 / 0.4607`; **`B-LoRA-XS`** (`64.6K` params) `0.8378 / 0.8257 / 0.4513`; **`SWAG-LoRA`** `0.7968 / 0.7707 / 0.5746`; **`C-LoRA`** lowest `ECE 0.0196` (`0.0193` cal).
- **`Qwen/Qwen3-0.6B` on `scienceqa` (Grades 2–11 → Grade 12 OOD) & `expression_logic` → `circuit_logic`** (logs in `/home/csamplawski/four/bayesadapt_06b_*`):
  - `ScienceQA` 5,000-step overfit regime: `Seq-LoRA` beats `MLE` on every metric both ID (`ACC 0.8880 vs 0.8861, ECE 0.0173 vs 0.0591, NLL 0.2808 vs 0.3114`) and Grade 12 OOD (`ACC 0.9290, ECE 0.0342 vs 0.0466, NLL 0.2037 vs 0.2446`).
  - `expression_logic` → `circuit_logic`: `Inducing-Flow` (`+17.1%` OOD ACC) and `C-LoRA` (`+8.4%` OOD ACC, 2× lower OOD ECE) strongly beat `MLE`; `Seq-LoRA` cuts OOD ECE 3.7× (`0.1350 → 0.0366`).
- **`Qwen/Qwen3-8B` `ScalaBL` reproduction** (`winogrande_s`, Colab L4, `/home/csamplawski/four/bayesadapt_logs/Qwen/Qwen3-8B/`): `ACC 0.7703 / ECE 0.1183 / NLL 0.6448 / Brier 0.3618` (matches published BAG table).

---

## Critical Caveats & Hyperparameter Guidance for Larger Models (8B+ / Multi-GPU)

Read these carefully before launching multi-GPU sweeps on `Qwen3-8B`, `Qwen3-14B`, `Qwen3-VL-8B-Instruct`, Llama-3, etc.:

1. **`B-LoRA-XS` (`loraxs_swag`) learning rate sensitivity on 4B+ models**:
   - Because `LoRAXSWrapper` fixes `lora_A = diag(S_r) V_r^T`, `||lora_A||_F` grows with hidden width (`~10–19` on 0.6B vs `~18–40` on 4B, and larger still on 8B+).
   - **Pitfall**: High LRs (`lr=2e-3`) work on 0.6B and cold-start 8-class `bloodmnist`, but **collapse 4B+ binary tasks (`winogrande_s`, `slake`) into constant 50/50 predictions (`NLL ≈ 0.693`)**.
   - **Guidance**: `conf/optim/loraxs_swag.yaml` defaults to `lr=3e-4, swag_lr=2e-4, swag_scale=2.0, swag_start_ratio=0.5`. For **4B/8B/14B binary tasks**, use `optim.nll_optimizer.lr=1.5e-4 optim.swag_lr=1.5e-4` (or `1e-4` on 8B–14B); for cold-start multi-class tasks like `bloodmnist`, `1e-3`–`2e-3` works well.
2. **`SWAG-LoRA` (`swag`) step count on small datasets**:
   - On small datasets like `winogrande_s` (640 examples = 160 steps/epoch), BAG's default `5,000` steps is **31 epochs**. Starting SWAG at 70% (epoch 22) collects near-identical zero-gradient checkpoints (`pstd ≈ 0.008`, `NLL ≈ 2.60`).
   - **Guidance**: Keep SWAG runs around ~10–15 epochs on small datasets (e.g., `optim.max_train_steps=1600 optim.swag_start_ratio=0.5 optim.swag_lr=2e-4 optim.swag_scale=2.0 optim.swag_collect_freq=25`). On larger datasets (`scienceqa`, `slake`, `bloodmnist`) where 500–2,000 steps is 1.3–5 epochs, defaults work out of the box (scale `swag_collect_freq` / `swag_anneal_steps` proportionally if reducing `max_train_steps`).
3. **`Inducing-Flow` (`sgp`) upstream quirks & throughput**:
   - Upstream `sgp` (`inducing8.yaml`) only bayesianizes `[lm_head, q_proj]` and leaves `v_proj` as deterministic LoRA (which is why our default `conf/lora/wrapper/inducing_flow.yaml` targets `[lm_head, q_proj]`). Wrapping all 3 layers with `mode="both_ab", prior_sd=0.1, sqrt_width_scaling=true` severely underfits (`||ΔW||` is ~144× smaller than MLE). Use `+lora/wrapper=inducing_flow_factor_a` if testing an all-layer Bayesian ablation.
   - Upstream trains with `label_smoothing=0.05`, `entropy_weight=0.05`, `kl_weight=0.1` (warmed up over 1/3 of steps), and has a Cholesky cache-key bug replicated by default for upstream fidelity (toggle `lora.wrapper.fix_cholesky_cache=true` to ablate the mathematically clean version).
   - Step latency is higher than standard LoRA due to per-layer Cholesky + flow transforms; `optim.max_train_steps=1500` (400–500 on VLMs) converges strongly without needing 5,000 steps.
   - Posterior predictive std (`pstd`) is characteristically small (`0.002–0.008`) compared to `BLoB`/`ScalaBL`/`Seq-LoRA`, yet accuracy and calibration are strong — worth probing explicitly when investigating whether Bayesian LoRA learns true epistemic uncertainty vs label-smoothing/entropy regularization!
4. **`Seq-LoRA` post-hoc requirements, VRAM, and regime**:
   - Always requires an existing unwrapped `mle` checkpoint in the matching `expdir` (`lora.load_mle_checkpoint=true`).
   - ASDL exact-GGN Kronecker blocks (`A`/`B`) are immediately offloaded to CPU float32 in `bayesadapt/seq_lora/kfac.py` (~3.8 GB VRAM saved on 4B), so 4B LLMs (`8.0 GB`) and 4B VLMs (`11.2 GB`) run cleanly; on 8B+ models keep `optim.kfac_batch_size=2` (or `1` on 24 GB GPUs) and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
   - `Seq-LoRA` shines most when the base `MLE` checkpoint is overconfident/well-trained (e.g., `winogrande_s` 5k or `scienceqa` 5k). If `MLE` is underfit/uncalibrated-low (`ECE ~ 0.02`, e.g., 5-epoch `bloodmnist`), adding post-hoc variance slightly reduces accuracy without needing calibration.
5. **`C-LoRA` and `GPan-LoRA` rely on validation calibration in overfit regimes**:
   - Upstream KL weights are very small (`1.54e-8` for C-LoRA, `1e-4` for GPan-LoRA), so on 31-epoch `winogrande_s`, raw logits still overfit (especially C-LoRA). Pair them with `+val_calib=temp_scale`, `+val_calib=clora`, or `+val_calib=gpan` to match their papers' validation calibration/early-stopping behavior cleanly and without leakage.
   - `GPan-LoRA`'s KIU GP infuser adds ~2.5× trainable params (`7.31M` vs `2.97M` on 4B) and ~1.3× training step time.
6. **Environment & Dataset Notes**:
   - Local workstation scratch/cache: `/home/csamplawski/four` (~1 TB). Always set `HF_HUB_CACHE=/home/csamplawski/four/hf_cache/hub` (keep default `HF_DATASETS_CACHE` on the local box so cached `winogrande` stays found), `BNB_CUDA_VERSION=125` (local GLIBC 2.31), `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, and `WANDB_MODE=disabled` / `use_wandb=false` for smoke tests.
   - Existing `bayesadapt/datasets/obqa.py` and `arc.py` reference legacy un-namespaced HF IDs (`openbookqa`, `ai2_arc`) which error under newer `huggingface_hub` (`HfUriError`); leave existing files untouched unless I ask to patch them. `winogrande_s` (cached), `scienceqa`, `scienceqa_grade12`, `expression_logic`, `circuit_logic`, `slake`, `noisy_slake*`, and `bloodmnist` all load cleanly.
   - Google Colab GPU (`colab --auth=adc ...`) is available via Google AI Ultra (2,493 CUs remaining; no active sessions running — always `colab --auth=adc stop` when done and verify `Usage rate: 0.00/hr`), and I also have access to multi-GPU machines for scaling up.

---

## Quick-Start Multi-GPU Scaling Commands

Add `hydra/launcher=ray +hydra.launcher.ray.init.num_gpus=N +hydra.launcher.ray.remote.num_gpus=1 --multirun seed=0,1,2,3` to sweep across `N` GPUs (see `scripts/scalabl/*.sh` for BAG's Ray multirun template):

```bash
COMMON="hf_model=Qwen/Qwen3-8B quantize_bits=16 dataset@train_dataset=winogrande_s collate_fn=instruct samples.test.backbone=10 seed=0 gpu_id=0"

# MLE baseline (required first if running Seq-LoRA)
python train_and_evaluate.py $COMMON +lora=default

# C-LoRA & GPan-LoRA
python train_and_evaluate.py $COMMON +lora=default +lora/wrapper=clora trainer=contextual_vi optim=clora +val_calib=temp_scale
python train_and_evaluate.py $COMMON +lora=default +lora/wrapper=gpan_lora trainer=contextual_vi optim=gpan_lora +val_calib=temp_scale

# SWAG-LoRA & B-LoRA-XS (10-epoch schedule for small datasets like winogrande_s)
python train_and_evaluate.py $COMMON +lora=default trainer=swag optim=swag \
  optim.max_train_steps=1600 optim.swag_start_ratio=0.5 optim.swag_lr=2e-4 optim.swag_scale=2.0 optim.swag_collect_freq=25
python train_and_evaluate.py $COMMON +lora=loraxs +lora/wrapper=loraxs trainer=swag optim=loraxs_swag \
  optim.max_train_steps=1600 optim.nll_optimizer.lr=1.5e-4 optim.swag_lr=1.5e-4 optim.swag_scale=2.0 optim.swag_collect_freq=25

# Seq-LoRA (reuses MLE checkpoint)
python train_and_evaluate.py $COMMON +lora=default lora.load_mle_checkpoint=true trainer=seq_lora optim=seq_lora optim.kfac_batch_size=2

# Inducing-Flow Bayesian-LoRA (or +lora/wrapper=inducing_flow_factor_a)
python train_and_evaluate.py $COMMON +lora=default +lora/wrapper=inducing_flow trainer=inducing_flow optim=inducing_flow optim.max_train_steps=1500
```

## First-Turn Instruction for Next Agent
When you finish reading this, read the relevant code (`bayesadapt/`, `conf/`, `tests/test_new_baselines.py`) and `prior_work/README.md` to get your context up, and then report back without starting any major task.
