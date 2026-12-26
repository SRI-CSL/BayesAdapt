python train_and_evaluate.py --multirun \
    hydra/launcher=ray \
    +hydra.launcher.ray.init.num_gpus=8 \
    +hydra.launcher.ray.remote.num_gpus=1 \
    +lora=default \
    +lora/wrapper=scalabl \
    optim=vi \
    trainer=vi \
    samples.test.backbone=10 \
    n_eval_trials=1 \
    lora.config.r=8 \
    hf_model=Qwen/Qwen3-VL-8B-Instruct\
    dataset@train_dataset=slake \
    collate_fn=vlm \
    pbar=True \
    seed=0,1,2,3\
    overwrite=True \
    gpu_id=0 #ray will handle CUDA_VISIBLE_DEVICES so we just set gpu_id=0 here

python evaluate.py --multirun \
    hydra/launcher=ray \
    +hydra.launcher.ray.init.num_gpus=8 \
    +hydra.launcher.ray.remote.num_gpus=1 \
    +lora=default \
    +lora/wrapper=scalabl \
    optim=vi \
    trainer=vi \
    samples.test.backbone=10 \
    lora.config.r=8 \
    hf_model=Qwen/Qwen3-VL-8B-Instruct\
    +experiment=noisy_slake \
    load_pretrained_checkpoint=True \
    seed=0,1,2,3\
    pbar=True \
    overwrite=True \
    gpu_id=0 #ray will handle CUDA_VISIBLE_DEVICES so we just set gpu_id=0 here
