python evaluate.py --multirun \
    hydra/launcher=ray \
    +hydra.launcher.ray.init.num_gpus=8 \
    +hydra.launcher.ray.remote.num_gpus=1 \
    +lora=default \
    hf_model=Qwen/Qwen3-VL-8B-Instruct \
    optim=laplace \
    trainer=laplace \
    lora.load_mle_checkpoint=True \
    +experiment=noisy_slake \
    seed=0,1,2,3\
    pbar=True \
    gpu_id=0 
