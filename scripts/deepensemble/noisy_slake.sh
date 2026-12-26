python evaluate.py --multirun \
    hydra/launcher=ray \
    +hydra.launcher.ray.init.num_gpus=8 \
    +hydra.launcher.ray.remote.num_gpus=1 \
    +lora=default \
    +lora/wrapper=deepensemble \
    hf_model=Qwen/Qwen3-VL-8B-Instruct \
    +experiment=noisy_slake \
    load_pretrained_checkpoint=True \
    lora.wrapper.ensemble_size=10 \
    samples.train.backbone=10 \
    samples.test.backbone=10 \
    seed=0,1,2,3\
    pbar=True \
    gpu_id=0 
