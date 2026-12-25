# 🎒Bayesian Adaptation Gym
Bayesian Adaptation Gym (BAG) is a library for the Bayesian adaptation of LLMs and VLMs.

🎉 BAG has been accepted as an **Oral Paper** at UAI 2026! 🎉

[[📄paper]](https://arxiv.org/abs/2606.22188) [[🗣️talk video]](https://www.youtube.com/watch?v=Wnaucvfi4k8&t=1109s)



## ⚙️ Installation
BAG uses ``uv`` to manage requirements. Start by installing ``uv`` as described by the [official documentation](https://docs.astral.sh/uv/getting-started/installation).

Clone the code by running: ```git clone https://github.com/SRI-CSL/BayesAdapt.git```

Inside the ```BayesAdapt/``` directory run ```uv init``` to build the environment.

Then run ```source .venv/bin/activate``` to load the environment.

To use wandb, make sure the environment variable ```WANDB_ENTITY``` is set to your full wandb username.

## 🔬🧪 Running an experiment
BAG uses ```hydra``` configuration to define the parameters of an experiment, allowing us to control options from the command-line.
For example, we can train and evaluate a simple MLE adapter using the following Python command:
```bash
python train_and_evaluate.py \
    +lora=default \
    lora.config.r=8 \
    hf_model=Qwen/Qwen3-8B \
    dataset@train_dataset=winogrande_s \
    collate_fn=instruct \
    seed=0 \
    gpu_id=0
```
By default, this will automatically save a trained adapter and evaluation results to:

```logs/Qwen/Qwen3-8B/16bit/mle/rank8/instruct/seed0/winogrande_s```

### Dataset transforms

Each transform takes a sample dictionary and returns a sample dictionary.
`Compose` applies transforms in order before collation. Both training and evaluation
default to [resize.yaml](conf/transforms/resize.yaml), which limits the longest
image side to 224 pixels, preserves aspect ratio, and leaves smaller images and
text-only samples unchanged.

To train on SLAKE at up to 448 pixels while keeping evaluation at 224, run

```bash
python train_and_evaluate.py \
    +lora=default \
    hf_model=Qwen/Qwen3-VL-8B-Instruct \
    dataset@train_dataset=slake \
    collate_fn=vlm \
    train_transforms.transforms.0.max_size=448 \
    log_root=logs/slake_train448
```

Use `test_transforms.transforms.0.max_size` to change evaluation separately.
Choose a distinct `log_root` when comparing transforms because the default
experiment path omits transform settings.

To define a pipeline, copy `conf/transforms/resize.yaml` to a new file in the
same directory and edit its ordered list of transforms. For example, select
`custom.yaml` for training with `transforms@train_transforms=custom`.

### 🎁 Wrapping LoRA
From here its straightforward to apply a ```lorawrapper```. For example, for BLoB on the SLAKE dataset:
```bash
python train_and_evaluate.py \
    +lora=default \
    +lora/wrapper=blob \
    lora.config.r=8 \
    optim=vi \
    trainer=vi \
    optim.kl_optimizer.lr=0.01 \
    samples.test.backbone=10 \
    hf_model=Qwen/Qwen3-VL-8B-Instruct \
    dataset@train_dataset=slake \
    collate_fn=vlm \
    seed=0 \
    gpu_id=0
```

### 🧹 Experiment Sweeps
Using the ``ray`` plugin for ``hydra``, BAG can easily support massive parallel sweeps across any of the fields of the cfg. For example:
```bash
python train_and_evaluate.py --multirun \
    hydra/launcher=ray \
    +hydra.launcher.ray.init.num_gpus=8 \
    +hydra.launcher.ray.remote.num_gpus=1 \
    +lora=default \
    +lora/wrapper=mcdropout \
    lora.config.lora_dropout=0.1 \
    samples.test.backbone=10 \
    hf_model=Qwen/Qwen3-VL-2B-Instruct,Qwen/Qwen3-VL-4B-Instruct,Qwen/Qwen3-VL-8B-Instruct \
    dataset@train_dataset=slake,mmstar,MathVerse \
    collate_fn=vlm \
    pbar=False \
    seed=0,1,2,3\
    gpu_id=0 #ray will handle GPU allocation, so just set to GPU=0
```
Each field with commas denotes an axis of the sweep. In total this command will start ``3*3*4=36`` jobs using 8 workers.

## 🛠️ Exteding the code 
### Adding a new LoRA wrapper
To demonstrate how to add a new LoRA wrapper we look at ```bayesadapt/lorawrappers/mcdropout.py``` as an example:
```python
import torch
from .lorawrapper import LoraWrapper

class MCDropoutLoraWrapper(LoraWrapper):
    def __init__(*args, **kwargs):
        super().__init__(*args, **kwargs)

    def forward(self, x: torch.Tensor, *args, **kwargs):
        previous_dtype = x.dtype
        result = self.base_layer(x, *args, **kwargs)
        for active_adapter in self.active_adapters:
            if active_adapter not in self.lora_A.keys():
                continue
            x = x.to(self.lora_B[active_adapter].weight.dtype)
            dropout = self.lora_dropout[active_adapter]
            scaling = self.scaling[active_adapter]
            x = dropout.train()(x)  # always apply dropout even in eval mode
            lora_A = self.lora_A[active_adapter]
            lora_B = self.lora_B[active_adapter]
            result = result + lora_B(lora_A(x)) * scaling
        result = result.to(previous_dtype)
        return result
```
MCDropout is a simple approach which modifies the forward pass only slightly, but shows how we have complete control over the LoRA forward pass (note that ``lora_A`` and ``lora_B`` are just linear layers). We can also add new parameters and other state in the ``__init__`` function if desired.

Then to use a wrapper with ``hydra`` we just need to add new config file such as ``conf/lora/wrapper/mcdropout.yaml`` with the content:
```yaml
defaults:
  - default

_partial_: true
_target_: bayesadapt.lorawrappers.MCDropoutLoraWrapper
```
Any wrapper specific args can also be included here so they are controllable at the CLI. 

### Adding a new dataset
Adding a new dataset is easy with BAG. We show ``bayesadapt/datasets/obqa.py`` as an example:
```python
from torch.utils.data import Dataset
from datasets import load_dataset

prompt_template = "Answer the multiple choice question below. Output the letter of your choice only.\n{question}\nChoices:\n"
class OBQA(Dataset):
    labels = ['A', 'B', 'C', 'D']
    def __init__(self, split='train'):
        if split not in ['train', 'validation', 'test']:
            raise ValueError(f"Unknown split: {split}")
        self.data = load_dataset("openbookqa", "main")[split]

    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        label = self.labels.index(item['answerKey'])
        
        text_choices = item['choices']['text']
        label_choices = item['choices']['label']

        prompt = prompt_template.format(question=item['question_stem'])
        for letter, choice in zip(label_choices, text_choices):
            prompt += f"{letter}) {choice}\n"

        return {
            'prompt': prompt.strip(),
            'label': label,
            'question_id': item['id']
        }
```
To fit into the train and eval pipelines of BAG we just need a dataset with a ``__getitem__`` method that returns a dict with a ``prompt`` string, ``label`` integer, and unique ``question_id`` field. For vision datasets it can futher have an ``image`` field with a PIL image.

Then we again add a new config file ``conf/dataset/obqa.yaml``:
```yaml
_target_: bayesadapt.datasets.obqa.OBQA
split: train
```

### Extending the Trainer
The ```Trainer``` object is defined in a modular way to allow subclasses to make targeted changes. A high-level skeleton of the ```Trainer``` components which one would likely want to control is shown below:
```python
class Trainer:
    def __init__(self, cfg):
        pass

    def load_model(self):
        pass

    def load_lora(self):
        pass

    def wrap_lora_layers(self):
        pass

    def load_optimizer(self):
        pass

    def load_processor(self):
        pass

    def load_dataloaders(self):
        pass

    def compute_feats(self, inputs):
        pass

    def compute_logits(self, inputs):
        pass

    def train_step(self, batch):
        pass

    def evaluate_step(self, batch):
        pass
```









