import os
from pathlib import Path
import json
import torch
import torch.nn.functional as F
import wandb
import hydra
from omegaconf import OmegaConf
from hydra.utils import instantiate
from hydra.core.hydra_config import HydraConfig
from tqdm import tqdm, trange
from accelerate.utils import set_seed
from peft import get_peft_model
from transformers import AutoModelForCausalLM, AutoConfig, BitsAndBytesConfig, AutoProcessor
from bayesadapt.utils import average_log_probs, brier_score, move_to_device, cycle, mask_choices
from peft.tuners.lora import LoraLayer, Linear, Linear4bit, Linear8bitLt
from torchmetrics.functional import calibration_error, accuracy

def load_lora_checkpoint(model, checkpoint):
    """Load a BAG state dict or a PEFT adapter into an already constructed model."""
    path = Path(checkpoint)
    if path.is_dir():
        path = path / ("state_dict.pt" if (path / "state_dict.pt").exists() else "adapter_model.safetensors")
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file
        state = load_file(str(path))
    else:
        state = torch.load(path, map_location="cpu", weights_only=True)
    state = {k.replace(".__adapter__.", ".default.").replace(".lora_A.weight", ".lora_A.default.weight")
              .replace(".lora_B.weight", ".lora_B.default.weight"): v for k, v in state.items()}
    # PEFT may also store the frozen head. Check the answer token rows.
    head = "base_model.model.lm_head.base_layer.weight"
    if head in state and not torch.equal(state.pop(head), model.get_parameter(head).detach().cpu()):
        raise ValueError("Checkpoint has different classifier weights or answer tokens")
    expected = {k for k in model.state_dict() if ".lora_A." in k or ".lora_B." in k}
    if not expected or state.keys() != expected:
        raise ValueError(f"LoRA checkpoint does not match model: {path}")
    model.load_state_dict(state, strict=False)


class Trainer:
    def __init__(self, cfg):
        self.cfg = cfg
        self.trainset_name = HydraConfig.get().runtime.choices['dataset@train_dataset']
        self.testset_name = HydraConfig.get().runtime.choices['dataset@test_dataset']
        set_seed(cfg.seed)
        os.makedirs(self.expdir, exist_ok=True)
        yaml_str = OmegaConf.to_yaml(cfg)
        with open(os.path.join(self.expdir, "config.yaml"), "w") as f:
            f.write(yaml_str)
        
        self.device = torch.device(f"cuda:{cfg.gpu_id}" if torch.cuda.is_available() else "cpu")
        self.load_processor()
        self.load_dataloaders()
        if hasattr(self.processor, 'tokenizer'):
            self.class_ids = self.processor.tokenizer.convert_tokens_to_ids(self.trainloader.dataset.labels)
        else:
            self.class_ids = self.processor.convert_tokens_to_ids(self.trainloader.dataset.labels)
        
        #we load the model lazily, only when self.model is called
        #this allows use to boot up the trainer quickly so we can inspect the expdir etc
        self._model = None

    @property
    def model(self):
        if self._model is None:
            self.load_model()
            if 'lora' in self.cfg:
                self.load_lora()
                if 'wrapper' in self.cfg.lora:
                    self.wrap_lora_layers()

            if self.cfg.load_pretrained_checkpoint:
                checkpoint_path = os.path.join(self.expdir, "state_dict.pt")
                sd = torch.load(checkpoint_path, map_location='cpu')
                self._model.load_state_dict(sd, strict=False)
                print('model loaded from', checkpoint_path)
            
            params_info_path = os.path.join(self.expdir, "param_counts.json")
            with open(params_info_path, "w") as f:
                json.dump(self.param_counts, f)

        return self._model


    @property
    def wrapper_name(self):
       if 'lora' in self.cfg:
           if 'wrapper' in self.cfg.lora:
               wrapper_name = HydraConfig.get().runtime.choices['lora/wrapper']
           else: #standard lora, no wrapper
               wrapper_name = 'mle' if self.cfg.optim.weight_decay == 0 else 'map'
       else:
           wrapper_name = 'zeroshot'
       return wrapper_name

    @property
    def expdir(self):
        r = self.cfg.lora.config.r if 'lora' in self.cfg else 0
        expdir = os.path.join(
            self.cfg.log_root,
            self.cfg.hf_model,
            f"{self.cfg.quantize_bits}bit",
            self.wrapper_name,
            f"rank{r}",
            HydraConfig.get().runtime.choices.collate_fn,
            f"seed{self.cfg.seed}",
            self.trainset_name,
        )
        return expdir

    @property
    def evaldir(self):
        eval_name = self.cfg.get('eval_name', self.testset_name)
        if self.trainset_name != eval_name:
            evaldir = os.path.join(self.expdir, 'results', 'ood', eval_name)
        else:
            evaldir = os.path.join(self.expdir, 'results', 'id')
        return evaldir

    @property
    def quantization_config(self):
        if self.cfg.quantize_bits == 4:
            return BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
        elif self.cfg.quantize_bits == 8:
            return BitsAndBytesConfig(load_in_8bit=True)
        elif self.cfg.quantize_bits == 16:
            return None
        else:
            raise ValueError(f"Unsupported quantization bits: {cfg.quantize_bits}")
    
    @property
    def torch_dtype(self):
        if self.cfg.quantize_bits == 4 or self.cfg.quantize_bits == 16:
            return torch.bfloat16
        elif self.cfg.quantize_bits == 8:
            return torch.float16
        else:
            raise ValueError(f"Unsupported quantization bits: {self.cfg.quantize_bits}")

    @property
    def model_class(self):
        if 'Qwen3-VL' in self.cfg.hf_model:
            from transformers import Qwen3VLForConditionalGeneration as model_class
        elif 'gemma-3' in self.cfg.hf_model:
            from transformers import Gemma3ForConditionalGeneration as model_class
        else:
            model_class = AutoModelForCausalLM
        return model_class


    def load_model(self):
        self.model_config = AutoConfig.from_pretrained(self.cfg.hf_model)
        self._model = self.model_class.from_pretrained(
            self.cfg.hf_model, 
            quantization_config=self.quantization_config,
            device_map=self.device,
            dtype=self.torch_dtype,
            tie_word_embeddings=False,
        )

        #some models share the weights between the embedding layer and lm_head
        #this is typically done to save memory for small models (i.e. Qwen2.5-0.5B)
        #so we explicitly untie the weights and copy the embedding weights to the lm_head
        #this ensures that only the last layer is stochastic during VI approaches
        if self.model_config.tie_word_embeddings:
            embed_weights = self._model.get_input_embeddings().weight.detach().clone()
            sd = {'weight': embed_weights}
            self._model.lm_head.load_state_dict(sd)
            self._model.config.tie_word_embeddings = False
            print("copied embedding weights to lm_head weights")

        #following the approach of Laplace LoRA
        #we only keep the classifier weights for the target classes
        #this often saves a lot of memory
        if self.class_ids is not None:
            classifier_weights = self._model.lm_head.weight.detach().clone()
            new_head = torch.nn.Linear(
                in_features=classifier_weights.shape[1],
                out_features=len(self.class_ids),
                bias=False,
                dtype=classifier_weights.dtype,
                device=classifier_weights.device,
            )
            selected_weights = classifier_weights[self.class_ids]
            sd = {'weight': selected_weights}
            new_head.load_state_dict(sd)
            self._model.register_module('lm_head', new_head)
            self._model.config.vocab_size = len(self.class_ids)

    def load_lora(self):
        self.peft_config = instantiate(self.cfg.lora.config, lora_alpha=self.cfg.lora.config.r*2)
        self.peft_config.target_modules = list(self.peft_config.target_modules) #make sure it's a list, otherwise save_pretrained fails
        self._model = get_peft_model(self._model, self.peft_config)
        
        #some methods like Laplace or TFB require starting from a pretrained MLE (unwrapped) LoRA checkpoint
        #we assume that the dir name is the name with the wrapper name replaced by 'mle'
        if self.cfg.lora.get("checkpoint"):
            load_lora_checkpoint(self._model, self.cfg.lora.checkpoint)
        elif self.cfg.lora.load_mle_checkpoint:
            mle_dir = self.expdir.replace(self.wrapper_name, 'mle')
            assert os.path.exists(mle_dir), f"Checkpoint dir {mle_dir} does not exist"
            mle_checkpoint = os.path.join(mle_dir, "state_dict.pt")
            sd = torch.load(mle_checkpoint, map_location='cpu')
            self._model.load_state_dict(sd, strict=False)
            print('unwrapped lora loaded from', mle_checkpoint)
        
        #include option to turn off grads of unwrapped LoRA parameters
        #this is mostly for temp scaling method
        for name, param in self._model.named_parameters():
            if param.requires_grad: #only update LoRA parameters
                param.requires_grad = self.cfg.lora.requires_grad

    def wrap_lora_layers(self):
        def wrap_layers(module, wrapper_fn, target_modules=[]):
            for name, child in module.named_children():
                is_target = name in target_modules
                is_lora = isinstance(child, LoraLayer)
                is_linear = isinstance(child, (Linear, Linear4bit, Linear8bitLt))
                if is_target and is_lora and is_linear:
                    module._modules[name] = wrapper_fn(child)
                else:
                    wrap_layers(child, wrapper_fn, target_modules)
        self.wrapper_fn = instantiate(self.cfg.lora.wrapper)
        wrap_layers(self._model, self.wrapper_fn, self.cfg.lora.wrapper.target_modules)
        self._model = self._model.to(self.device) #make sure modified layers are on the right device

    @property
    def param_counts(self):
        try:
            num_trainable_params, total_params = self._model.get_nb_trainable_parameters()
            num_base_params = total_params - num_trainable_params
        except: #not a LoRA model
            num_base_params = sum(p.numel() for p in self._model.parameters())
            num_trainable_params = 0
            total_params = num_base_params
        return {
            'num_trainable_params': num_trainable_params, 
            'num_total_params': total_params, 
            'num_base': num_base_params
        }

    def load_optimizer(self):
        decay_params, no_decay_params = [], []
        for n, p in self.model.named_parameters():
            if p.requires_grad:
                if any(nd in n for nd in self.cfg.optim.no_decay):
                    no_decay_params.append(p)
                else:
                    decay_params.append(p)
        params = [
            {"params": decay_params, "weight_decay": self.cfg.optim.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ]
        self.nll_optimizer = instantiate(self.cfg.optim.nll_optimizer, params)
        self.nll_scheduler = instantiate(self.cfg.optim.nll_scheduler, self.nll_optimizer)

    def load_processor(self):
        self.processor = AutoProcessor.from_pretrained(
            self.cfg.hf_model, 
            trust_remote_code=True, 
            padding_side='left'
        )

    def train_sampling(self, dataset):
        return {"shuffle": True}

    def test_sampling(self, dataset):
        return {"shuffle": False}

    def update_dataloaders(self, train_dataset=None, test_dataset=None):
        if train_dataset is not None:
            self.trainloader = torch.utils.data.DataLoader(
                train_dataset,
                batch_size=self.cfg.optim.batch_size,
                **self.train_sampling(train_dataset),
                num_workers=0,
                collate_fn=instantiate(self.cfg.collate_fn, self.processor)
            )
        if test_dataset is not None:
            self.testloader = torch.utils.data.DataLoader(
                test_dataset,
                batch_size=self.cfg.get("eval_batch_size", self.cfg.optim.batch_size),
                **self.test_sampling(test_dataset),
                num_workers=0,
                collate_fn=instantiate(self.cfg.collate_fn, self.processor)
            )
        
    def load_dataloaders(self):
        train_dataset = instantiate(
            self.cfg.train_dataset,
            split=self.cfg.optim.train_split,
            transforms=instantiate(self.cfg.train_transforms),
        )
        test_dataset = instantiate(
            self.cfg.test_dataset,
            split='test',
            transforms=instantiate(self.cfg.test_transforms),
        )
        self.update_dataloaders(train_dataset, test_dataset)

    def save_model(self):
        sd = self.model.state_dict()
        sd = {k: v for k, v in sd.items() if 'lora_' in k}
        torch.save(sd, os.path.join(self.expdir, "state_dict.pt"))
        print(f"Model saved to {self.expdir}")

    def compute_feats(self, inputs):
        try:
            model_output = self.model.model.model(**inputs) #peft models
        except:
            model_output = self.model.model(**inputs) #non-peft models
        feats = model_output.last_hidden_state[:, -1] #last layer, last token
        return feats #(batch_size, hidden_size)

    def compute_logits(self, inputs):
        #for sampling-based methods, we compute the forward pass multiple times
        #in total: num_samples = backbone_samples * last_layer_samples
        if self.model.training:
            backbone_samples = self.cfg.samples.train.backbone
            last_layer_samples = self.cfg.samples.train.last_layer
        else:
            backbone_samples = self.cfg.samples.test.backbone
            last_layer_samples = self.cfg.samples.test.last_layer
        
        num_choices = inputs.get("num_choices")
        if num_choices is not None:
            inputs = {k: v for k, v in inputs.items() if k != "num_choices"}

        logits = []
        for i in range(backbone_samples):
            feats = self.compute_feats(inputs)
            for j in range(last_layer_samples):
                logits_ij = self.model.lm_head(feats) # (batch_size, num_classes)
                logits.append(logits_ij)
        logits = torch.stack(logits, dim=1) # (batch_size, num_samples, num_classes)
        logits = mask_choices(logits, num_choices)
        return logits

    def train_step(self, batch):
        self.nll_optimizer.zero_grad()
        inputs, labels, question_ids = batch
        logits = self.compute_logits(inputs)
        log_probs = torch.log_softmax(logits, dim=-1)
        B, num_samples, num_classes = logits.shape
        labels = labels.unsqueeze(-1).expand(B, num_samples)
        acc = (log_probs.argmax(dim=-1) == labels).float().mean()
        nll_vals = F.nll_loss(
            log_probs.view(B * num_samples, num_classes),
            labels.reshape(B * num_samples),
            reduction="none"
        ).reshape(B, num_samples)
        nll_loss = nll_vals.mean()

        nll_loss.backward() 
        self.nll_optimizer.step()
        self.nll_scheduler.step()

        log = {
            'train/nll_loss': nll_loss.item(),
            'train/acc': acc.item(),
            'train/nll_lr': self.nll_optimizer.param_groups[0]["lr"],
        }
        return log
    
    def evaluate_step(self, batch):
        inputs, labels, question_ids = batch
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        torch.cuda.reset_peak_memory_stats(self.device)
        start_event.record()
        with torch.no_grad() and torch.inference_mode():
            logits = self.compute_logits(inputs)
        end_event.record()
        torch.cuda.synchronize()
        peak_memory = torch.cuda.max_memory_allocated(self.device)
        elapsed_time = start_event.elapsed_time(end_event)
        return {
            'logits': logits,
            'elapsed_time': elapsed_time,
            'peak_memory': peak_memory,
        }

    def next_train_batch(self, dataloader):
        batch = next(dataloader)
        batch = move_to_device(batch, self.device)
        return batch

    def train(self, save=True, use_wandb=True):
        self.load_optimizer()
        if use_wandb:
            wandb.init(
                project=self.cfg.wandb.project,
                name=self.expdir.replace('logs/', '').replace('/', '_'),
                entity=os.environ.get("WANDB_ENTITY", None),
                config=dict(self.cfg),
            )
        self.model.train()
        dataloader = cycle(self.trainloader)
        for step in trange(self.cfg.optim.max_train_steps, desc="Step", disable=not self.cfg.pbar):
            batch = self.next_train_batch(dataloader)
            log = self.train_step(batch)
            if use_wandb:
                wandb.log(log)
        del dataloader # needed to avoid hanging 
        if use_wandb:
            wandb.finish()
        if save:
            self.save_model()

    def predictive_log_probs(self, logits):
        return average_log_probs(logits)

    def evaluate(self, use_train=False, save=True, verbose=True):
        self.model.eval()
        if save:
            os.makedirs(self.evaldir, exist_ok=True)

        results = []
        seeds = torch.arange(self.cfg.seed, self.cfg.seed + self.cfg.n_eval_trials)
        for seed in seeds:
            set_seed(seed.item())
            dataloader = self.trainloader if use_train else self.testloader
            test_logits, test_labels, test_ids, elapsed_times, peak_memories = [], [], [], [], []
            for batch in tqdm(dataloader, desc="Testing", disable=not self.cfg.pbar):
                batch = move_to_device(batch, self.device)
                inputs, labels, question_ids = batch
                test_ids.extend(question_ids)
                eval_output = self.evaluate_step(batch)
                test_logits.append(eval_output['logits'].cpu())
                test_labels.append(labels.cpu())
                elapsed_times.append(eval_output['elapsed_time'])
                peak_memories.append(eval_output['peak_memory'])
            
            test_logits = torch.cat(test_logits, dim=0) # (num_examples, n_samples, n_classes)
            test_labels = torch.cat(test_labels, dim=0)
            warmup = 5 if len(elapsed_times) > 5 else 0
            elapsed_times = torch.tensor(elapsed_times[warmup:]) / 1000.0 #convert to seconds
            peak_memories = torch.tensor(peak_memories[warmup:]) / (1024 ** 3) #convert to GB

                
            logits_dict = dict(zip(test_ids, test_logits))

            if save:
                pt_fname = os.path.join(self.evaldir, f"test_logits_seed{seed.item()}.pt")
                torch.save(logits_dict, pt_fname)

            test_logits = test_logits.to(torch.float64) #use higher precision for stability
            test_logprobs = self.predictive_log_probs(test_logits) # (num_examples, n_classes)
            test_probs = torch.exp(test_logprobs)
            test_preds = test_logprobs.argmax(dim=-1)
            result = {'seed': seed.item()}
            result.update(self.param_counts)
            result['latency'] = elapsed_times.mean().item()
            result['peak_memory'] = peak_memories.mean().item()
            
            metric_kwargs = {'task': 'multiclass', 'num_classes': len(self.class_ids)}
            result['ACC'] = accuracy(test_preds, test_labels, **metric_kwargs).item()
            result['ECE'] = calibration_error(
                test_probs,
                test_labels,
                n_bins=self.cfg.get("ece_bins", 15),
                **metric_kwargs
            ).item()
            result['NLL'] = F.nll_loss(test_logprobs, test_labels, reduction="mean").item()
            result['Brier'] = brier_score(test_probs, test_labels).item()
            results.append(result)
            if verbose:
                print(result)
        
        if save:
            json_path = os.path.join(self.evaldir, "metrics.json")
            with open(json_path, "w") as f:
                json.dump(results, f)
                f.write("\n")
        return results, logits_dict
