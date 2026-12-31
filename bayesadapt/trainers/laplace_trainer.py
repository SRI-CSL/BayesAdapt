import torch
from bayesadapt.laplace import Laplace
from .trainer import Trainer
from bayesadapt.utils import mask_choices

def sample_logits(mean, covariance, samples):
    """Factor each predictive covariance once, then draw all samples."""
    eye = torch.eye(covariance.size(-1), device=covariance.device)
    chol = torch.linalg.cholesky(covariance + 1e-6 * eye)
    noise = torch.randn(len(mean), samples, mean.size(-1), device=mean.device, dtype=chol.dtype)
    return mean[:, None, :] + noise @ chol.transpose(-1, -2)


class WrappedModel(torch.nn.Module):
    def __init__(self, model, autocast=False):
        super().__init__()
        self.model = model
        self.autocast = autocast

    def forward(self, **kwargs):
        kwargs.pop('labels', None)
        num_choices = kwargs.pop("num_choices", None)
        if self.autocast:
            # Limit the cast cache to one forward, as posterior draws change the weights.
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = self.model(**kwargs).logits[:, -1, :].float()
        else:
            logits = self.model(**kwargs).logits[:, -1, :]
        return mask_choices(logits, num_choices)

class LaplaceTrainer(Trainer):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.la = None

    @property
    def wrapper_name(self):
        return 'laplace'

    def train(self, save=True, use_wandb=True):
        if self.cfg.lora.get("checkpoint"):
            # The supplied MAP adapter is already trained. Fit Laplace in evaluate().
            if save:
                self.save_model()
            return
        super().train(save=save, use_wandb=use_wandb)

    def compute_logits(self, inputs):
        if self.model.training:
            return super().compute_logits(inputs)
        f_mu, f_var = self.la._glm_predictive_distribution(inputs)
        logits = sample_logits(f_mu, f_var, self.cfg.optim.predictive_samples)
        return mask_choices(logits, inputs.get("num_choices"))

    def evaluate_step(self, batch):
        inputs, labels, question_ids = batch
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        torch.cuda.reset_peak_memory_stats(self.device)
        start_event.record()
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

    def evaluate(self, **kwargs):
        self.model.eval()
        if self.la is None:
            self.la = Laplace(
                WrappedModel(self.model),
                'classification', 
                prior_precision=self.cfg.optim.prior_precision,
                subset_of_weights=self.cfg.optim.subset_of_weights,
                hessian_structure=self.cfg.optim.hessian_structure,
            )
            self.la.fit(self.trainloader)
            self.la.optimize_prior_precision(
                method=self.cfg.optim.method,
                n_steps=self.cfg.optim.n_steps,
                lr=self.cfg.optim.lr,
            )
        return super().evaluate(**kwargs)
