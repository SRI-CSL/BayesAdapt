import math
import torch
from torch.optim.lr_scheduler import _LRScheduler

class BLoBNLLScheduler(_LRScheduler):
    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_ratio: float,
        total_steps: int,
        last_epoch: int = -1,
    ):
        self.warmup_steps   = int(total_steps * warmup_ratio)
        self.total_steps = max(total_steps, self.warmup_steps + 1)
        super().__init__(optimizer, last_epoch)

    # ------------------------------------------------------------------ #
    def get_lr(self):
        step = self.last_epoch + 1  # PyTorch updates last_epoch *before* get_lr
        if step <= self.warmup_steps:
            factor = step / self.warmup_steps
        else:
            factor = max(
                0.0,
                (self.total_steps- step)
                / (self.total_steps - self.warmup_steps),
            )
        return [base_lr * factor for base_lr in self.base_lrs]


def blob_kl_period(num_samples, batch_size, gamma):
    return int(100 * (num_samples ** (math.pi / gamma)) / batch_size)


def blob_kl_weight(step, period, use_exponential=True, denom=None):
    """Cyclic BLoB weight for a zero-based step, independent of the learning rate."""
    if not use_exponential:
        return 1.0 / period
    if denom is None:
        denom = 2 ** (period + 1) - 1
    i = (step % period) + 1
    return 2 ** i / denom


class KLWeightScheduler:
    """Cycle the KL loss weight once per training step."""

    def __init__(self, num_samples, batch_size, gamma, use_exponential=True):
        self.period = blob_kl_period(num_samples, batch_size, gamma)
        if self.period < 1:
            raise ValueError("KL cycle must contain at least one step")
        self.use_exponential = use_exponential
        self._denom = 2 ** (self.period + 1) - 1
        self._step = 0

    def get_weight(self):
        return blob_kl_weight(self._step, self.period, self.use_exponential, self._denom)

    def step(self):
        self._step += 1


class BLoBKLScheduler(_LRScheduler):
    def __init__(self,
                 optimizer: torch.optim.Optimizer,
                 warmup_ratio: float,
                 total_steps: int,
                 num_samples: int, #size of dataset
                 batch_size: int,
                 gamma: float,
                 use_exponential: bool = True,
                 last_epoch: int = -1):
        self.warmup_steps   = int(total_steps * warmup_ratio)
        self.total_steps    = total_steps
        self.M = blob_kl_period(num_samples, batch_size, gamma)

        self.use_exponential = use_exponential
        self._denom         = 2 ** (self.M + 1) - 1
        self.last_pi        = 0.0           # updated every .step()
        super().__init__(optimizer, last_epoch)

    # ---------------------------------------------------------------------
    def get_lr(self):
        step = self.last_epoch
        # 1) linear warm-up → linear decay
        if step < self.warmup_steps:
            lin = step / max(1, self.warmup_steps)
        else:
            lin = max(
                0.0,
                (self.total_steps - step) / max(1, self.total_steps - self.warmup_steps)
            )
        self.last_pi = blob_kl_weight(step, self.M, self.use_exponential, self._denom)
        scale = lin * self.last_pi
        return [base_lr * scale for base_lr in self.base_lrs]
