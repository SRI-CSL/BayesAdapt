import torch
from torch import nn

from .blob import kl_div_stable
from .lorawrapper import LoraWrapper


class ContextualLoraWrapper(LoraWrapper):
    """Average the KL over this layer's draws within one training step."""

    def __init__(self, lora_layer, **kwargs):
        super().__init__(lora_layer, **kwargs)
        self.sampling = True
        self._kl_draws = []

    @property
    def kl_div(self):
        if not self._kl_draws:
            return None
        return torch.stack(self._kl_draws).mean()

    def clear_kl(self):
        self._kl_draws.clear()

    def sample(self, status=True):
        self.sampling = status

    def contextual_parameters(self):
        return self.lora_E.parameters()

    def posterior(self, name, z):
        raise NotImplementedError

    def mix(self, name, z, E):
        raise NotImplementedError

    def forward(self, x, *args, **kwargs):
        result = self.base_layer(x, *args, **kwargs)
        adapter_kls = []

        for name in self.active_adapters:
            if name not in self.lora_A:
                continue

            A, B = self.lora_A[name], self.lora_B[name]
            z = A(self.lora_dropout[name](x.to(A.weight.dtype)))
            mean, raw_scale = self.posterior(name, z)
            sigma = raw_scale.sigmoid().square()
            if self.training and torch.is_grad_enabled():
                adapter_kls.append(kl_div_stable(mean, sigma, 0.0, self.beta))

            E = mean
            if self.sampling:
                E = mean + sigma * torch.randn_like(mean)

            result = result + B(self.mix(name, z, E)) * self.scaling[name]

        if adapter_kls:
            self._kl_draws.append(torch.stack(adapter_kls).sum())
        return result.to(x.dtype)


class CLoraWrapper(ContextualLoraWrapper):
    """LoRA with a Gaussian rank-space matrix conditioned on each token."""

    def __init__(self, lora_layer, hidden_dim=64, beta=0.2, **kwargs):
        super().__init__(lora_layer, **kwargs)
        self.beta = beta
        self.lora_E = nn.ModuleDict()

        for name, A in self.lora_A.items():
            r = A.out_features
            self.lora_E[name] = nn.Sequential(
                nn.Linear(r, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 2 * r * r),
            ).to(A.weight)

    def posterior(self, name, z):
        return self.lora_E[name](z).chunk(2, dim=-1)

    def mix(self, name, z, E):
        r = z.shape[-1]
        return (E.unflatten(-1, (r, r)) @ z.unsqueeze(-1)).squeeze(-1)
