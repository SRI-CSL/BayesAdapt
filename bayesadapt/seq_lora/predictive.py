"""Draw one set of weight samples and reuse it for every input and scale."""

import math

import torch


def draw_deltas(posterior, samples, seed, device):
    generator = torch.Generator().manual_seed(seed)
    deltas = {}
    for name, module in posterior.items():
        noise = torch.randn(samples, len(module["mean"]), dtype=torch.float64, generator=generator)
        latent = module["mean"] + noise @ module["chol"].T
        left, right = module["left"].to(device), module["right"].to(device)
        # Each column pair is one Kronecker eigenvector. Avoid forming the full basis.
        deltas[name] = (left * latent.to(left).unsqueeze(1)) @ right.T
    return deltas


@torch.no_grad()
def sample_logits(model, inputs, deltas, tau):
    if tau == 0:
        return model(**inputs)[:, None]
    weights = [model.get_submodule(name).weight for name in deltas]
    original = [w.detach().clone() for w in weights]
    outputs = []
    try:
        for draw in zip(*deltas.values(), strict=True):
            # Always start from MAP to avoid accumulating roundoff.
            torch._foreach_copy_(weights, torch._foreach_add(original, list(draw), alpha=tau))
            outputs.append(model(**inputs))
    finally:
        torch._foreach_copy_(weights, original)
    return torch.stack(outputs, 1)


def select_tau(measure, maximum=1., low=0.05, high=0.0525):
    """Match KL(MAP || predictive) on training examples, with at most three probes."""
    if not (maximum > 0 and 0 < low <= high):
        raise ValueError("Invalid tau range or KL targets")
    probes = {}
    tau = min(0.5, maximum)
    for _ in range(3):
        kl = measure(tau)
        if not math.isfinite(kl):
            raise FloatingPointError("Nonfinite anchor KL")
        probes[tau] = kl
        if low <= kl <= high:
            return tau
        candidate = min(maximum, tau * math.sqrt(low / max(kl, 1e-12)))
        if candidate in probes:
            break
        tau = candidate
    # Interpolate if the direct and refined estimates bracket the target.
    if len(probes) == 3:
        (a, fa), (b, fb) = list(probes.items())[-2:]
        if (fa - low) * (fb - low) < 0:
            return a + (b - a) * (low - fa) / (fb - fa)
    return min(probes, key=lambda t: min(abs(probes[t] - low), abs(probes[t] - high)))
