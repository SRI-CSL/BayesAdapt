"""Seq-LoRA in row-major PyTorch weight coordinates (Chen & Wang, 2026)."""

import torch


def compress(matrix, rank, generator):
    """Randomized PSD approximation. Return F with F F.T approximating the input."""
    n = matrix.size(0)
    if rank >= n:
        raise ValueError("Compression requires rank smaller than the matrix")
    sketch = torch.randn(n, min(n, rank + 8), generator=generator, dtype=matrix.dtype)
    q = sketch.to(matrix.device)
    for _ in range(3):
        q = torch.linalg.qr(matrix @ q, mode="reduced").Q
    values, vectors = torch.linalg.eigh(q.T @ matrix @ q)
    return (q @ vectors[:, -rank:]) * values[-rank:].clamp_min(0).sqrt()


def _eigenpairs(factors):
    # Rectangular factors are roots. Compute the eigenspace via a thin SVD
    # rather than materializing and diagonalizing a 4096 x 4096 matrix.
    if factors.size(1) != factors.size(2):
        roots = torch.cat(factors.unbind(), dim=1)
        vectors, singular, _ = torch.linalg.svd(roots, full_matrices=False)
        values = singular.square() / len(factors)
    else:
        values, vectors = torch.linalg.eigh(factors.mean(0))
    return values.clamp_min(values.max().clamp_min(0) * 1e-6), vectors


def _project(factors, basis):
    if factors.size(1) == factors.size(2):
        return basis.T @ factors @ basis
    projected = factors.transpose(-1, -2) @ basis
    return projected.transpose(-1, -2) @ projected


def project_slice_stats(outputs, inputs, gradients, dimension, damping):
    """Project all slices of one module into a shared Kronecker eigenbasis."""
    g, vg = _eigenpairs(outputs)
    h, vh = _eigenpairs(inputs)
    spectrum = h[:, None] * g[None, :]
    indices = spectrum.flatten().topk(min(dimension, spectrum.numel())).indices
    left, right = vg[:, indices % len(g)], vh[:, indices // len(g)]
    # Each basis vector is vec(left[:, i] outer right[:, i]).
    curvature = _project(outputs, left) * _project(inputs, right)
    precision = (curvature + curvature.mT) / 2
    # Low-precision K-FAC factors can have tiny negative eigenvalues that
    # grow in the Kronecker product. Shift only the affected slices before
    # solving for the Newton step and using the same precision in the filter.
    minimum = torch.linalg.eigvalsh(precision)[:, 0]
    precision.diagonal(dim1=-2, dim2=-1).add_((damping - minimum.clamp_max(0))[:, None])
    projected_grad = ((gradients @ right) * left).sum(dim=1)
    locations = torch.linalg.solve(precision, -projected_grad.unsqueeze(-1)).squeeze(-1)
    return left, right, precision, locations


def _positive_median(x, fallback):
    positive = x[torch.isfinite(x) & (x > 0)]
    return positive.median() if positive.numel() else x.new_tensor(fallback)


def drift_energy(precision, locations):
    """Robust typical change in the slice-wise Newton steps in curvature units."""
    if len(locations) == 1:
        return locations.new_tensor(1.)
    energy = locations.diff(dim=0).square() * precision.diagonal(dim1=-2, dim2=-1).mean(0)
    return _positive_median(torch.stack([_positive_median(row, 0.) for row in energy]), 1.)


def kalman_filter(precision, locations, process_var, initial_var=1.):
    """Random-walk Kalman updates in information form, returning the last marginal."""
    identity = torch.eye(precision.size(-1), device=precision.device, dtype=precision.dtype)
    mean = precision.new_zeros(precision.size(-1))
    covariance = initial_var * identity
    for t, (information, observation) in enumerate(zip(precision, locations, strict=True)):
        if t:
            covariance = covariance + process_var * identity
        prior = torch.linalg.solve(covariance, identity)
        covariance = torch.linalg.solve(prior + information, identity)
        covariance = (covariance + covariance.T) / 2
        mean = covariance @ (prior @ mean + information @ observation)
    return mean, covariance


def fit_modules(slices, dimension=64, damping=1e-4, observation_scale=2., process_var=1.,
                initial_var=1., shrink=0.05):
    """Each slice maps layer names to (output factor, input factor, gradient)."""
    projected = {}
    energies = []
    for name in slices[0]:
        blocks = zip(*(s[name] for s in slices))
        output, inputs, gradients = (torch.stack(group).double() for group in blocks)
        stats = project_slice_stats(output, inputs, gradients, dimension, damping)
        projected[name] = stats
        energies.append(drift_energy(*stats[2:]))

    scales = (torch.stack(energies) / torch.stack(energies).median()).pow(shrink).clamp(0.5, 2.)
    posterior = {}
    for (name, (left, right, precision, locations)), scale in zip(projected.items(), scales):
        mean, cov = kalman_filter(precision, observation_scale * locations,
                                  process_var * scale, initial_var)
        chol = torch.linalg.cholesky(cov + 1e-6 * torch.eye(len(mean), dtype=cov.dtype))
        posterior[name] = dict(left=left.float(), right=right.float(), mean=mean, chol=chol)
    return posterior
