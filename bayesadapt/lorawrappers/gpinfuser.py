from typing import Optional, Tuple

import torch
import torch.nn as nn
from gpytorch.utils.grid import ScaleToBounds
from linear_operator.utils.cholesky import psd_safe_cholesky


class SEKernel(nn.Module):
    """Squared-exponential kernel (adapted from GPan-LoRA gpinfuser)."""

    def __init__(self, lengthscale: float = 1.0):
        super().__init__()
        self.lengthscale = float(lengthscale)

    def forward(self, x1: torch.Tensor, x2: Optional[torch.Tensor] = None) -> torch.Tensor:
        if x1.ndimension() == 1:
            x1 = x1.unsqueeze(1)
        if x2 is not None:
            if x2.ndimension() == 1:
                x2 = x2.unsqueeze(1)
            if x1.size(-1) != x2.size(-1):
                raise RuntimeError("x1 and x2 must have the same number of dimensions!")
        else:
            x2 = x1
        diff = x1.unsqueeze(-2) - x2.unsqueeze(-3)
        sqdist = (diff ** 2).sum(dim=-1)
        return torch.exp(-0.5 * sqdist / (self.lengthscale ** 2))


class HyperbolicCrossDesign:
    """1D dyadic grid design with M = 2^deg - 1 inducing points (adapted from GPan-LoRA)."""

    def __init__(self, dyadic_sort: bool = True):
        self.dyadic_sort = dyadic_sort
        self.points: Optional[torch.Tensor] = None

    def __call__(self, deg: int, input_lb: float = 0.0, input_ub: float = 1.0):
        if self.dyadic_sort:
            if deg == 0:
                res = torch.empty(0)
            else:
                res_basis = torch.empty(0)
                for i in range(1, deg + 1):
                    increment_set = torch.arange(start=1, end=2 ** i, step=2) * (0.5 ** i)
                    res_basis = torch.cat((res_basis, increment_set), dim=0)
                res = res_basis * (input_ub - input_lb) + input_lb
        else:
            res_basis = torch.arange(start=1, end=2 ** deg, step=1) * (0.5 ** deg)
            res = res_basis * (input_ub - input_lb) + input_lb
        self.points = res
        return self


@torch.no_grad()
def inv_cholesky_transpose(K: torch.Tensor, jitter: float = 1e-6) -> torch.Tensor:
    """Return U = L^{-T} where K = L L^T, so K^{-1} = U U^T."""
    n = K.size(-1)
    eye = torch.eye(n, dtype=K.dtype, device=K.device)
    L = psd_safe_cholesky(K, jitter=jitter)
    U = torch.linalg.solve_triangular(L.transpose(-1, -2), eye, upper=True)
    return U


class KIU(nn.Module):
    """Kernel-Induced Uncertainty feature map k(x, U) L^{-T} (adapted from GPan-LoRA)."""

    def __init__(
        self,
        deg: int = 3,
        lengthscale: float = 1.0,
        grid_bounds: Tuple[float, float] = (-1.0, 1.0),
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.kernel = SEKernel(lengthscale=lengthscale)
        self.register_buffer("min_val", torch.tensor(grid_bounds[0], device=device, dtype=dtype))
        self.register_buffer("max_val", torch.tensor(grid_bounds[1], device=device, dtype=dtype))
        self.scale_to_bounds = ScaleToBounds(float(grid_bounds[0]), float(grid_bounds[1]))

        design = HyperbolicCrossDesign(dyadic_sort=True)(
            deg=deg, input_lb=grid_bounds[0], input_ub=grid_bounds[1]
        )
        design_points = design.points
        if design_points.ndimension() == 1:
            design_points = design_points.reshape(-1, 1)

        # Compute Cholesky in float32 for stability, then cast to target dtype/device
        covar = self.kernel(design_points.to(torch.float32))
        L_inv_T = inv_cholesky_transpose(covar, jitter=1e-6).to(device=device, dtype=dtype)
        design_points = design_points.to(device=device, dtype=dtype)

        self.register_buffer("design_points", design_points)
        self.register_buffer("L_inv_T", L_inv_T)
        self.grid_size = int(design_points.shape[0])

    def forward(self, x: torch.Tensor, flat_last_dim: bool = True) -> torch.Tensor:
        out = x.unsqueeze(dim=-1)  # (*lead, D, 1)
        out = self.kernel(out, self.design_points).to(dtype=self.L_inv_T.dtype)  # (*lead, D, M)
        out = out @ self.L_inv_T  # (*lead, D, M)
        if flat_last_dim:
            out = out.flatten(start_dim=-2)
        return out
