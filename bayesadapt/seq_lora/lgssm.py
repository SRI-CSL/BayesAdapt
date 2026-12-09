from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import torch
from torch import Tensor


def kalman_filter(
    H_list: List[Tensor],
    y_list: List[Tensor],
    Q_list: List[Tensor],
    m1: Tensor,
    P1: Tensor,
) -> Tuple[List[Tensor], List[Tensor], List[Tensor], List[Tensor]]:
    """Standard Kalman filter for random-walk LGSSM in subspace R^L."""
    T = len(H_list)
    assert len(y_list) == T and len(Q_list) == T

    L = m1.shape[0]
    device = m1.device
    dtype = m1.dtype

    x_filt: List[Tensor] = []
    P_filt: List[Tensor] = []
    x_pred: List[Tensor] = []
    P_pred: List[Tensor] = []

    m_prev = m1.to(device=device, dtype=dtype)
    P_prev = P1.to(device=device, dtype=dtype)
    I_L = torch.eye(L, device=device, dtype=dtype)

    for t in range(T):
        H_t = H_list[t].to(device=device, dtype=dtype)
        y_t = y_list[t].to(device=device, dtype=dtype)
        Q_t = Q_list[t].to(device=device, dtype=dtype)

        x_t_pred = m_prev.clone()
        P_t_pred = P_prev if t == 0 else P_prev + Q_t

        HP = H_t @ P_t_pred
        S_t = 0.5 * (HP @ H_t.T + (HP @ H_t.T).T) + (1.0 + 1e-6) * I_L

        K_t = torch.linalg.solve(S_t, HP).T
        resid = y_t - (H_t @ x_t_pred)

        x_t_filt = x_t_pred + K_t @ resid
        P_t_filt = (I_L - K_t @ H_t) @ P_t_pred
        P_t_filt = 0.5 * (P_t_filt + P_t_filt.T)

        x_pred.append(x_t_pred)
        P_pred.append(P_t_pred)
        x_filt.append(x_t_filt)
        P_filt.append(P_t_filt)

        m_prev = x_t_filt
        P_prev = P_t_filt

    return x_filt, P_filt, x_pred, P_pred


@torch.no_grad()
def materialize_scalar_Q_list(
    var_list: Sequence[float],
    L: int,
    device: torch.device,
    dtype: torch.dtype,
) -> List[Tensor]:
    eye = torch.eye(L, device=device, dtype=dtype)
    return [float(var) * eye for var in var_list]


def _normalize_and_clip_scales(
    values: Sequence[float],
    *,
    clip_min: float,
    clip_max: float,
    shrink_exponent: float = 1.0,
) -> List[float]:
    values = [float(v) for v in values]
    positive = [v for v in values if math.isfinite(v) and v > 0.0]
    if not positive:
        return [1.0 for _ in values]
    denom = float(torch.tensor(positive, dtype=torch.float64).median().item())
    if not math.isfinite(denom) or denom <= 0.0:
        denom = sum(positive) / max(len(positive), 1)
    if not math.isfinite(denom) or denom <= 0.0:
        return [1.0 for _ in values]
    beta = float(min(max(float(shrink_exponent), 0.0), 1.0))
    scales = []
    for v in values:
        if math.isfinite(v) and v > 0.0:
            scale = math.exp(beta * math.log(max(v / denom, 1e-12)))
        else:
            scale = 1.0
        scales.append(float(min(max(scale, clip_min), clip_max)))
    return scales


def _median_positive_or_default(values: Tensor, default: float = 0.0) -> float:
    flat = values.detach().reshape(-1).to(dtype=torch.float64)
    flat = flat[torch.isfinite(flat) & (flat > 0.0)]
    if int(flat.numel()) == 0:
        return float(default)
    return float(flat.median().item())


def build_module_constant_q_scales(
    module_specs: List[Dict],
    module_R_lists: Dict[str, List[Tensor]],
    mu_global_list_raw: List[Tensor],
    *,
    clip_min: float = 0.5,
    clip_max: float = 2.0,
    shrink_exponent: float = 0.05,
) -> Dict[str, float]:
    """Curvature-normalized per-module drift prior for Q_t^(m) = s_Q * q_m * I."""
    if len(mu_global_list_raw) < 2:
        return {str(spec["name"]): 1.0 for spec in module_specs}

    raw_vals: List[float] = []
    names: List[str] = []
    for spec in module_specs:
        name = str(spec["name"])
        offset = int(spec["offset"])
        Lm = int(spec["L"])
        R_list = module_R_lists.get(name, [])
        if not R_list:
            raw_vals.append(1.0)
            names.append(name)
            continue

        curvature_diag = torch.zeros(Lm, dtype=torch.float64)
        for R_t in R_list:
            curvature_diag.add_(R_t.detach().to(device="cpu", dtype=torch.float64).pow(2).sum(dim=0))
        curvature_diag.div_(max(len(R_list), 1)).clamp_min_(0.0)

        gap_vals: List[float] = []
        for t in range(1, len(mu_global_list_raw)):
            delta = (
                mu_global_list_raw[t][offset : offset + Lm].to(dtype=torch.float64)
                - mu_global_list_raw[t - 1][offset : offset + Lm].to(dtype=torch.float64)
            )
            gap_vals.append(_median_positive_or_default(delta.pow(2) * curvature_diag, default=0.0))

        raw_vals.append(_median_positive_or_default(torch.tensor(gap_vals, dtype=torch.float64), default=1.0))
        names.append(name)

    scales = _normalize_and_clip_scales(
        raw_vals, clip_min=clip_min, clip_max=clip_max, shrink_exponent=shrink_exponent
    )
    return {name: scale for name, scale in zip(names, scales)}
