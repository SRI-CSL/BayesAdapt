from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
from torch import Tensor


def solve_xhat_from_grad(R: Tensor, g_x: Tensor) -> Tensor:
    """Compute mu = -(R^T R)^{-1} g_x where R is upper-triangular."""
    if g_x.ndim != 1:
        raise ValueError(f"g_x must be 1D, got shape={tuple(g_x.shape)}")
    if R.ndim != 2 or R.shape[0] != R.shape[1] or R.shape[0] != g_x.numel():
        raise ValueError(f"Shape mismatch: R={tuple(R.shape)}, g_x={tuple(g_x.shape)}")

    rhs = (-g_x).unsqueeze(-1)
    z = torch.linalg.solve_triangular(R.T, rhs, upper=False)
    mu = torch.linalg.solve_triangular(R, z, upper=True)
    return mu.squeeze(-1)


def _relative_eig_floor(evals: Tensor, eps_rel: float) -> Tensor:
    evals = evals.clamp_min(0.0)
    if eps_rel <= 0.0:
        return evals
    scale = torch.amax(evals)
    return evals.clamp_min(scale * float(eps_rel))


def build_global_kronecker_eigenspace(
    H_list: List[Tensor],
    G_B_list: List[Tensor],
    subspace_dim: int,
    eps_eig: float = 1e-6,
) -> Dict[str, Tensor]:
    """Construct top-L global Kronecker eigenspace from slice activation/output curvatures."""
    assert len(H_list) == len(G_B_list) and len(H_list) > 0
    T = len(H_list)
    device = H_list[0].device
    dtype = H_list[0].dtype
    k = H_list[0].shape[0]
    r = G_B_list[0].shape[0]

    H_bar = torch.zeros_like(H_list[0])
    G_B_bar = torch.zeros_like(G_B_list[0])
    for H_t, G_B_t in zip(H_list, G_B_list):
        H_bar = H_bar + H_t
        G_B_bar = G_B_bar + G_B_t
    H_bar = 0.5 * (H_bar + H_bar.T) / float(T)
    G_B_bar = 0.5 * (G_B_bar + G_B_bar.T) / float(T)

    alpha, U_H = torch.linalg.eigh(H_bar)
    beta, U_G = torch.linalg.eigh(G_B_bar)

    alpha = _relative_eig_floor(alpha, eps_eig)
    beta = _relative_eig_floor(beta, eps_eig)

    lam_flat = (alpha.unsqueeze(1) * beta.unsqueeze(0)).reshape(-1)
    L = min(int(subspace_dim), int(lam_flat.numel()))
    _, idx = torch.topk(lam_flat, k=L, largest=True, sorted=True)

    pair_i = idx // r
    pair_j = idx % r
    unique_i, inv_i = torch.unique(pair_i, return_inverse=True)
    unique_j, inv_j = torch.unique(pair_j, return_inverse=True)

    d_a = k * r
    U_lora = torch.zeros(d_a, L, device=device, dtype=dtype)
    for ell in range(L):
        u_i = U_H[:, int(pair_i[ell].item())]
        v_j = U_G[:, int(pair_j[ell].item())]
        U_lora[:, ell] = torch.ger(v_j, u_i).reshape(-1)

    return {
        "U_H": U_H.to(device=device, dtype=dtype),
        "alpha": alpha.to(device=device, dtype=dtype),
        "U_G": U_G.to(device=device, dtype=dtype),
        "beta": beta.to(device=device, dtype=dtype),
        "pair_i": pair_i.to(device=device),
        "pair_j": pair_j.to(device=device),
        "unique_i": unique_i.to(device=device),
        "inv_i": inv_i.to(device=device),
        "unique_j": unique_j.to(device=device),
        "inv_j": inv_j.to(device=device),
        "U_lora": U_lora,
        "r": torch.tensor(r),
        "k": torch.tensor(k),
    }


def _chol_upper(A: Tensor) -> Tensor:
    """Return upper-triangular Cholesky factor R such that R.T @ R = A."""
    A = 0.5 * (A + A.T)

    def _chol(mat: Tensor) -> Tensor:
        try:
            return torch.linalg.cholesky(mat, upper=True)
        except TypeError:
            return torch.linalg.cholesky(mat).transpose(-1, -2)

    try:
        return _chol(A)
    except torch.linalg.LinAlgError:
        pass

    eye = torch.eye(A.shape[0], device=A.device, dtype=A.dtype)
    diag_mean = torch.mean(torch.abs(torch.diagonal(A))).clamp_min(1.0)
    eps = torch.finfo(A.dtype).eps
    evals = torch.linalg.eigvalsh(A)
    min_eig = float(evals.min().item())
    base_jitter = max(1e-8 * float(diag_mean.item()), eps)
    jitter = max(base_jitter, -min_eig + base_jitter)

    for _ in range(8):
        try:
            return _chol(A + jitter * eye)
        except torch.linalg.LinAlgError:
            jitter *= 10.0

    evals_clipped = evals.clamp_min(base_jitter)
    evecs = torch.linalg.eigh(A).eigenvectors
    A_psd = (evecs * evals_clipped.unsqueeze(0)) @ evecs.T
    return _chol(0.5 * (A_psd + A_psd.T))


def materialize_mean_psd_from_factors(
    factors: List[Tensor],
    matrix_scale: float = 1.0,
    device: Optional[torch.device] = None,
    dtype: Optional[torch.dtype] = None,
) -> Tensor:
    """Average PSD matrices represented either densely (d x d) or as low-rank factors F (F F^T)."""
    if not factors:
        raise ValueError("factors must be non-empty")
    target_device = device or factors[0].device
    target_dtype = dtype or factors[0].dtype
    side = factors[0].shape[0]
    mean_psd = torch.zeros((side, side), device=target_device, dtype=target_dtype)
    scale = float(matrix_scale)

    for factor in factors:
        ft = factor.to(device=target_device, dtype=target_dtype)
        if ft.shape[0] == ft.shape[1]:
            mean_psd.add_(scale * 0.5 * (ft + ft.T))
        else:
            mean_psd.addmm_(ft, ft.T, beta=1.0, alpha=scale)

    mean_psd = mean_psd / float(len(factors))
    return 0.5 * (mean_psd + mean_psd.T)


def _project_psd_factor_to_basis(factor: Tensor, basis: Tensor, matrix_scale: float = 1.0) -> Tensor:
    scale = torch.as_tensor(matrix_scale, device=factor.device, dtype=factor.dtype)
    if factor.shape[0] == factor.shape[1]:
        proj = basis.T @ (scale * 0.5 * (factor + factor.T)) @ basis
    else:
        z = factor.T @ basis
        proj = scale * (z.T @ z)
    return 0.5 * (proj + proj.T)


def project_curvature_factors_to_subspace(
    H_factors: List[Tensor],
    G_B_factors: List[Tensor],
    subspace_info: Dict[str, Tensor],
    lambda_damp: float = 1e-4,
    H_matrix_scale: float = 1.0,
    G_matrix_scale: float = 1.0,
    work_device: Optional[torch.device] = None,
    out_device: Optional[torch.device] = None,
    dtype: Optional[torch.dtype] = None,
    return_h_x: bool = True,
) -> Tuple[List[Tensor], List[Tensor]]:
    """Project slice K-FAC factors into the Kronecker subspace and compute R_t (R_t^T R_t = H_x + lam I)."""
    if len(H_factors) != len(G_B_factors) or len(H_factors) == 0:
        raise ValueError("H_factors and G_B_factors must be non-empty and of equal length.")

    target_device = work_device or H_factors[0].device
    target_dtype = dtype or H_factors[0].dtype

    U_H = subspace_info["U_H"].to(device=target_device, dtype=target_dtype)
    U_G = subspace_info["U_G"].to(device=target_device, dtype=target_dtype)
    unique_i = subspace_info["unique_i"].to(device=target_device)
    inv_i = subspace_info["inv_i"].to(device=target_device)
    unique_j = subspace_info["unique_j"].to(device=target_device)
    inv_j = subspace_info["inv_j"].to(device=target_device)

    L = inv_i.shape[0]
    U_H_sel = U_H[:, unique_i]
    U_G_sel = U_G[:, unique_j]
    eye_L = torch.eye(L, device=target_device, dtype=target_dtype)

    H_x_list: List[Tensor] = []
    R_list: List[Tensor] = []
    for H_factor, G_factor in zip(H_factors, G_B_factors):
        H_proj = _project_psd_factor_to_basis(
            H_factor.to(device=target_device, dtype=target_dtype), U_H_sel, H_matrix_scale
        )
        G_proj = _project_psd_factor_to_basis(
            G_factor.to(device=target_device, dtype=target_dtype), U_G_sel, G_matrix_scale
        )
        A_t = H_proj[inv_i, :][:, inv_i]
        B_t = G_proj[inv_j, :][:, inv_j]
        H_x = 0.5 * (A_t * B_t + (A_t * B_t).T)
        R_t = _chol_upper(H_x + lambda_damp * eye_L)

        if out_device is not None:
            R_t = R_t.to(device=out_device, dtype=target_dtype)
            if return_h_x:
                H_x = H_x.to(device=out_device, dtype=target_dtype)
        if return_h_x:
            H_x_list.append(H_x)
        R_list.append(R_t)

    return H_x_list, R_list


def prepare_lgssm_observations(
    R_list: List[Tensor],
    mu_list: Optional[List[Tensor]] = None,
    y_list: Optional[List[Tensor]] = None,
) -> Tuple[List[Tensor], List[Tensor]]:
    """Build LGSSM observation matrices H_t = R_t and targets y_t = R_t mu_t."""
    T = len(R_list)
    if T == 0:
        raise ValueError("R_list is empty")
    L = R_list[0].shape[0]
    device = R_list[0].device
    dtype = R_list[0].dtype

    if mu_list is not None and y_list is not None:
        raise ValueError("Provide only one of mu_list or y_list.")

    H_obs_list = list(R_list)
    if y_list is not None:
        return H_obs_list, [y.to(device=device, dtype=dtype) for y in y_list]
    if mu_list is not None:
        return H_obs_list, [
            R_list[t] @ mu_list[t].to(device=device, dtype=dtype) for t in range(T)
        ]
    return H_obs_list, [torch.zeros(L, device=device, dtype=dtype) for _ in range(T)]
