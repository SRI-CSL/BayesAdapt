from __future__ import annotations

import math
from typing import Any, Optional

import torch
import torch.distributions as dist
import torch.nn as nn
import torch.nn.functional as F
from nflows.transforms.autoregressive import MaskedAffineAutoregressiveTransform
from peft.tuners.lora import LoraLayer

from .viwrapper import VILoraWrapper

_EPS = 1e-6
_HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)


def _inverse_softplus(x: float) -> float:
    return float(math.log(math.expm1(max(float(x), 1e-8))))


def _jittered_cholesky(m: torch.Tensor, eye: Optional[torch.Tensor] = None) -> torch.Tensor:
    n = m.shape[-1]
    if eye is None or eye.shape[0] != n or eye.device != m.device or eye.dtype != m.dtype:
        eye = torch.eye(n, device=m.device, dtype=m.dtype)
    m_sym = 0.5 * (m + m.transpose(-1, -2))
    diag_mean = m_sym.detach().diagonal().mean().clamp_min(1e-6)
    jitter = _EPS * diag_mean
    # Fast non-syncing Cholesky on GPU (avoids 228 cudaStreamSynchronize stalls per step)
    L, info = torch.linalg.cholesky_ex(m_sym + jitter * eye, check_errors=False)
    if m.device.type != "cuda":
        if int(info.item()) == 0:
            return L
        for _ in range(7):
            jitter = jitter * 10.0
            L, info = torch.linalg.cholesky_ex(m_sym + jitter * eye, check_errors=False)
            if int(info.item()) == 0:
                return L
        evals, evecs = torch.linalg.eigh(m_sym)
        m_psd = (evecs * evals.clamp_min(1e-5).unsqueeze(0)) @ evecs.transpose(-1, -2)
        return torch.linalg.cholesky(0.5 * (m_psd + m_psd.transpose(-1, -2)))
    return L


class InducingFlowLinear(nn.Module):
    """Upstream-code-faithful port of `InducingLinear` / `InducingMixin` (`sgp`, ICML 2026).

    Maintains internal variational & MAF flow parameters in float32 (matching upstream
    `_force_fp32_io`) while converting input/output tensors cleanly to/from the caller's
    dtype (e.g. bfloat16). Does not overwrite global RNG state in `__init__`.

    Setting `fix_cholesky_cache=False` (default) reproduces upstream `inducing_simple3.py`'s
    exact caching behavior; setting `fix_cholesky_cache=True` separates the prior-covariance
    and `Z Z^T` Cholesky caches cleanly for ablations.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        inducing_rows: Optional[int] = 9,
        inducing_cols: Optional[int] = 9,
        prior_sd: float = 0.1,
        init_lamda: float = 1e-3,
        learn_lamda: bool = True,
        max_lamda: Optional[float] = 0.03,
        whitened_u: bool = True,
        max_sd_u: Optional[float] = 0.1,
        sqrt_width_scaling: bool = True,
        cache_cholesky: bool = True,
        flow_hidden_features: int = 16,
        flow_dropout: float = 0.1,
        fix_cholesky_cache: bool = False,
        blobsample: bool = True,
        device=None,
    ):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.has_bias = bool(bias)
        self.whitened_u = bool(whitened_u)
        self._weight_shape = (self.out_features, self.in_features)
        self._d_out = self.out_features
        self._d_in = self.in_features + int(self.has_bias)
        self.inducing_rows = int(inducing_rows) if inducing_rows else max(2, int(self._d_out ** 0.5))
        self.inducing_cols = int(inducing_cols) if inducing_cols else max(2, int(self._d_in ** 0.5))

        self.prior_sd = float(prior_sd) / (self._d_in ** 0.5) if sqrt_width_scaling else float(prior_sd)
        self.max_sd_u = float(max_sd_u) if max_sd_u is not None else None
        self.max_lamda = float(max_lamda) if max_lamda is not None else None
        self._caching_mode = bool(cache_cholesky)
        self.fix_cholesky_cache = bool(fix_cholesky_cache)
        self.blobsample = bool(blobsample)

        init_lam_t = torch.tensor(_inverse_softplus(init_lamda), dtype=torch.float32, device=device)
        if learn_lamda:
            self._lamda = nn.Parameter(init_lam_t)
        else:
            self.register_buffer("_lamda", init_lam_t)

        self.inducing_mean = nn.Parameter(
            torch.randn(self.inducing_rows, self.inducing_cols, dtype=torch.float32, device=device)
        )
        self._inducing_sd = nn.Parameter(
            torch.full(
                (self.inducing_rows, self.inducing_cols),
                _inverse_softplus(1e-3),
                dtype=torch.float32,
                device=device,
            )
        )

        self.row_flow = MaskedAffineAutoregressiveTransform(
            features=self.inducing_cols,
            hidden_features=int(flow_hidden_features),
            dropout_probability=float(flow_dropout),
        )
        for layer in self.row_flow.autoregressive_net.modules():
            if isinstance(layer, nn.Linear):
                torch.nn.utils.spectral_norm(layer)
        if device is not None:
            self.row_flow = self.row_flow.to(device=device, dtype=torch.float32)

        self.alpha_row = 0.01
        self.alpha_col = 0.01
        self.z_row = nn.Parameter(
            torch.randn(self.inducing_rows, self._d_out, dtype=torch.float32, device=device)
            * (self.inducing_rows ** -0.5)
        )
        self.z_col = nn.Parameter(
            torch.randn(self.inducing_cols, self._d_in, dtype=torch.float32, device=device)
            * (self.inducing_cols ** -0.5)
        )
        self.z_row_rho = nn.Parameter(
            torch.full((self.inducing_rows,), _inverse_softplus(0.001), dtype=torch.float32, device=device)
        )
        self.z_col_rho = nn.Parameter(
            torch.full((self.inducing_cols,), _inverse_softplus(0.001), dtype=torch.float32, device=device)
        )
        self._d_row = nn.Parameter(
            torch.full((self.inducing_rows,), _inverse_softplus(1e-3), dtype=torch.float32, device=device)
        )
        self._d_col = nn.Parameter(
            torch.full((self.inducing_cols,), _inverse_softplus(1e-3), dtype=torch.float32, device=device)
        )
        self.register_buffer(
            "_eye_r", torch.eye(self.inducing_rows, dtype=torch.float32, device=device), persistent=False
        )
        self.register_buffer(
            "_eye_c", torch.eye(self.inducing_cols, dtype=torch.float32, device=device), persistent=False
        )

        self._u = None
        self.reset_cache()

    def reset_cache(self):
        self._L_r_cached = None
        self._L_c_cached = None
        self._L_r_z_cached = None
        self._L_c_z_cached = None
        self._row_transform_cached = None
        self._col_transform_cached = None
        self._u_cache = None
        self._u_middle = None

    def d_row(self) -> torch.Tensor:
        return F.softplus(self._d_row).diag_embed()

    def d_col(self) -> torch.Tensor:
        return F.softplus(self._d_col).diag_embed()

    def get_z_row_rho(self) -> torch.Tensor:
        return F.softplus(self.z_row_rho).view(-1, 1)

    def get_z_col_rho(self) -> torch.Tensor:
        return F.softplus(self.z_col_rho).view(-1, 1)

    def get_z_row(self) -> torch.Tensor:
        if not self.blobsample:
            return self.z_row
        eps = torch.rand_like(self.z_row)
        return self.z_row + self.alpha_row * eps * self.get_z_row_rho()

    def get_z_col(self) -> torch.Tensor:
        if not self.blobsample:
            return self.z_col
        eps = torch.rand_like(self.z_col)
        return self.z_col + self.alpha_col * eps * self.get_z_col_rho()

    def lamda(self) -> torch.Tensor:
        lam = F.softplus(self._lamda)
        if self.max_lamda is not None:
            lam = lam.clamp(0.0, self.max_lamda)
        return lam

    def inducing_sd(self) -> torch.Tensor:
        sd = F.softplus(self._inducing_sd)
        if self.max_sd_u is not None:
            sd = sd.clamp(0.0, self.max_sd_u)
        return sd

    def inducing_dist(self) -> dist.Normal:
        return dist.Normal(self.inducing_mean, self.inducing_sd())

    def inducing_prior_dist(self) -> dist.Normal:
        loc = self.z_row.new_zeros(self.inducing_rows, self.inducing_cols)
        scale = self.z_row.new_ones(self.inducing_rows, self.inducing_cols)
        return dist.Normal(loc, scale)

    def prior_inducing_row_cov(self) -> torch.Tensor:
        z_row = self.get_z_row()
        d_r = F.softplus(self._d_row)
        return z_row @ z_row.t() + torch.diag(d_r * d_r)

    def prior_inducing_col_cov(self) -> torch.Tensor:
        z_col = self.get_z_col()
        d_c = F.softplus(self._d_col)
        return z_col @ z_col.t() + torch.diag(d_c * d_c)

    def prior_inducing_row_scale_tril(self) -> torch.Tensor:
        if self._L_r_cached is None:
            L = _jittered_cholesky(self.prior_inducing_row_cov(), self._eye_r)
            if self._caching_mode:
                self._L_r_cached = L
            return L
        return self._L_r_cached

    def prior_inducing_col_scale_tril(self) -> torch.Tensor:
        if self._L_c_cached is None:
            L = _jittered_cholesky(self.prior_inducing_col_cov(), self._eye_c)
            if self._caching_mode:
                self._L_c_cached = L
            return L
        return self._L_c_cached

    def compute_row_transform(self, row_chol: torch.Tensor) -> torch.Tensor:
        if self._row_transform_cached is None:
            T = torch.cholesky_solve(self.z_row, row_chol).t()
            if self._caching_mode:
                self._row_transform_cached = T
            return T
        return self._row_transform_cached

    def compute_col_transform(self, col_chol: torch.Tensor) -> torch.Tensor:
        if self._col_transform_cached is None:
            T = torch.cholesky_solve(self.z_col, col_chol)
            if self._caching_mode:
                self._col_transform_cached = T
            return T
        return self._col_transform_cached

    def sample_u(self) -> torch.Tensor:
        if self.blobsample:
            u0 = self.inducing_mean + self.inducing_sd() * torch.randn_like(self.inducing_mean)
        else:
            u0 = self.inducing_mean
        u1, logdet_row = self.row_flow(u0)
        if torch.is_grad_enabled():
            self._u_cache = {"u0": u0, "u1": u1, "logdet_row": logdet_row}
        return u1.view(self.inducing_rows, self.inducing_cols)

    def conditional_mean_and_noise(
        self,
        u: torch.Tensor,
        row_chol: torch.Tensor,
        col_chol: torch.Tensor,
    ):
        row_transform = self.compute_row_transform(row_chol)
        col_transform = self.compute_col_transform(col_chol)
        M_w = row_transform @ u @ col_transform

        if not self.blobsample:
            return M_w, torch.zeros_like(M_w)

        e1 = torch.randn(self._d_out, self._d_in, device=u.device, dtype=u.dtype)
        e2 = torch.randn(self.inducing_rows, self.inducing_cols, device=u.device, dtype=u.dtype)
        e3 = torch.randn(self.inducing_rows, self.inducing_cols, device=u.device, dtype=u.dtype)
        e4 = torch.randn(self.inducing_rows, self.inducing_cols, device=u.device, dtype=u.dtype)

        if self.fix_cholesky_cache:
            if self._L_r_z_cached is None:
                L_r = _jittered_cholesky(self.z_row @ self.z_row.t(), self._eye_r)
                if self._caching_mode:
                    self._L_r_z_cached = L_r
            else:
                L_r = self._L_r_z_cached
            if self._L_c_z_cached is None:
                L_c = _jittered_cholesky(self.z_col @ self.z_col.t(), self._eye_c)
                if self._caching_mode:
                    self._L_c_z_cached = L_c
            else:
                L_c = self._L_c_z_cached
        else:
            # Matches upstream inducing_simple3.py exact cache reuse behavior
            if self._L_r_cached is None:
                L_r = _jittered_cholesky(self.z_row @ self.z_row.t(), self._eye_r)
                if self._caching_mode:
                    self._L_r_cached = L_r
            else:
                L_r = self._L_r_cached
            if self._L_c_cached is None:
                L_c = _jittered_cholesky(self.z_col @ self.z_col.t(), self._eye_c)
                if self._caching_mode:
                    self._L_c_cached = L_c
            else:
                L_c = self._L_c_cached

        d_r = F.softplus(self._d_row).unsqueeze(1)
        d_c = F.softplus(self._d_col).unsqueeze(0)
        u_bar = (
            self.z_row @ e1 @ self.z_col.t()
            + (L_r @ e2) * d_c
            + d_r * (e3 @ L_c.t())
            + d_r * e4 * d_c
        )
        return M_w, e1 - row_transform @ u_bar @ col_transform

    def sample_shaped_parameters(self):
        u = self._u if self._u is not None else self.sample_u()
        self._u = None
        row_chol = self.prior_inducing_row_scale_tril()
        col_chol = self.prior_inducing_col_scale_tril()
        if self.whitened_u:
            u = row_chol @ u @ col_chol.t()
        self._u_middle = u

        mean, noise = self.conditional_mean_and_noise(u, row_chol, col_chol)
        parameters = self.prior_sd * (mean + self.lamda() * noise)
        if self.has_bias:
            w, b = parameters[:, :-1], parameters[:, -1]
        else:
            w, b = parameters, None
        return w.view(self._weight_shape), b

    def conditional_kl_divergence(self) -> torch.Tensor:
        lam = self.lamda().clamp_min(_EPS)
        return self._d_in * self._d_out * (0.5 * lam ** 2 - lam.log() - 0.5)

    def kl_divergence(self) -> torch.Tensor:
        if self._u_cache is None:
            return self.conditional_kl_divergence()
        u0 = self._u_cache["u0"]
        u1 = self._u_cache["u1"]
        ldj = self._u_cache["logdet_row"]
        sd = self.inducing_sd().clamp_min(_EPS)
        log_q0 = (-0.5 * ((u0 - self.inducing_mean) / sd) ** 2 - sd.log() - _HALF_LOG_2PI).sum()
        log_pu = (-0.5 * (u1 ** 2) - _HALF_LOG_2PI).sum()
        return (log_q0 - ldj.sum() - log_pu) + self.conditional_kl_divergence()

    @property
    def kl_div(self) -> torch.Tensor:
        return self.kl_divergence()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ext_dtype = x.dtype
        w, b = self.sample_shaped_parameters()
        out = F.linear(x.to(torch.float32), w, b)
        return out.to(ext_dtype)


class InducingFlowLoraWrapper(VILoraWrapper):
    """Inducing-Flow Bayesian-LoRA (`sgp`, ICML 2026) wrapper.

    By default (`mode="both_ab"`), replaces both `lora_A` and `lora_B` with
    `InducingFlowLinear`, faithfully matching upstream `bayesianize.py`.
    Also supports `mode="factor_a"` (inducing flow on `lora_A`, standard deterministic `lora_B`).
    """

    def __init__(
        self,
        lora_layer: LoraLayer,
        mode: str = "both_ab",
        inducing_rows: int = 9,
        inducing_cols: int = 9,
        prior_sd: float = 0.1,
        init_lamda: float = 1e-3,
        learn_lamda: bool = True,
        max_lamda: float = 0.03,
        whitened_u: bool = True,
        max_sd_u: float = 0.1,
        sqrt_width_scaling: bool = True,
        cache_cholesky: bool = True,
        flow_hidden_features: int = 16,
        flow_dropout: float = 0.1,
        fix_cholesky_cache: bool = False,
        *args: Any,
        **kwargs: Any,
    ):
        super().__init__(lora_layer, *args, **kwargs)
        if mode not in ("both_ab", "factor_a"):
            raise ValueError(f"Unsupported InducingFlowLoraWrapper mode: {mode}")
        self.mode = mode

        common_kwargs = dict(
            inducing_rows=inducing_rows,
            inducing_cols=inducing_cols,
            prior_sd=prior_sd,
            init_lamda=init_lamda,
            learn_lamda=learn_lamda,
            max_lamda=max_lamda,
            whitened_u=whitened_u,
            max_sd_u=max_sd_u,
            sqrt_width_scaling=sqrt_width_scaling,
            cache_cholesky=cache_cholesky,
            flow_hidden_features=flow_hidden_features,
            flow_dropout=flow_dropout,
            fix_cholesky_cache=fix_cholesky_cache,
            blobsample=True,
        )

        for adapter_name in self.active_adapters:
            if adapter_name not in self.lora_A:
                continue
            orig_a = self.lora_A[adapter_name]
            device = orig_a.weight.device
            self.lora_A[adapter_name] = InducingFlowLinear(
                in_features=orig_a.in_features,
                out_features=orig_a.out_features,
                bias=(orig_a.bias is not None),
                device=device,
                **common_kwargs,
            )
            if self.mode == "both_ab" and adapter_name in self.lora_B:
                orig_b = self.lora_B[adapter_name]
                self.lora_B[adapter_name] = InducingFlowLinear(
                    in_features=orig_b.in_features,
                    out_features=orig_b.out_features,
                    bias=(orig_b.bias is not None),
                    device=device,
                    **common_kwargs,
                )

    def sample(self, status: bool = True):
        if self.training is True and status is False:
            raise ValueError("blobsample should be set to True only during training.")
        for active_adapter in self.active_adapters:
            if active_adapter in self.lora_A and isinstance(self.lora_A[active_adapter], InducingFlowLinear):
                self.lora_A[active_adapter].blobsample = status
            if active_adapter in self.lora_B and isinstance(self.lora_B[active_adapter], InducingFlowLinear):
                self.lora_B[active_adapter].blobsample = status

    def reset_cache(self):
        for active_adapter in self.active_adapters:
            if active_adapter in self.lora_A and isinstance(self.lora_A[active_adapter], InducingFlowLinear):
                self.lora_A[active_adapter].reset_cache()
            if active_adapter in self.lora_B and isinstance(self.lora_B[active_adapter], InducingFlowLinear):
                self.lora_B[active_adapter].reset_cache()

    def forward(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        previous_dtype = x.dtype
        result = self.base_layer(x, *args, **kwargs)
        for active_adapter in self.active_adapters:
            if active_adapter not in self.lora_A:
                continue
            dropout = self.lora_dropout[active_adapter]
            scaling = self.scaling[active_adapter]
            lora_A = self.lora_A[active_adapter]
            lora_B = self.lora_B[active_adapter]

            hidden = lora_A(dropout(x))
            if isinstance(lora_B, InducingFlowLinear):
                delta = lora_B(hidden)
            else:
                delta = lora_B(hidden.to(lora_B.weight.dtype))
            result = result + delta.to(result.dtype) * scaling
        return result.to(previous_dtype)

    @property
    def kl_div(self) -> torch.Tensor:
        kl_vals = []
        for active_adapter in self.active_adapters:
            if active_adapter in self.lora_A and isinstance(self.lora_A[active_adapter], InducingFlowLinear):
                kl_vals.append(self.lora_A[active_adapter].kl_divergence())
            if active_adapter in self.lora_B and isinstance(self.lora_B[active_adapter], InducingFlowLinear):
                kl_vals.append(self.lora_B[active_adapter].kl_divergence())
        if not kl_vals:
            ref = next(self.parameters())
            return ref.new_zeros(())
        return torch.stack(kl_vals).sum()
