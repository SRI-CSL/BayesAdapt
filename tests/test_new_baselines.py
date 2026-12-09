import importlib.util
import json
import math
import os
import sys
import types
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import OmegaConf
from peft import LoraConfig, get_peft_model
from peft.tuners.lora import Linear as PeftLoraLinear
from torch.utils.data import DataLoader, TensorDataset

from bayesadapt.calibration import (
    ValCalibrationMixin,
    compute_classification_metrics,
    fit_temperature_bma,
)
from bayesadapt.lorawrappers import (
    CLoraWrapper,
    ContextualVILoraWrapper,
    GPanLoraWrapper,
    InducingFlowLinear,
    InducingFlowLoraWrapper,
    LoRAXSWrapper,
)
from bayesadapt.lorawrappers.gpinfuser import KIU
from bayesadapt.seq_lora import (
    build_global_kronecker_eigenspace,
    build_module_constant_q_scales,
    calculate_kronecker_factors,
    estimate_mu_global_list_from_slice_grads,
    fit_posterior_scale_from_anchor_kl,
    kalman_filter,
    materialize_mean_psd_from_factors,
    materialize_scalar_Q_list,
    prepare_lgssm_observations,
    project_curvature_factors_to_subspace,
    solve_xhat_from_grad,
)
from bayesadapt.trainers import (
    ContextualVITrainer,
    InducingFlowTrainer,
    SWAGTrainer,
    SeqLoraTrainer,
)


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PRIOR_WORK = os.path.join(REPO_ROOT, "prior_work")


def _load_module_from_path(mod_name: str, file_path: str):
    spec = importlib.util.spec_from_file_location(mod_name, file_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


class TinyCausalLM(nn.Module):
    """Minimal causal LM with q_proj, v_proj (3D) and sliced 2-class lm_head (2D or 3D)."""

    def __init__(self, vocab_size: int = 32, hidden_size: int = 24, num_classes: int = 2):
        super().__init__()
        self.config = SimpleNamespace(use_cache=False, vocab_size=num_classes)
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.norm = nn.LayerNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, num_classes, bias=False)

    def forward_features(self, input_ids: torch.Tensor, attention_mask=None, **kwargs):
        h = self.embed(input_ids)
        h = h + F.silu(self.q_proj(h)) + self.v_proj(h)
        return self.norm(h)

    def forward(self, input_ids: torch.Tensor, attention_mask=None, use_cache=False, **kwargs):
        feats = self.forward_features(input_ids, attention_mask=attention_mask)
        logits = self.lm_head(feats)
        return SimpleNamespace(logits=logits, last_hidden_state=feats)


def _make_peft_tiny_model(r: int = 8, num_classes: int = 2, dtype=torch.float32):
    base = TinyCausalLM(vocab_size=32, hidden_size=24, num_classes=num_classes).to(dtype=dtype)
    cfg = LoraConfig(
        r=r,
        lora_alpha=2 * r,
        lora_dropout=0.0,
        target_modules=["q_proj", "v_proj", "lm_head"],
        bias="none",
    )
    peft_model = get_peft_model(base, cfg)
    return peft_model


def _wrap_all_lora(peft_model: nn.Module, wrapper_cls, **kwargs):
    def _rec(mod):
        for name, child in list(mod.named_children()):
            if isinstance(child, PeftLoraLinear):
                mod._modules[name] = wrapper_cls(child, **kwargs)
            else:
                _rec(child)

    _rec(peft_model)
    return peft_model


# =============================================================================
# 1. Upstream Numerical Parity Tests
# =============================================================================


def test_gpan_kiu_upstream_parity():
    """Verify our KIU matches upstream prior_work/gpan_lora KIU to atol=1e-5."""
    gpan_root = os.path.join(PRIOR_WORK, "gpan_lora", "code")
    kernels_mod = _load_module_from_path(
        "upstream_gpan_kernels", os.path.join(gpan_root, "gpinfuser", "kernels.py")
    )
    grid_mod = _load_module_from_path(
        "upstream_gpan_grid", os.path.join(gpan_root, "gpinfuser", "induce_grid.py")
    )
    # Build upstream KIU math directly (bypassing dead `from torch.xpu import device` import)
    from linear_operator.utils.cholesky import psd_safe_cholesky

    deg = 3
    bounds = (-1.0, 1.0)
    kernel_up = kernels_mod.SEKernel(lengthscale=1.0)
    pts_up = grid_mod.HyperbolicCrossDesign(dyadic_sort=True, return_neighbors=True)(
        deg=deg, input_lb=bounds[0], input_ub=bounds[1]
    ).points.reshape(-1, 1)
    K_up = kernel_up(pts_up)
    L_up = psd_safe_cholesky(K_up, jitter=1e-6)
    U_up = torch.linalg.solve_triangular(L_up.transpose(-1, -2), torch.eye(K_up.size(-1)), upper=True)

    ours = KIU(deg=deg, lengthscale=1.0, grid_bounds=bounds, dtype=torch.float32)
    assert torch.allclose(ours.design_points, pts_up, atol=1e-6)
    assert torch.allclose(ours.L_inv_T, U_up, atol=1e-5)

    torch.manual_seed(0)
    x = torch.randn(4, 12, 8) * 0.5
    out_up = kernel_up(x.unsqueeze(-1), pts_up) @ U_up
    out_ours = ours(x, flat_last_dim=False)
    assert torch.allclose(out_ours, out_up, atol=1e-5)


def test_clora_upstream_deterministic_and_kl_parity():
    """Verify CLoraWrapper deterministic forward & KL match upstream c_lora.py math."""
    torch.manual_seed(123)
    peft_model = _make_peft_tiny_model(r=4, num_classes=2)
    lora_layer = peft_model.base_model.model.q_proj
    nn.init.normal_(lora_layer.lora_B["default"].weight, std=0.1)
    wrapper = CLoraWrapper(lora_layer, eps=0.05, beta=0.2, blobsample=False)

    x = torch.randn(3, 5, 24)
    out_ours = wrapper(x)
    kl_ours = wrapper.kl_div

    # Upstream exact reference calculation from prior_work/c_lora/code/modelwrappers/c_lora.py
    lora_A = wrapper.lora_A["default"]
    lora_B = wrapper.lora_B["default"]
    lora_E = wrapper.lora_E["default"]
    r = 4
    oA = lora_A(x)
    E = lora_E(oA)
    Em, Eg = E[:, :, : r * r], torch.sigmoid(E[:, :, r * r :])
    Emm = Em.reshape(3, 5, r, r)
    my_out = torch.matmul(Emm, oA.unsqueeze(-1)).squeeze(-1)
    out_ref = wrapper.base_layer(x) + lora_B(my_out) * wrapper.scaling["default"]

    sigma_q = (Eg ** 2).to(torch.float64)
    mu_q = Em.to(torch.float64)
    beta, eps = 0.2, 1e-6
    kl_ref = (
        math.log(beta + eps)
        - torch.log(sigma_q + eps)
        + (sigma_q ** 2 + mu_q ** 2) / (2 * beta ** 2 + eps)
        - 0.5
    ).sum()

    assert torch.allclose(out_ours, out_ref, atol=1e-6)
    assert torch.allclose(kl_ours, kl_ref, atol=1e-6)


def test_seq_lora_subspace_lgssm_tau_upstream_parity():
    """Verify our seq_lora/{subspace,lgssm,tau} match upstream prior_work/seq_lora to atol=1e-6."""
    seq_root = os.path.join(PRIOR_WORK, "seq_lora", "code", "seq_lora", "algorithm")
    up_sub = _load_module_from_path("up_seq_subspace", os.path.join(seq_root, "subspace.py"))
    up_lg = _load_module_from_path("up_seq_lgssm", os.path.join(seq_root, "lgssm.py"))
    up_pn = _load_module_from_path("up_seq_pnoise", os.path.join(seq_root, "process_noise.py"))
    up_tau = _load_module_from_path("up_seq_tau", os.path.join(seq_root, "tau.py"))

    torch.manual_seed(7)
    T, k, r, L = 5, 16, 4, 12
    H_list = []
    G_list = []
    for _ in range(T):
        A = torch.randn(k, 6, dtype=torch.float64)
        B = torch.randn(r, r, dtype=torch.float64)
        H_list.append(A @ A.T + 0.05 * torch.eye(k, dtype=torch.float64))
        G_list.append(B @ B.T + 0.05 * torch.eye(r, dtype=torch.float64))

    sub_up = up_sub.build_global_kronecker_eigenspace(H_list, G_list, subspace_dim=L)
    sub_ours = build_global_kronecker_eigenspace(H_list, G_list, subspace_dim=L)
    assert torch.allclose(sub_ours["U_lora"], sub_up["U_lora"], atol=1e-6)

    Hx_up, R_up = up_sub.project_curvature_factors_to_subspace(H_list, G_list, sub_up, lambda_damp=1e-4)
    Hx_ours, R_ours = project_curvature_factors_to_subspace(H_list, G_list, sub_ours, lambda_damp=1e-4)
    for t in range(T):
        assert torch.allclose(Hx_ours[t], Hx_up[t], atol=1e-6)
        assert torch.allclose(R_ours[t], R_up[t], atol=1e-6)

    grads = [torch.randn(L, dtype=torch.float64) for _ in range(T)]
    mu_up = [up_sub.solve_xhat_from_grad(R_up[t], grads[t]) for t in range(T)]
    mu_ours = [solve_xhat_from_grad(R_ours[t], grads[t]) for t in range(T)]
    for t in range(T):
        assert torch.allclose(mu_ours[t], mu_up[t], atol=1e-6)

    H_obs_up, y_up = up_sub.prepare_lgssm_observations(R_up, mu_list=mu_up)
    H_obs_ours, y_ours = prepare_lgssm_observations(R_ours, mu_list=mu_ours)

    m1 = torch.zeros(L, dtype=torch.float64)
    P1 = torch.eye(L, dtype=torch.float64)
    Q_up = up_pn.materialize_scalar_Q_list([1.0] * T, L, torch.device("cpu"), torch.float64)
    Q_ours = materialize_scalar_Q_list([1.0] * T, L, torch.device("cpu"), torch.float64)

    xf_up, Pf_up, _, _ = up_lg.kalman_filter(H_obs_up, y_up, Q_up, m1, P1)
    xf_ours, Pf_ours, _, _ = kalman_filter(H_obs_ours, y_ours, Q_ours, m1, P1)
    assert torch.allclose(xf_ours[-1], xf_up[-1], atol=1e-6)
    assert torch.allclose(Pf_ours[-1], Pf_up[-1], atol=1e-6)

    # Tau anchor-KL parity
    def fake_eval(tau, n_samples, desc):
        return {"acc_bayes": 0.8, "nll_bayes": 0.4, "kl_map_to_bayes": 0.12 * (tau ** 2)}

    res_up = up_tau.fit_posterior_scale_from_anchor_kl(
        fake_eval, tau_max=2.0, anchor_n_samples=8, kl_target_low=0.05, kl_target_high=0.0525
    )
    res_ours = fit_posterior_scale_from_anchor_kl(
        fake_eval, tau_max=2.0, anchor_n_samples=8, kl_target_low=0.05, kl_target_high=0.0525
    )
    assert abs(res_ours["optimal_posterior_tau"] - res_up["optimal_posterior_tau"]) < 1e-6


def test_inducing_flow_upstream_parity():
    """Verify InducingFlowLinear matches upstream sgp InducingLinear forward & KL."""
    sgp_root = os.path.join(PRIOR_WORK, "sgp", "code")
    sys.path.insert(0, sgp_root)
    added_timm_stub = "timm" not in sys.modules
    if added_timm_stub:
        sys.modules["timm"] = types.ModuleType("timm")
    try:
        from bnn.nn.modules import InducingLinear as UpstreamInducingLinear
    finally:
        sys.path.remove(sgp_root)
        if added_timm_stub:
            sys.modules.pop("timm", None)

    up = UpstreamInducingLinear(
        16, 8, bias=False,
        inducing_rows=5, inducing_cols=5,
        prior_sd=0.1, init_lamda=1e-3, max_lamda=0.03,
        whitened_u=True, max_sd_u=0.1, sqrt_width_scaling=True,
        cache_cholesky=True,
    )
    ours = InducingFlowLinear(
        16, 8, bias=False,
        inducing_rows=5, inducing_cols=5,
        prior_sd=0.1, init_lamda=1e-3, max_lamda=0.03,
        whitened_u=True, max_sd_u=0.1, sqrt_width_scaling=True,
        cache_cholesky=True, fix_cholesky_cache=False,
    )
    # Copy exact parameters & spectral norm buffers from upstream into ours
    ours.load_state_dict(up.state_dict(), strict=True)
    up.eval()
    ours.eval()

    x = torch.randn(2, 4, 16)
    # Match random streams for exact sample parity
    torch.manual_seed(999)
    up.reset_cache()
    y_up = up(x)
    kl_up = up.kl_divergence()

    torch.manual_seed(999)
    ours.reset_cache()
    y_ours = ours(x)
    kl_ours = ours.kl_divergence()

    assert torch.allclose(y_ours, y_up, atol=1e-5)
    assert torch.allclose(kl_ours, kl_up, atol=1e-5)

    # Also verify fix_cholesky_cache=True and inference_mode() work cleanly
    ours_fixed = InducingFlowLinear(
        16, 2, bias=False, inducing_rows=9, inducing_cols=9, fix_cholesky_cache=True
    )
    ours_fixed.eval()
    with torch.inference_mode():
        ours_fixed.reset_cache()
        y_inf1 = ours_fixed(x)
        ours_fixed.reset_cache()
        y_inf2 = ours_fixed(x)
    assert torch.isfinite(y_inf1).all() and not torch.allclose(y_inf1, y_inf2)


def test_loraxs_svd_parity_and_rank_clamping():
    """Verify LoRAXSWrapper SVD matches upstream get_linear_rec_svd and clamps r_eff for sliced lm_head."""
    loraxs_mod = _load_module_from_path(
        "up_loraxs", os.path.join(PRIOR_WORK, "b_lora_xs", "code", "loraxs.py")
    )
    torch.manual_seed(0)
    peft_model = _make_peft_tiny_model(r=8, num_classes=2)
    # q_proj is (24, 24) >= r=8
    q_lora = peft_model.base_model.model.q_proj
    W_q = q_lora.base_layer.weight.detach().clone()
    q_wrap = LoRAXSWrapper(q_lora, core_init_std=1e-5, exact_svd_threshold=64)

    rec_ours = q_wrap.lora_B["default"].weight @ q_wrap.lora_A["default"].weight
    rec_up, _, _ = loraxs_mod.get_linear_rec_svd(W_q.numpy().T, rank=8, n_iter=10, random_state=0)
    assert torch.allclose(rec_ours, torch.tensor(rec_up.T, dtype=rec_ours.dtype), atol=1e-4)
    assert not q_wrap.lora_A["default"].weight.requires_grad
    assert not q_wrap.lora_B["default"].weight.requires_grad
    assert q_wrap.lora_core["default"].weight.requires_grad

    # lm_head is (2, 24) < r=8 -> must clamp r_eff=2 cleanly
    head_lora = peft_model.base_model.model.lm_head
    head_wrap = LoRAXSWrapper(head_lora, core_init_std=1e-5)
    assert head_wrap.adapter_ranks["default"] == 2
    assert head_wrap.lora_core["default"].weight.shape == (2, 2)
    out2d = head_wrap(torch.randn(5, 24))
    assert out2d.shape == (5, 2) and torch.isfinite(out2d).all()


# =============================================================================
# 2. BAG Interface, 2D+3D, bf16, Autograd, Stochasticity & Checkpoint Round-Trip
# =============================================================================


@pytest.mark.parametrize("wrapper_name", ["clora", "gpan", "loraxs", "inducing_flow"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_wrappers_2d_3d_bf16_grads_and_checkpoint_roundtrip(wrapper_name, dtype):
    torch.manual_seed(42)
    peft_model = _make_peft_tiny_model(r=4, num_classes=2, dtype=dtype)
    cls_map = {
        "clora": (CLoraWrapper, {"eps": 0.05, "beta": 0.2}),
        "gpan": (GPanLoraWrapper, {"eps": 0.05, "beta": 0.2, "deg": 3}),
        "loraxs": (LoRAXSWrapper, {"core_init_std": 1e-4}),
        "inducing_flow": (
            InducingFlowLoraWrapper,
            {"inducing_rows": 4, "inducing_cols": 4, "init_lamda": 0.03, "prior_sd": 0.5},
        ),
    }
    wcls, wkwargs = cls_map[wrapper_name]
    _wrap_all_lora(peft_model, wcls, **wkwargs)

    # Check 100% of trainable params contain 'lora_' so Trainer.save_model() preserves them all
    trainable_names = [n for n, p in peft_model.named_parameters() if p.requires_grad]
    assert len(trainable_names) > 0
    for n in trainable_names:
        assert "lora_" in n, f"Trainable param {n} missing 'lora_' substring!"

    input_ids = torch.randint(0, 32, (3, 6))
    labels = torch.tensor([0, 1, 0])

    # Run 2 training steps so zero-init lora_B becomes non-zero and every trainable param gets grad
    opt = torch.optim.AdamW([p for p in peft_model.parameters() if p.requires_grad], lr=1e-2)
    for step in range(2):
        opt.zero_grad()
        for m in peft_model.modules():
            if isinstance(m, ContextualVILoraWrapper):
                m.clear_kl_cache()
            if isinstance(m, InducingFlowLoraWrapper):
                m.reset_cache()
        feats = peft_model.base_model.model.forward_features(input_ids)[:, -1]  # 2D (B, d)
        logits = peft_model.base_model.model.lm_head(feats)
        loss = F.cross_entropy(logits.float(), labels)
        if wrapper_name in ("clora", "gpan"):
            kl = sum(m.kl_div for m in peft_model.modules() if isinstance(m, ContextualVILoraWrapper))
            loss = loss + 1e-4 * kl.float()
        elif wrapper_name == "inducing_flow":
            kl = sum(m.kl_div for m in peft_model.modules() if isinstance(m, InducingFlowLoraWrapper))
            loss = loss + 1e-3 * kl.float()
        assert torch.isfinite(loss)
        loss.backward()
        if step == 1:
            for n, p in peft_model.named_parameters():
                if p.requires_grad:
                    assert p.grad is not None, f"Missing grad for {n} ({wrapper_name})"
                    assert torch.isfinite(p.grad).all(), f"Non-finite grad for {n} ({wrapper_name})"
                else:
                    assert p.grad is None, f"Unexpected grad on frozen param {n} ({wrapper_name})"
        opt.step()

    # Clear KL caches & verify empty
    for m in peft_model.modules():
        if isinstance(m, ContextualVILoraWrapper):
            m.clear_kl_cache()
            assert len(m._cached_kls) == 0

    # Stochasticity check at eval (for VI wrappers; LoRAXS stochasticity comes from SWAG below)
    peft_model.eval()
    if wrapper_name in ("clora", "gpan", "inducing_flow"):
        with torch.inference_mode():
            for m in peft_model.modules():
                if isinstance(m, InducingFlowLoraWrapper):
                    m.reset_cache()
            torch.manual_seed(1)
            l1 = peft_model.base_model.model.lm_head(
                peft_model.base_model.model.forward_features(input_ids)[:, -1]
            )
            for m in peft_model.modules():
                if isinstance(m, InducingFlowLoraWrapper):
                    m.reset_cache()
            torch.manual_seed(2)
            l2 = peft_model.base_model.model.lm_head(
                peft_model.base_model.model.forward_features(input_ids)[:, -1]
            )
        assert not torch.allclose(l1, l2), f"{wrapper_name} eval samples were identical!"

        # Deterministic mode check
        for m in peft_model.modules():
            if hasattr(m, "sample"):
                m.sample(False)
        with torch.inference_mode():
            for m in peft_model.modules():
                if isinstance(m, InducingFlowLoraWrapper):
                    m.reset_cache()
            d1 = peft_model.base_model.model.lm_head(
                peft_model.base_model.model.forward_features(input_ids)[:, -1]
            )
            for m in peft_model.modules():
                if isinstance(m, InducingFlowLoraWrapper):
                    m.reset_cache()
            d2 = peft_model.base_model.model.lm_head(
                peft_model.base_model.model.forward_features(input_ids)[:, -1]
            )
        assert torch.allclose(d1, d2)

    # Checkpoint save/load round-trip using Trainer.save_model() filter ('lora_' in k)
    saved_sd = {k: v.detach().cpu().clone() for k, v in peft_model.state_dict().items() if "lora_" in k}
    fresh = _make_peft_tiny_model(r=4, num_classes=2, dtype=dtype)
    # Copy base weights so base matches
    fresh.load_state_dict(
        {k: v for k, v in peft_model.state_dict().items() if "lora_" not in k}, strict=False
    )
    _wrap_all_lora(fresh, wcls, **wkwargs)
    fresh.load_state_dict(saved_sd, strict=False)
    fresh.eval()
    for m in fresh.modules():
        if hasattr(m, "sample"):
            m.sample(False)
    with torch.inference_mode():
        for m in fresh.modules():
            if isinstance(m, InducingFlowLoraWrapper):
                m.reset_cache()
        out_fresh = fresh.base_model.model.lm_head(
            fresh.base_model.model.forward_features(input_ids)[:, -1]
        )
        for m in peft_model.modules():
            if isinstance(m, InducingFlowLoraWrapper):
                m.reset_cache()
        out_orig = peft_model.base_model.model.lm_head(
            peft_model.base_model.model.forward_features(input_ids)[:, -1]
        )
    assert torch.allclose(out_fresh, out_orig, atol=1e-4)


def test_swag_moments_and_sampling(tmp_path):
    """Verify SWAGTrainer collects exact running moments, saves/reloads, and draws stochastic samples."""
    torch.manual_seed(0)
    peft_model = _make_peft_tiny_model(r=4, num_classes=2)
    _wrap_all_lora(peft_model, LoRAXSWrapper, core_init_std=0.1)

    trainer = object.__new__(SWAGTrainer)
    trainer.cfg = OmegaConf.create(
        {
            "optim": {
                "swag_max_rank": 5,
                "swag_cov_mat": True,
                "swag_scale": 1.0,
                "swag_half_cov": True,
                "swag_eval_mean_only": False,
            },
            "samples": {"test": {"backbone": 4, "last_layer": 1}},
        }
    )
    trainer._model = peft_model
    trainer._swag_state = None
    trainer._swag_param_names = []
    trainer._expdir_override = str(tmp_path)
    trainer.device = torch.device("cpu")
    type(trainer).expdir = property(lambda self: self._expdir_override)

    trainer._init_swag_buffers()
    # Collect 5 synthetic snapshots and check running mean & variance against exact math
    recorded = {n: [] for n in trainer._swag_param_names}
    for _ in range(5):
        with torch.no_grad():
            for n, p in trainer._get_swag_params():
                p.add_(torch.randn_like(p) * 0.2)
                recorded[n].append(p.detach().clone())
        trainer.collect_swag_snapshot()

    assert trainer._swag_state["n_models"] == 5
    for n in trainer._swag_param_names:
        stacked = torch.stack(recorded[n], dim=0)
        assert torch.allclose(trainer._swag_state["mean"][n], stacked.mean(dim=0), atol=1e-5)
        assert torch.allclose(trainer._swag_state["sq_mean"][n], (stacked ** 2).mean(dim=0), atol=1e-5)

    # Save & reload
    trainer.save_model(str(tmp_path))
    assert os.path.exists(os.path.join(tmp_path, "swag_state.pt"))
    assert os.path.exists(os.path.join(tmp_path, "state_dict.pt"))

    trainer._swag_state = None
    trainer._swag_param_names = []
    trainer._ensure_swag_loaded()
    assert trainer._swag_state["n_models"] == 5

    # Two samples must differ and set_mean_weights must restore exact mean
    trainer.sample_swag_weights()
    s1 = [p.detach().clone() for _, p in trainer._get_swag_params()]
    trainer.sample_swag_weights()
    s2 = [p.detach().clone() for _, p in trainer._get_swag_params()]
    assert any(not torch.allclose(a, b) for a, b in zip(s1, s2))

    trainer.set_mean_weights()
    for n, p in trainer._get_swag_params():
        assert torch.allclose(p.detach(), trainer._swag_state["mean"][n], atol=1e-5)


def test_seq_lora_end_to_end_tiny_peft():
    """Run full Seq-LoRA K-FAC -> subspace -> pseudo-obs -> Kalman -> MC perturbation on TinyCausalLM."""
    torch.manual_seed(0)
    peft_model = _make_peft_tiny_model(r=4, num_classes=2)
    # Give lora_B non-zero weights so gradients flow through lora_A
    for n, p in peft_model.named_parameters():
        if "lora_B" in n:
            nn.init.normal_(p, std=0.1)

    def _collate(batch):
        ids = torch.stack([b[0] for b in batch])
        lbls = torch.stack([b[1] for b in batch])
        qids = [int(b[2]) for b in batch]
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}, lbls, qids

    ds = TensorDataset(torch.randint(0, 32, (12, 5)), torch.randint(0, 2, (12,)), torch.arange(12))
    slice_loaders = [
        DataLoader(torch.utils.data.Subset(ds, list(range(i * 4, (i + 1) * 4))), batch_size=2, collate_fn=_collate)
        for i in range(3)
    ]

    per_H, per_G = {}, {}
    module_names = []
    for t, loader in enumerate(slice_loaders):
        f_t = calculate_kronecker_factors(peft_model, loader, torch.device("cpu"), n_kfac=4, lr_threshold=64)
        if t == 0:
            module_names = list(f_t.keys())
            for name in module_names:
                per_H[name], per_G[name] = [], []
        for name in module_names:
            per_H[name].append(f_t[name][0])
            per_G[name].append(f_t[name][1])

    assert len(module_names) == 3  # q_proj, v_proj, lm_head lora_A

    sub_info, R_lists, specs = {}, {}, []
    offset = 0
    for name in module_names:
        H_bar = materialize_mean_psd_from_factors(per_H[name], dtype=torch.float32)
        G_bar = materialize_mean_psd_from_factors(per_G[name], dtype=torch.float32)
        si = build_global_kronecker_eigenspace([H_bar], [G_bar], subspace_dim=8)
        _, Rs = project_curvature_factors_to_subspace(
            per_H[name], per_G[name], si, lambda_damp=1e-4, dtype=torch.float64, return_h_x=False
        )
        Lm = int(si["U_lora"].shape[1])
        sub_info[name] = si
        R_lists[name] = Rs
        specs.append({"name": name, "offset": offset, "L": Lm})
        offset += Lm

    mu_list = estimate_mu_global_list_from_slice_grads(
        peft_model, slice_loaders, module_names, sub_info, R_lists, torch.device("cpu"), n_batches_per_slice=2
    )
    assert len(mu_list) == 3 and all(torch.isfinite(m).all() for m in mu_list)

    q_scales = build_module_constant_q_scales(specs, R_lists, mu_list)
    assert len(q_scales) == len(module_names)

    # Check Kalman filter produces positive-definite covariance & finite samples
    for spec in specs:
        name, off, Lm = spec["name"], spec["offset"], spec["L"]
        H_obs, y_obs = prepare_lgssm_observations(
            R_lists[name], mu_list=[m[off : off + Lm] for m in mu_list]
        )
        Q_list = materialize_scalar_Q_list([q_scales[name]] * 3, Lm, torch.device("cpu"), torch.float64)
        xf, Pf, _, _ = kalman_filter(
            H_obs, y_obs, Q_list, torch.zeros(Lm, dtype=torch.float64), torch.eye(Lm, dtype=torch.float64)
        )
        L_cov = torch.linalg.cholesky(0.5 * (Pf[-1] + Pf[-1].T) + 1e-6 * torch.eye(Lm, dtype=torch.float64))
        assert torch.isfinite(xf[-1]).all() and torch.isfinite(L_cov).all()


def test_val_calibration_temperature_scaling():
    """Verify fit_temperature_bma finds T > 1 on overconfident logits and strictly lowers NLL."""
    torch.manual_seed(0)
    N, S, C = 200, 5, 4
    labels = torch.randint(0, C, (N,))
    # Construct severely overconfident logits (80% accurate, magnitude ~10)
    logits = torch.randn(N, S, C) * 0.5
    correct_mask = torch.rand(N) < 0.8
    for i in range(N):
        target = labels[i].item() if correct_mask[i] else (labels[i].item() + 1) % C
        logits[i, :, target] += 8.0

    m_before = compute_classification_metrics(logits, labels, num_classes=C)
    T, nll_before, nll_after = fit_temperature_bma(logits, labels)
    m_after = compute_classification_metrics(logits / T, labels, num_classes=C)

    assert T > 1.5
    assert nll_after < nll_before
    assert m_after["NLL"] < m_before["NLL"]
    assert m_after["ECE"] < m_before["ECE"]
    assert abs(m_after["ACC"] - m_before["ACC"]) < 1e-6
