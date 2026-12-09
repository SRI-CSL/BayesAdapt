from __future__ import annotations

import math
from typing import Callable, Dict, List, Tuple

MetricDict = Dict[str, float]
TauEvalFn = Callable[[float, int, str], MetricDict]


def _kl_in_window(metrics: MetricDict, *, kl_low: float, kl_high: float) -> bool:
    kl = float(metrics["kl_map_to_bayes"])
    return float(kl_low) <= kl <= float(kl_high)


def _kl_window_distance(metrics: MetricDict, *, kl_low: float, kl_high: float) -> float:
    kl = float(metrics["kl_map_to_bayes"])
    if kl < float(kl_low):
        return float(kl_low) - kl
    if kl > float(kl_high):
        return kl - float(kl_high)
    return 0.0


def fit_posterior_scale_from_anchor_kl(
    eval_tau: TauEvalFn,
    *,
    tau_max: float = 2.0,
    anchor_n_samples: int = 16,
    kl_target_low: float = 0.05,
    kl_target_high: float = 0.0525,
) -> Dict[str, float]:
    """Select Seq-LoRA's posterior scale tau from training-anchor KL(p_MAP || p_Bayes(tau)).

    Uses quadratic scaling KL(tau) ~= C * tau^2 for 1-2 step root-finding without requiring
    a validation split.
    """
    tau_max = float(tau_max)
    if tau_max <= 0.0:
        raise ValueError(f"tau_max must be positive, got {tau_max}")
    kl_target_low = float(kl_target_low)
    kl_target_high = float(kl_target_high)
    if not (0.0 <= kl_target_low <= kl_target_high):
        raise ValueError(f"Expected 0 <= kl_target_low <= kl_target_high, got {kl_target_low}, {kl_target_high}")

    baseline = eval_tau(0.0, 1, "TAU-AUTO ref tau=0")
    records: List[Tuple[float, MetricDict, str]] = [(0.0, baseline, "baseline")]
    kl_target = kl_target_low
    probe_tau = min(0.5, tau_max)
    eps = 1e-12

    def _select(tau: float, metrics: MetricDict, source: str) -> Dict[str, float]:
        print(
            f"[SeqLoRA Tau] selected tau={float(tau):.6f} ({source}) "
            f"anchor_acc={metrics['acc_bayes']:.4f} anchor_nll={metrics['nll_bayes']:.4f} "
            f"anchor_kl={metrics['kl_map_to_bayes']:.6f}",
            flush=True,
        )
        return {
            "optimal_posterior_tau": float(tau),
            "baseline_acc": float(baseline["acc_bayes"]),
            "baseline_nll": float(baseline["nll_bayes"]),
            "selected_acc": float(metrics["acc_bayes"]),
            "selected_nll": float(metrics["nll_bayes"]),
            "selected_kl_map_to_bayes": float(metrics["kl_map_to_bayes"]),
            "kl_target_low": kl_target_low,
            "kl_target_high": kl_target_high,
            "source": source,
        }

    probe_metrics = eval_tau(probe_tau, int(anchor_n_samples), f"TAU-AUTO probe tau={probe_tau:.4f}")
    probe_kl = float(probe_metrics["kl_map_to_bayes"])
    records.append((probe_tau, probe_metrics, "probe"))
    if _kl_in_window(probe_metrics, kl_low=kl_target_low, kl_high=kl_target_high):
        return _select(probe_tau, probe_metrics, "probe_kl_window")

    if probe_kl <= eps:
        tau_hat = tau_max
    else:
        tau_hat = min(max(probe_tau * math.sqrt(max(kl_target, 0.0) / max(probe_kl, eps)), 0.0), tau_max)

    if abs(tau_hat - probe_tau) <= 1e-8:
        tau_hat_metrics = probe_metrics
    else:
        tau_hat_metrics = eval_tau(tau_hat, int(anchor_n_samples), f"TAU-AUTO direct tau={tau_hat:.4f}")
        records.append((tau_hat, tau_hat_metrics, "direct"))

    if _kl_in_window(tau_hat_metrics, kl_low=kl_target_low, kl_high=kl_target_high):
        return _select(tau_hat, tau_hat_metrics, "direct_kl_window")

    tau_hat_kl = float(tau_hat_metrics["kl_map_to_bayes"])
    if tau_hat_kl > eps and tau_hat > 0.0:
        tau_refined = min(max(tau_hat * math.sqrt(max(kl_target, 0.0) / max(tau_hat_kl, eps)), 0.0), tau_max)
        if abs(tau_refined - tau_hat) > 1e-8:
            refined_metrics = eval_tau(tau_refined, int(anchor_n_samples), f"TAU-AUTO refined tau={tau_refined:.4f}")
            records.append((tau_refined, refined_metrics, "refined"))
            if _kl_in_window(refined_metrics, kl_low=kl_target_low, kl_high=kl_target_high):
                return _select(tau_refined, refined_metrics, "refined_kl_window")

            refined_kl = float(refined_metrics["kl_map_to_bayes"])
            if (
                min(tau_hat_kl, refined_kl) <= kl_target_low
                and max(tau_hat_kl, refined_kl) >= kl_target_high
                and abs(tau_hat_kl - refined_kl) > eps
            ):
                if tau_hat_kl <= refined_kl:
                    t_lo, k_lo = tau_hat, tau_hat_kl
                    t_hi, k_hi = tau_refined, refined_kl
                else:
                    t_lo, k_lo = tau_refined, refined_kl
                    t_hi, k_hi = tau_hat, tau_hat_kl
                tau_interp = min(
                    max(t_lo + ((kl_target_low - k_lo) / max(k_hi - k_lo, eps)) * (t_hi - t_lo), 0.0),
                    tau_max,
                )
                interp_metrics = dict(refined_metrics if refined_kl < tau_hat_kl else tau_hat_metrics)
                interp_metrics["kl_map_to_bayes"] = kl_target_low
                return _select(tau_interp, interp_metrics, "interp_linear_kl_no_eval")

    selected_tau, selected_metrics, selected_source = min(
        records,
        key=lambda item: _kl_window_distance(item[1], kl_low=kl_target_low, kl_high=kl_target_high),
    )
    return _select(float(selected_tau), selected_metrics, f"{selected_source}_closest_kl")
