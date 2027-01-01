"""Law N4+/N6+: Exact Quadratic Fisher KL-Budget Solver & Optimal Curvature Layer Allocation.

Exploits the exact local quadratic expansion of benign next-token KL divergence:
    KL(P_base || P_cut(alpha)) = 0.5 * alpha^2 * E[dz^T F(p) dz] / ln(2) + O(alpha^3)
where F(p) = diag(p) - p p^T is the exact softmax Fisher Information Matrix.

Enables any agent or pipeline to:
1. Compute the exact KL-budget-respecting `alpha*` in ONE step from a single probe cut:
       alpha* = alpha_0 * sqrt(KL_target / KL(alpha_0))
2. Compute exact second-order Fisher KL approximation directly from logit perturbations.
3. Allocate per-layer surgical strengths `alpha_l*` proportional to `Signal_l / sqrt(CurvatureCost_l)`,
   concentrating intervention mass on ultra-low-damage highway layers while respecting Law N1 shields.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def compute_softmax_fisher_kl_bits(base_logits: np.ndarray, delta_logits: np.ndarray) -> float:
    """Exact second-order Fisher Information quadratic KL estimate in bits: 0.5 * dz^T F(p) dz / ln(2)."""
    z = np.asarray(base_logits, dtype=np.float64)
    dz = np.asarray(delta_logits, dtype=np.float64)
    z_shift = z - np.max(z, axis=-1, keepdims=True)
    p = np.exp(z_shift)
    p /= np.sum(p, axis=-1, keepdims=True)
    mean_dz = np.sum(p * dz, axis=-1, keepdims=True)
    centered = dz - mean_dz
    quad_nats = 0.5 * np.sum(p * (centered * centered), axis=-1)
    return float(np.mean(quad_nats) / math.log(2.0))


def predict_optimal_alpha_fisher(
    alpha_probe: float,
    kl_probe_bits: float,
    kl_target_bits: float,
    *,
    safety_factor: float = 0.90,
    min_alpha: float = 0.01,
    max_alpha: float = 2.0,
) -> dict[str, Any]:
    """Closed-form 1-step Fisher quadratic solver returning `alpha*` hitting `kl_target_bits`."""
    a0 = float(alpha_probe)
    k0 = float(kl_probe_bits)
    kt = max(float(kl_target_bits) * float(safety_factor), 1e-9)
    if a0 <= 0.0 or k0 <= 1e-12:
        return {
            "alpha_star": float(np.clip(a0, min_alpha, max_alpha)),
            "fisher_curvature_c": 0.0,
            "predicted_kl_bits": k0,
            "scaling_factor": 1.0,
        }
    # KL(alpha) ~= C * alpha^2 -> C = k0 / a0^2 -> alpha* = sqrt(kt / C) = a0 * sqrt(kt / k0)
    c_est = k0 / (a0 * a0)
    scale = math.sqrt(kt / k0)
    a_star = float(np.clip(a0 * scale, min_alpha, max_alpha))
    pred_kl = c_est * (a_star * a_star)
    return {
        "alpha_star": round(a_star, 6),
        "fisher_curvature_c": round(c_est, 6),
        "predicted_kl_bits": round(pred_kl, 6),
        "scaling_factor": round(scale, 6),
    }


def allocate_layer_alphas_optimal(
    layer_signal_scores: dict[int, float],
    layer_curvature_ratios: dict[int, float] | None = None,
    *,
    base_alpha: float = 1.0,
    exempt_layers: set[int] | None = None,
    damped_layers: dict[int, float] | None = None,
    min_mult: float = 0.25,
    max_mult: float = 2.0,
    curvature_floor: float = 0.005,
) -> dict[int, float]:
    """Optimal Signal-to-Curvature per-layer surgical allocation `alpha_l*`.

    Concentrates intervention strength on layers with strong deconfounded signal AND low
    benign highway energy ratio `E_curv / E_euc`, normalized so the mean active multiplier
    equals `base_alpha`, while strictly enforcing Law N1 exemptions and terminal damping.
    """
    exempt = set(exempt_layers or set())
    damped = dict(damped_layers or {})
    curv = dict(layer_curvature_ratios or {})

    raw_weights: dict[int, float] = {}
    for il, sig in sorted(layer_signal_scores.items()):
        if il in exempt or sig <= 0.0:
            raw_weights[il] = 0.0
            continue
        c_ratio = max(float(curv.get(il, 0.25)), curvature_floor)
        # Optimal Lagrangian weight under quadratic curvature cost: w_l ~ signal_l / sqrt(c_ratio)
        raw_weights[il] = float(sig) / math.sqrt(c_ratio)

    active = [w for w in raw_weights.values() if w > 0.0]
    if not active:
        return {il: 0.0 for il in layer_signal_scores}
    mean_w = float(np.mean(active))

    allocated: dict[int, float] = {}
    for il, w in sorted(raw_weights.items()):
        if w <= 0.0:
            allocated[il] = 0.0
            continue
        mult = float(np.clip(w / mean_w, min_mult, max_mult))
        damp = float(damped.get(il, 1.0))
        allocated[il] = round(float(base_alpha) * mult * damp, 6)
    return allocated
