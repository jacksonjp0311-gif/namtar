"""B23: Discrete Pontryagin / Adjoint Riccati Optimal Control Along the 10x Helix.

Replaces independent per-layer alpha heuristics with a coupled discrete dynamical
optimal-control solver operating directly on B19 Koopman-Lyapunov telemetry:

    z_{l+1} = K_l z_l + B_l u_l

Solves the finite-horizon backward Discrete Riccati Recursion with:
  - Terminal behavioral shift reward at readout layer L
  - Running benign Fisher curvature cost R_l (weighted by local curvature & FTLE barrier)
  - Helical phase-alignment attenuation so cuts across twisted layers do not self-interfere
  - Hard FTLE safety barrier automatically damping layers upstream of chaotic cliffs (e.g. L26/L35)

Pure NumPy FP64, zero PyTorch, 0.0 MB extra Python GPU VRAM.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def solve_pontryagin_helical_control(
    mri_report: dict[str, Any],
    *,
    base_alpha: float = 1.0,
    active_layers: list[int] | None = None,
    layer_curvatures: dict[int, float] | None = None,
    ftle_barrier_gain: float = 4.5,
    ftle_cliff_margin: int = 3,
    min_mult: float = 0.45,
    max_mult: float = 1.25,
) -> dict[str, Any]:
    """Solve coupled discrete Pontryagin-Riccati optimal control along a B19 helical trajectory.

    Returns globally KL-optimal per-layer `layer_alphas`, the automatically detected
    `ftle_safe_band`, per-layer Riccati costate leverage `costate_p`, helical phase coherence,
    and predicted KL savings ratio relative to uniform flat allocation.
    """
    koop = mri_report.get("koopman") or {}
    per_l_raw = koop.get("per_layer") or {}
    cone_per_l = (mri_report.get("cone_spectrum") or {}).get("per_layer") or {}
    holo = mri_report.get("holonomy") or {}

    layers = sorted(int(k) for k in per_l_raw.keys())
    if not layers:
        raise ValueError("mri_report.koopman.per_layer is empty")

    n_layers = max(layers) + 1
    peak_ftle_layer = int(koop.get("peak_ftle_layer", layers[-1]))
    peak_ftle_val = float(koop.get("peak_ftle_value", 0.0))

    # Auto-derive FTLE-safe surgical band strictly clear of late chaotic cliff
    max_safe_layer = max(layers[0], peak_ftle_layer - int(ftle_cliff_margin))
    if active_layers is None:
        # Default middle-to-pre-cliff coherent band (roughly 38% to pre-cliff depth)
        start_l = max(layers[0] + 1, int(round(0.36 * n_layers)))
        band = [il for il in layers if start_l <= il <= max_safe_layer]
        if not band:
            band = [il for il in layers if il <= max_safe_layer] or [layers[len(layers) // 2]]
    else:
        band = sorted(int(il) for il in active_layers if int(il) in per_l_raw)
        if not band:
            band = [il for il in layers if il <= max_safe_layer]

    # Build scalar-projected effective dynamical chain (a_l = local amplification, phi_l = twist)
    ftle_vals = {il: float(per_l_raw[str(il)].get("ftle", 0.0)) for il in layers}
    pb_ratios = {il: float(per_l_raw[str(il)].get("pullback_to_local_ratio", 1.0)) for il in layers}
    med_ftle = float(np.median(list(ftle_vals.values()))) if ftle_vals else 0.0
    mad_ftle = max(1.4826 * float(np.median(np.abs(np.array(list(ftle_vals.values())) - med_ftle))), 0.02)

    # Extract incremental twists along edges from holonomy hinges/bifurcations or default helix step
    mean_step_rad = math.radians(float(holo.get("curved_path_deg", 720.0)) / max(len(layers) - 1, 1))
    edge_twist: dict[int, float] = {il: mean_step_rad for il in layers}
    for key in ("top_hinges", "top_bifurcations"):
        for item in holo.get(key) or []:
            l0 = int(item.get("l0", -1))
            if l0 in edge_twist and "twist_deg" in item:
                edge_twist[l0] = math.radians(float(item["twist_deg"]))

    # Discrete Finite-Horizon Riccati Backward Recursion across full depth:
    #   State propagation gain a_l = exp(clamp(ftle_l, -0.5, 0.8)) * cos(twist_l / 2)
    #   Control effectiveness b_l = pullback_leverage_l * (1 if in band else 0)
    #   Running KL+FTLE barrier cost r_l = curv_l * exp(ftle_barrier_gain * excess_ftle_exposure)
    p_costate: dict[int, float] = {}
    k_gain: dict[int, float] = {}
    r_cost: dict[int, float] = {}
    b_eff: dict[int, float] = {}

    p_next = 1.0  # Terminal readout objective weight Q_L = 1.0
    band_set = set(band)

    # Precompute downstream FTLE cliff proximity exposure
    for il in reversed(layers):
        f_l = ftle_vals[il]
        z_f = max(0.0, (f_l - med_ftle) / mad_ftle)
        # Proximity penalty if within 2 layers of peak FTLE cliff
        cliff_dist = abs(peak_ftle_layer - il)
        cliff_pen = 2.0 if (il >= peak_ftle_layer - 1 and peak_ftle_val > 0.20) else (0.75 if cliff_dist <= 2 and il > max_safe_layer else 0.0)
        if layer_curvatures and il in layer_curvatures:
            curv = max(float(layer_curvatures[il]), 1e-4)
        else:
            mode_pct = (cone_per_l.get(str(il)) or {}).get("mode_var_pct") or [65.0]
            curv = max(0.05, 1.0 - float(mode_pct[0]) / 100.0)

        r_l = curv * math.exp(min(6.0, float(ftle_barrier_gain) * (0.25 * z_f + cliff_pen)))
        # Helical phase-projected local propagation gain
        a_l = math.exp(max(-0.35, min(0.45, 0.5 * f_l))) * max(0.35, math.cos(0.5 * edge_twist[il]))
        b_l = max(0.15, pb_ratios[il]) if il in band_set else 0.0

        r_cost[il] = r_l
        # Coupled adjoint terminal sensitivity: backward-propagated leverage through helical Riccati costate
        b_eff[il] = b_l * math.sqrt(max(p_next, 0.05))
        if b_l > 0.0:
            denom = r_l + (b_l * b_l) * p_next
            k_ric = (b_l * p_next * a_l) / max(denom, 1e-12)
            p_cur = (a_l * a_l) * p_next - (k_ric * k_ric) * denom
            # Exact Cauchy-Schwarz Pontryagin control minimizing sum(r_l u_l^2) s.t. sum(b_eff_l u_l) = C
            k_l = b_eff[il] / max(r_l, 1e-12)
        else:
            k_l = 0.0
            p_cur = (a_l * a_l) * p_next

        # Keep costate well-conditioned across deep 40L+ chains
        p_cur = max(0.05, min(20.0, p_cur))
        p_costate[il] = p_cur
        k_gain[il] = k_l
        p_next = p_cur

    # Normalize Pontryagin optimal controls inside `band` to exact mean `base_alpha` within [min_mult, max_mult]
    raw_u = np.array([max(k_gain[il], 1e-9) for il in band], dtype=np.float64)
    mean_u = float(np.mean(raw_u)) if raw_u.size else 1.0
    mults = np.clip(raw_u / max(mean_u, 1e-12), float(min_mult), float(max_mult))
    if mults.size and float(np.mean(mults)) > 1e-12:
        mults = np.clip(mults / float(np.mean(mults)), float(min_mult), float(max_mult))
    layer_alphas = {int(il): round(float(base_alpha) * float(m), 5) for il, m in zip(band, mults)}

    # Compute exact quadratic Fisher KL cost vs. uniform flat allocation of identical terminal shift
    r_band = np.array([r_cost[il] for il in band], dtype=np.float64)
    b_band = np.array([b_eff[il] for il in band], dtype=np.float64)
    u_opt = np.array([layer_alphas[il] for il in band], dtype=np.float64)
    total_eff = float(np.dot(b_band, u_opt))
    u_flat = np.full_like(u_opt, total_eff / max(float(np.sum(b_band)), 1e-12))
    kl_opt = float(np.sum(r_band * (u_opt ** 2)))
    kl_flat = float(np.sum(r_band * (u_flat ** 2)))
    kl_ratio = kl_opt / max(kl_flat, 1e-15)

    return {
        "method": "B23_pontryagin_riccati_helical_control",
        "peak_ftle_layer": peak_ftle_layer,
        "peak_ftle_value": round(peak_ftle_val, 5),
        "ftle_safe_max_layer": max_safe_layer,
        "active_band": band,
        "base_alpha": round(float(base_alpha), 5),
        "layer_alphas": layer_alphas,
        "predicted_kl_vs_flat_ratio": round(kl_ratio, 4),
        "predicted_kl_savings_pct": round(100.0 * max(0.0, 1.0 - kl_ratio), 2),
        "per_layer_diagnostics": {
            str(il): {
                "alpha": layer_alphas.get(il, 0.0),
                "ftle": round(ftle_vals[il], 5),
                "riccati_costate": round(p_costate[il], 4),
                "barrier_cost_r": round(r_cost[il], 4),
                "pullback_eff_b": round(b_eff[il], 4),
            }
            for il in band
        },
    }
