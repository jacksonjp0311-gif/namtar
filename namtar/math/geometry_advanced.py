"""B04, B08, B10: Grassmannian Circuit-Band Coherence, Tropical Cascade Bounds & Bilevel Re-Injection Cancellation.

Implements:
- B04: Exact Grassmannian principal angles & geodesic distance between consecutive layers'
       surgical subspaces to isolate contiguous coherent circuit bands.
- B08: Tropical / Spectral-Gain inter-layer perturbation cascade upper bound (with exact
       4-stream Hyper-Connection & RMSNorm finite-step curvature damping).
- B10: Bilevel discrete quantization-noise re-injection cancellation computing a minimal
       compensating counter-projection on an adjacent clean writer layer.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from namtar.math.curvature_dwm import analytic_rmsnorm_damping_perp
from namtar.math.protected_basis import orth_basis_fp64


# =====================================================================
# B04: Grassmannian Principal-Angle Circuit-Band Coherence
# =====================================================================


def grassmann_principal_angles(q_a: np.ndarray, q_b: np.ndarray) -> dict[str, Any]:
    """Compute exact principal angles (radians/deg) & geodesic distance on Gr(r, d)."""
    a = np.asarray(q_a, dtype=np.float64)
    b = np.asarray(q_b, dtype=np.float64)
    if a.ndim == 1:
        a = a[:, None]
    if b.ndim == 1:
        b = b[:, None]
    qa = orth_basis_fp64([a[:, j] for j in range(a.shape[1])])
    qb = orth_basis_fp64([b[:, j] for j in range(b.shape[1])])
    svals = np.linalg.svd(qa.T @ qb, compute_uv=False)
    svals = np.clip(svals, 0.0, 1.0)
    angles_rad = np.arccos(svals)
    geodesic_rad = float(np.linalg.norm(angles_rad))
    chordal = float(np.linalg.norm(np.sin(angles_rad)))
    coherence = float(np.mean(svals))
    return {
        "principal_angles_deg": [round(float(math.degrees(x)), 3) for x in angles_rad],
        "geodesic_rad": round(geodesic_rad, 6),
        "chordal_dist": round(chordal, 6),
        "mean_subspace_coherence": round(coherence, 6),
    }


def detect_coherent_circuit_bands(
    layer_subspaces: dict[int, np.ndarray],
    *,
    min_coherence: float = 0.55,
    exempt_layers: set[int] | None = None,
) -> dict[str, Any]:
    """Find contiguous layer bands where the behavioral subspace rotates smoothly on Gr(r, d)."""
    exempt = set(exempt_layers or set())
    layers = sorted(il for il in layer_subspaces if il not in exempt)
    edges: list[dict[str, Any]] = []
    bands: list[list[int]] = []
    cur_band: list[int] = []

    for i, il in enumerate(layers):
        if not cur_band:
            cur_band = [il]
        if i + 1 < len(layers):
            nxt = layers[i + 1]
            if nxt == il + 1:
                g = grassmann_principal_angles(layer_subspaces[il], layer_subspaces[nxt])
                coh = g["mean_subspace_coherence"]
                edges.append({"from": il, "to": nxt, "coherence": coh, "geodesic_rad": g["geodesic_rad"]})
                if coh >= min_coherence:
                    cur_band.append(nxt)
                else:
                    bands.append(cur_band)
                    cur_band = []
            else:
                bands.append(cur_band)
                cur_band = []
    if cur_band:
        bands.append(cur_band)

    bands.sort(key=len, reverse=True)
    return {
        "coherent_bands": bands,
        "primary_band": bands[0] if bands else [],
        "adjacent_edges": edges,
        "mean_adjacent_coherence": round(float(np.mean([e["coherence"] for e in edges])), 5) if edges else 0.0,
    }


# =====================================================================
# B08: Tropical / Spectral-Gain Inter-Layer Cascade Bound
# =====================================================================


def compute_cascade_perturbation_bound(
    layer_delta_spectral_norms: dict[int, float],
    *,
    layer_gains: dict[int, float] | None = None,
    hc_mult: int = 4,
    rmsnorm_step_rho: float = 0.25,
) -> dict[str, Any]:
    """Zero-inference spectral-gain cascade upper bound across coupled residual layers.

    Incorporates exact spherical RMSNorm finite-step curvature damping (`analytic_rmsnorm_damping_perp`)
    and 4-stream Hyper-Connection mean gain, returning both the cumulative output drift bound
    and the tropical (worst-case multiplicative path) dominant layer contributor.
    """
    if not layer_delta_spectral_norms:
        return {"total_cascade_bound": 0.0, "dominant_layer": -1, "per_layer_contribution": {}}

    layers = sorted(layer_delta_spectral_norms.keys())
    damp = analytic_rmsnorm_damping_perp(rmsnorm_step_rho)
    gains = dict(layer_gains or {})
    hc_norm = 1.0 / math.sqrt(max(1, int(hc_mult)))

    contribs: dict[int, float] = {}
    for idx, il in enumerate(layers):
        s_l = max(0.0, float(layer_delta_spectral_norms[il]))
        # Multiplicative downstream amplification damped by RMSNorm curvature
        amp = 1.0
        for nxt in layers[idx + 1 :]:
            g_j = float(gains.get(nxt, 0.04))
            amp *= 1.0 + damp * g_j
        contribs[il] = s_l * hc_norm * amp

    total = float(sum(contribs.values()))
    dom_layer = max(contribs, key=lambda k: contribs[k])
    return {
        "total_cascade_bound": round(total, 6),
        "rmsnorm_damping_factor": round(damp, 6),
        "dominant_layer": int(dom_layer),
        "dominant_share_pct": round(100.0 * contribs[dom_layer] / max(total, 1e-15), 2),
        "per_layer_contribution": {str(k): round(v, 6) for k, v in sorted(contribs.items())},
    }


# =====================================================================
# B10: Bilevel Quantization-Noise Re-Injection Cancellation
# =====================================================================


def compute_bilevel_reinjection_cancellation(
    w_orig: np.ndarray,
    w_quant: np.ndarray,
    q_prot: np.ndarray,
    *,
    damping: float = 1.0,
) -> dict[str, Any]:
    """Compute exact minimum-Frobenius compensating delta `Delta W_comp` canceling Q_prot grid re-injection.

    Given quantized residual `E_q = W_quant - W_orig`, the discrete grid re-injected protected
    error is `R_prot = Q_prot (Q_prot^T E_q)`. Applying `Delta W_comp = -damping * R_prot`
    (via an adjacent high-precision writer or Gear 3 KV-LoRA trim) cancels cumulative protected
    leakage down to machine zero!
    """
    wo = np.asarray(w_orig, dtype=np.float64)
    wq = np.asarray(w_quant, dtype=np.float64)
    qp = np.asarray(q_prot, dtype=np.float64)
    if qp.ndim == 1:
        qp = qp[:, None]
    e_q = wq - wo
    e_frob = float(np.linalg.norm(e_q))
    if e_frob <= 1e-15:
        return {
            "delta_comp": np.zeros_like(wo),
            "before_prot_leak": 0.0,
            "after_prot_leak": 0.0,
            "comp_frob_norm": 0.0,
        }
    proj = qp.T @ e_q  # [r_prot, d_in]
    before_leak = float(np.linalg.norm(proj) / e_frob)
    delta_comp = -float(damping) * (qp @ proj)
    e_after = e_q + delta_comp
    after_leak = float(np.linalg.norm(qp.T @ e_after) / max(float(np.linalg.norm(e_after)), 1e-15))
    return {
        "delta_comp": delta_comp,
        "before_prot_leak": float(f"{before_leak:.4e}"),
        "after_prot_leak": float(f"{after_leak:.4e}"),
        "comp_frob_norm": round(float(np.linalg.norm(delta_comp)), 6),
    }
