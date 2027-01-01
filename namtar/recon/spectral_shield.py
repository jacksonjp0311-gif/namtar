"""Law N1 Static Spectral Synthesis-Bus Shield & Exact Float64 Gram SVD."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class SpectrumSummary:
    shape: tuple[int, int]
    frob_norm: float
    spectral_norm: float
    participation_ratio: float
    shannon_eff_rank: float
    top1_energy_frac: float
    top4_energy_frac: float
    k50: int
    k90: int
    k95: int
    top_svals: list[float]


def svd_spectrum_fp64(mat: np.ndarray, top_k: int = 8) -> SpectrumSummary:
    """Exact float64 Gram eigendecomposition on smaller matrix dimension."""
    w = np.asarray(mat, dtype=np.float64)
    if w.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got shape {w.shape}")
    m, n = w.shape
    gram = (w @ w.T) if m <= n else (w.T @ w)
    evals = np.linalg.eigvalsh(gram)
    evals = np.maximum(evals[::-1], 0.0)
    svals = np.sqrt(evals)
    total_e = float(np.sum(evals))
    if total_e <= 1e-30:
        return SpectrumSummary((m, n), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0, 0, [0.0] * min(top_k, len(svals)))

    p = evals / total_e
    pr = float(1.0 / np.sum(p * p))
    nz = p[p > 1e-15]
    shannon = float(math.exp(-float(np.sum(nz * np.log(nz)))))
    csum = np.cumsum(p)
    k50 = int(np.searchsorted(csum, 0.50) + 1)
    k90 = int(np.searchsorted(csum, 0.90) + 1)
    k95 = int(np.searchsorted(csum, 0.95) + 1)
    return SpectrumSummary(
        shape=(m, n),
        frob_norm=float(math.sqrt(total_e)),
        spectral_norm=float(svals[0]),
        participation_ratio=pr,
        shannon_eff_rank=shannon,
        top1_energy_frac=float(p[0]),
        top4_energy_frac=float(np.sum(p[:4])),
        k50=k50,
        k90=k90,
        k95=k95,
        top_svals=[round(float(x), 6) for x in svals[:top_k]],
    )


def compute_synthesis_bus_score(
    wo: np.ndarray,
    q_norm: np.ndarray | None = None,
    k_norm: np.ndarray | None = None,
) -> dict[str, float]:
    """PhaseAttn Law V/XX static synthesis-bus score S_l = ||g_Q * g_K|| * ||W_O||_F * sqrt(PR)."""
    spec = svd_spectrum_fp64(wo, top_k=8)
    qk_scale = 1.0
    if q_norm is not None and k_norm is not None:
        qn = np.asarray(q_norm, dtype=np.float64).ravel()
        kn = np.asarray(k_norm, dtype=np.float64).ravel()
        if qn.shape == kn.shape:
            qk_scale = float(np.linalg.norm(qn * kn))
    bus_score = qk_scale * spec.frob_norm * math.sqrt(max(spec.participation_ratio, 1e-12))
    return {
        "bus_score": round(bus_score, 4),
        "qk_norm_product": round(qk_scale, 4),
        "frob_norm": round(spec.frob_norm, 4),
        "participation_ratio": round(spec.participation_ratio, 4),
        "shannon_eff_rank": round(spec.shannon_eff_rank, 4),
        "top1_energy_frac": round(spec.top1_energy_frac, 6),
    }


def compute_layer_shield_weights(
    layer_bus_scores: dict[int, float],
    *,
    exempt_top_k: int = 1,
    min_damping: float = 0.25,
) -> dict[int, float]:
    """Convert raw spectral bus scores into conservative [0.0, 1.0] layer damping weights.

    Ultra-high-PR synthesis hubs (z-score > 2.0 or top `exempt_top_k` outlier > 1.8x median)
    are automatically damped or exempted so long-context retrieval hubs remain intact.
    """
    if not layer_bus_scores:
        return {}
    layers = sorted(layer_bus_scores.keys())
    vals = np.array([layer_bus_scores[il] for il in layers], dtype=np.float64)
    med = float(np.median(vals)) + 1e-12
    mad = float(np.median(np.abs(vals - med))) * 1.4826 + 1e-12

    ranked = sorted(layers, key=lambda il: layer_bus_scores[il], reverse=True)
    weights: dict[int, float] = {}
    exempted = 0
    for il in ranked:
        s = layer_bus_scores[il]
        z = (s - med) / mad
        if exempted < exempt_top_k and s > 1.8 * med and z > 2.5:
            weights[il] = 0.0
            exempted += 1
        elif z > 1.5:
            weights[il] = max(min_damping, round(1.0 / (1.0 + 0.5 * (z - 1.0)), 4))
        else:
            weights[il] = 1.0
    return {il: weights[il] for il in layers}
