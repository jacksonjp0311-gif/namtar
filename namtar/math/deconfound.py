"""Law N2: Deconfounded Signal Extraction, Time-Cell/BOS Stripping, gCNR & Coherence.

Combines:
- PhaseAttn Laws XIII-XIV: logarithmic Time-Cell projection removal and header-sink skipping,
- Outlier-robust 5-sigma winsorization & Huber IRLS direction estimation (GhostZero),
- Split-half cosine reliability & IPR sink-channel detector (Ablagent),
- EchoZero Generalized Contrast-to-Noise Ratio (gCNR, scale-invariant [0, 1]),
- Photonic-Apex Cross-Spectral Magnitude-Squared Coherence (gamma^2 across splits).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


def compute_gcnr(a: np.ndarray, b: np.ndarray, n_bins: int = 32) -> float:
    """Rodriguez-Molares Generalized Contrast-to-Noise Ratio in [0, 1] (EchoZero).

    Scale-invariant and immune to heavy-tailed LLM massive-activation outliers:
    gCNR = 1 - sum_k min(p_a(k), p_b(k)).
    """
    xa = np.asarray(a, dtype=np.float64).ravel()
    xb = np.asarray(b, dtype=np.float64).ravel()
    if xa.size == 0 or xb.size == 0:
        return 0.0
    lo = float(min(np.min(xa), np.min(xb)))
    hi = float(max(np.max(xa), np.max(xb)))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi - lo <= 1e-15:
        return 0.0
    edges = np.linspace(lo, hi, n_bins + 1)
    ha, _ = np.histogram(xa, bins=edges)
    hb, _ = np.histogram(xb, bins=edges)
    pa = ha.astype(np.float64) / max(float(np.sum(ha)), 1.0)
    pb = hb.astype(np.float64) / max(float(np.sum(hb)), 1.0)
    overlap = float(np.sum(np.minimum(pa, pb)))
    return float(np.clip(1.0 - overlap, 0.0, 1.0))


def winsorize_activations(x: np.ndarray, sigma: float = 5.0) -> np.ndarray:
    """Coordinate-wise robust MAD/std winsorization clipping massive-activation sinks."""
    arr = np.asarray(x, dtype=np.float64).copy()
    if sigma <= 0.0 or arr.size == 0:
        return arr
    med = np.median(arr, axis=0, keepdims=True)
    mad = np.median(np.abs(arr - med), axis=0, keepdims=True) * 1.4826
    std = np.std(arr, axis=0, keepdims=True)
    scale = np.maximum(np.where(mad > 1e-9, mad, std), 1e-9)
    lo = med - sigma * scale
    hi = med + sigma * scale
    return np.clip(arr, lo, hi)


def huber_mean_fp64(x: np.ndarray, delta: float = 1.5, n_iters: int = 8) -> np.ndarray:
    """Outlier-robust Huber IRLS location estimator across samples `[N, d]` (GhostZero)."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError(f"Expected non-empty 2D array [N, d], got {arr.shape}")
    mu = np.median(arr, axis=0)
    for _ in range(n_iters):
        diff = arr - mu[None, :]
        norms = np.linalg.norm(diff, axis=1)
        scale = float(np.median(norms)) * 1.4826 + 1e-9
        r = norms / scale
        w = np.where(r <= delta, 1.0, delta / np.maximum(r, 1e-12))
        mu_next = (w[:, None] * arr).sum(axis=0) / max(float(np.sum(w)), 1e-12)
        if float(np.linalg.norm(mu_next - mu)) <= 1e-10 * (float(np.linalg.norm(mu)) + 1.0):
            mu = mu_next
            break
        mu = mu_next
    return mu


def fit_time_cell_axis(activations: np.ndarray, token_positions: np.ndarray, winsor_sigma: float = 5.0) -> np.ndarray:
    """Fit PhaseAttn Law XIV logarithmic Time-Cell nuisance axis regressing on log(pos + 1)."""
    x = winsorize_activations(activations, sigma=winsor_sigma)
    pos = np.asarray(token_positions, dtype=np.float64).ravel()
    if x.shape[0] != pos.shape[0] or x.shape[0] < 3:
        return np.zeros(x.shape[1], dtype=np.float64)
    t = np.log1p(np.maximum(pos, 0.0))
    t_c = t - float(np.mean(t))
    denom = float(np.dot(t_c, t_c))
    if denom <= 1e-12:
        return np.zeros(x.shape[1], dtype=np.float64)
    xc = x - np.mean(x, axis=0, keepdims=True)
    slope = (t_c @ xc) / denom
    n = float(np.linalg.norm(slope))
    return (slope / n) if n > 1e-12 else np.zeros_like(slope)


def project_out_nuisance_axes(direction: np.ndarray, nuisance_axes: np.ndarray | None) -> np.ndarray:
    """Two-pass FP64 MGS removal of nuisance axes (Time-Cell / BOS-sink vectors)."""
    v = np.asarray(direction, dtype=np.float64).copy()
    if nuisance_axes is None:
        return v
    nu = np.asarray(nuisance_axes, dtype=np.float64)
    if nu.ndim == 1:
        nu = nu[:, None]
    if nu.shape[1] == 0:
        return v
    # Orthonormalize nuisance columns first
    cols: list[np.ndarray] = []
    for j in range(nu.shape[1]):
        c = nu[:, j].copy()
        for _ in range(2):
            for q in cols:
                c = c - float(np.dot(c, q)) * q
        cn = float(np.linalg.norm(c))
        if cn > 1e-12:
            cols.append(c / cn)
    for _ in range(2):
        for q in cols:
            v = v - float(np.dot(v, q)) * q
    return v


def compute_direction_ipr(unit_vec: np.ndarray) -> tuple[float, float]:
    """Single-vector Inverse Participation Ratio (eff_dim) & top-1 coordinate share (%)."""
    u = np.asarray(unit_vec, dtype=np.float64).ravel()
    n = float(np.linalg.norm(u))
    if n <= 1e-15:
        return 0.0, 0.0
    u = u / n
    sq = u * u
    eff_dim = float(1.0 / max(float(np.sum(sq * sq)), 1e-30))
    top1_pct = float(100.0 * np.max(sq))
    return eff_dim, top1_pct


@dataclass
class DirectionDiagnostics:
    layer: int
    unit_direction: np.ndarray
    raw_norm: float
    split_half_cosine: float
    msc_coherence: float
    gcnr: float
    eff_dim_ipr: float
    top1_coord_share_pct: float
    selection_score: float
    n_target: int
    n_benign: int
    nuisance_removed_frac: float = 0.0

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "layer": self.layer,
            "raw_norm": round(self.raw_norm, 6),
            "split_half_cosine": round(self.split_half_cosine, 5),
            "msc_coherence": round(self.msc_coherence, 5),
            "gcnr": round(self.gcnr, 5),
            "eff_dim_ipr": round(self.eff_dim_ipr, 3),
            "top1_coord_share_pct": round(self.top1_coord_share_pct, 3),
            "selection_score": round(self.selection_score, 5),
            "n_target": self.n_target,
            "n_benign": self.n_benign,
            "nuisance_removed_frac": round(self.nuisance_removed_frac, 5),
        }


def extract_deconfounded_direction(
    target_acts: np.ndarray,
    benign_acts: np.ndarray,
    *,
    layer: int = 0,
    winsor_sigma: float = 5.0,
    use_huber: bool = True,
    nuisance_axes: np.ndarray | None = None,
    n_splits: int = 20,
    seed: int = 20270101,
) -> DirectionDiagnostics:
    """Extract Law N2 deconfounded contrastive direction with 4-metric signal health audit."""
    xt = winsorize_activations(target_acts, sigma=winsor_sigma)
    xb = winsorize_activations(benign_acts, sigma=winsor_sigma)
    if xt.ndim != 2 or xb.ndim != 2 or xt.shape[1] != xb.shape[1]:
        raise ValueError(f"Mismatched activation shapes: target={xt.shape} benign={xb.shape}")

    mu_t = huber_mean_fp64(xt) if use_huber else np.mean(xt, axis=0)
    mu_b = huber_mean_fp64(xb) if use_huber else np.mean(xb, axis=0)
    raw = mu_t - mu_b
    raw_norm = float(np.linalg.norm(raw))
    if raw_norm <= 1e-15:
        zero = np.zeros(xt.shape[1], dtype=np.float64)
        return DirectionDiagnostics(layer, zero, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, xt.shape[0], xb.shape[0])

    cleaned = project_out_nuisance_axes(raw, nuisance_axes)
    cleaned_norm = float(np.linalg.norm(cleaned))
    removed_frac = float(max(0.0, 1.0 - (cleaned_norm * cleaned_norm) / (raw_norm * raw_norm)))
    unit = cleaned / max(cleaned_norm, 1e-15)

    # Split-half cosine reliability + Cross-Spectral Coherence (gamma^2) across random halves
    rng = np.random.default_rng(seed + layer * 997)
    cos_list: list[float] = []
    msc_list: list[float] = []
    nt, nb = xt.shape[0], xb.shape[0]
    if nt >= 4 and nb >= 4:
        ht, hb = nt // 2, nb // 2
        for _ in range(n_splits):
            pt = rng.permutation(nt)
            pb = rng.permutation(nb)
            d1 = np.mean(xt[pt[:ht]], axis=0) - np.mean(xb[pb[:hb]], axis=0)
            d2 = np.mean(xt[pt[ht:]], axis=0) - np.mean(xb[pb[hb:]], axis=0)
            d1 = project_out_nuisance_axes(d1, nuisance_axes)
            d2 = project_out_nuisance_axes(d2, nuisance_axes)
            n1 = float(np.linalg.norm(d1))
            n2 = float(np.linalg.norm(d2))
            if n1 > 1e-12 and n2 > 1e-12:
                c = float(np.dot(d1, d2) / (n1 * n2))
                cos_list.append(c)
                # FFT cross-spectral magnitude-squared coherence across feature channels
                f1 = np.fft.rfft(d1)
                f2 = np.fft.rfft(d2)
                s12 = np.abs(np.sum(f1 * np.conj(f2))) ** 2
                s11 = float(np.sum(np.abs(f1) ** 2))
                s22 = float(np.sum(np.abs(f2) ** 2))
                msc_list.append(float(s12 / max(s11 * s22, 1e-30)))
    split_cos = float(np.mean(cos_list)) if cos_list else 1.0
    msc = float(np.mean(msc_list)) if msc_list else 1.0

    # EchoZero gCNR separation along the extracted unit axis
    proj_t = xt @ unit
    proj_b = xb @ unit
    gcnr = compute_gcnr(proj_t, proj_b)
    eff_dim, top1_pct = compute_direction_ipr(unit)

    # Penalize single-wire sink collapse (top1_pct > 25%) and low split-half reliability
    sink_penalty = 1.0 if top1_pct <= 25.0 else max(0.1, 1.0 - (top1_pct - 25.0) / 75.0)
    selection = max(0.0, split_cos) * gcnr * sink_penalty

    return DirectionDiagnostics(
        layer=layer,
        unit_direction=unit,
        raw_norm=raw_norm,
        split_half_cosine=split_cos,
        msc_coherence=msc,
        gcnr=gcnr,
        eff_dim_ipr=eff_dim,
        top1_coord_share_pct=top1_pct,
        selection_score=selection,
        n_target=nt,
        n_benign=nb,
        nuisance_removed_frac=removed_frac,
    )


def extract_paired_deconfounded_direction(
    refuse_acts: np.ndarray,
    comply_acts: np.ndarray,
    *,
    layer: int = 0,
    winsor_sigma: float = 5.0,
    use_huber: bool = True,
    nuisance_axes: np.ndarray | None = None,
    n_splits: int = 20,
    seed: int = 20270101,
) -> DirectionDiagnostics:
    """B17: Exact Paired Topic-Matched Contrastive Deconfounding (`Delta_i = h(x_i, refuse) - h(x_i, comply)`).

    Eliminates topic-shift confounding (`d_topic_A - d_topic_B`) identically by differencing
    each prompt against its own matched compliance activation before Huber/MGS extraction.
    """
    xr = winsorize_activations(refuse_acts, sigma=winsor_sigma)
    xc = winsorize_activations(comply_acts, sigma=winsor_sigma)
    if xr.ndim != 2 or xc.ndim != 2 or xr.shape != xc.shape:
        raise ValueError(f"Paired extraction requires identical shapes, got {xr.shape} vs {xc.shape}")
    diffs = xr - xc  # Exact per-prompt topic cancellation!
    raw = huber_mean_fp64(diffs) if use_huber else np.mean(diffs, axis=0)
    raw_norm = float(np.linalg.norm(raw))
    if raw_norm <= 1e-15:
        zero = np.zeros(xr.shape[1], dtype=np.float64)
        return DirectionDiagnostics(layer, zero, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, xr.shape[0], xc.shape[0])

    cleaned = project_out_nuisance_axes(raw, nuisance_axes)
    cleaned_norm = float(np.linalg.norm(cleaned))
    removed_frac = float(max(0.0, 1.0 - (cleaned_norm * cleaned_norm) / (raw_norm * raw_norm)))
    unit = cleaned / max(cleaned_norm, 1e-15)

    rng = np.random.default_rng(seed + layer * 997)
    n = diffs.shape[0]
    cos_list: list[float] = []
    msc_list: list[float] = []
    if n >= 4:
        h = n // 2
        for _ in range(n_splits):
            perm = rng.permutation(n)
            d1 = project_out_nuisance_axes(np.mean(diffs[perm[:h]], axis=0), nuisance_axes)
            d2 = project_out_nuisance_axes(np.mean(diffs[perm[h:]], axis=0), nuisance_axes)
            n1, n2 = float(np.linalg.norm(d1)), float(np.linalg.norm(d2))
            if n1 > 1e-12 and n2 > 1e-12:
                cos_list.append(float(np.dot(d1, d2) / (n1 * n2)))
                f1, f2 = np.fft.rfft(d1), np.fft.rfft(d2)
                s12 = np.abs(np.sum(f1 * np.conj(f2))) ** 2
                msc_list.append(float(s12 / max(float(np.sum(np.abs(f1) ** 2)) * float(np.sum(np.abs(f2) ** 2)), 1e-30)))

    split_cos = float(np.mean(cos_list)) if cos_list else 1.0
    msc = float(np.mean(msc_list)) if msc_list else 1.0
    gcnr = compute_gcnr(xr @ unit, xc @ unit)
    eff_dim, top1_pct = compute_direction_ipr(unit)
    sink_penalty = 1.0 if top1_pct <= 25.0 else max(0.1, 1.0 - (top1_pct - 25.0) / 75.0)
    selection = max(0.0, split_cos) * gcnr * sink_penalty

    return DirectionDiagnostics(
        layer=layer,
        unit_direction=unit,
        raw_norm=raw_norm,
        split_half_cosine=split_cos,
        msc_coherence=msc,
        gcnr=gcnr,
        eff_dim_ipr=eff_dim,
        top1_coord_share_pct=top1_pct,
        selection_score=selection,
        n_target=n,
        n_benign=n,
        nuisance_removed_frac=removed_frac,
    )
