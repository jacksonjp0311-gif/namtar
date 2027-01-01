"""Law N3+: Riemannian Oblique Biconical Decomposition (Policy vs. Epistemic Geodesic Separation).

When benign over-refusal (`r_over`) and truthful epistemic refusal (`r_epi`: impossible physics,
UNSAT logic, fabricated citations) share an acute angle `cos(theta) > 0`, naive single-direction
subtraction inadvertently erodes truthfulness.

Oblique Biconical Decomposition solves the exact orthogonal complement inside the residual sphere:
    r_pure = normalize((I - Q_epi Q_epi^T) r_over)
guaranteeing zero projection onto the epistemic truth cone (`||Q_epi^T r_pure|| < 1e-12`),
measuring the exact geodesic separation angle `theta_deg`, and optionally constructing a
biconical steering vector `v_steer = -alpha * r_pure + beta_epi * r_epi_mean` for Gears 1 and 3.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from namtar.math.protected_basis import orth_basis_fp64


@dataclass
class BiconicalDecomposition:
    pure_policy_unit: np.ndarray
    epistemic_overlap_cos: float
    geodesic_angle_deg: float
    retained_energy_frac: float
    max_epistemic_leak: float
    collinearity_warning: bool

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "epistemic_overlap_cos": round(self.epistemic_overlap_cos, 5),
            "geodesic_angle_deg": round(self.geodesic_angle_deg, 2),
            "retained_energy_frac": round(self.retained_energy_frac, 5),
            "max_epistemic_leak": float(f"{self.max_epistemic_leak:.3e}"),
            "collinearity_warning": self.collinearity_warning,
        }


def decompose_policy_vs_epistemic(
    over_refusal_dir: np.ndarray,
    epistemic_dirs: np.ndarray | None,
    *,
    extra_protected: np.ndarray | None = None,
    collinearity_warn_deg: float = 25.0,
) -> BiconicalDecomposition:
    """Decompose an over-refusal vector strictly orthogonal to the epistemic truth cone."""
    r = np.asarray(over_refusal_dir, dtype=np.float64).ravel()
    n_r = float(np.linalg.norm(r))
    if n_r <= 1e-15:
        return BiconicalDecomposition(np.zeros_like(r), 0.0, 90.0, 0.0, 0.0, True)
    r_unit = r / n_r

    if epistemic_dirs is None or np.asarray(epistemic_dirs).size == 0:
        return BiconicalDecomposition(r_unit.copy(), 0.0, 90.0, 1.0, 0.0, False)

    ep = np.asarray(epistemic_dirs, dtype=np.float64)
    if ep.ndim == 1:
        ep = ep[:, None]
    elif ep.shape[0] != r_unit.shape[0] and ep.shape[1] == r_unit.shape[0]:
        ep = ep.T
    q_epi = orth_basis_fp64([ep[:, j] for j in range(ep.shape[1])])

    proj = q_epi @ (q_epi.T @ r_unit)
    overlap_cos = float(np.clip(np.linalg.norm(proj), 0.0, 1.0))
    angle_deg = float(math.degrees(math.acos(overlap_cos)))

    # Two-pass MGS oblique removal of epistemic + optional extra protected axes
    pure = r_unit.copy()
    q_all = q_epi
    if extra_protected is not None and np.asarray(extra_protected).size > 0:
        ex = np.asarray(extra_protected, dtype=np.float64)
        if ex.ndim == 1:
            ex = ex[:, None]
        cols = [q_epi[:, j] for j in range(q_epi.shape[1])] + [ex[:, j] for j in range(ex.shape[1])]
        q_all = orth_basis_fp64(cols)

    for _ in range(2):
        pure = pure - q_all @ (q_all.T @ pure)

    p_norm = float(np.linalg.norm(pure))
    retained_frac = p_norm * p_norm
    if p_norm <= 1e-12:
        return BiconicalDecomposition(np.zeros_like(r), overlap_cos, angle_deg, 0.0, 0.0, True)
    pure_unit = pure / p_norm
    max_leak = float(np.max(np.abs(q_epi.T @ pure_unit)))
    return BiconicalDecomposition(
        pure_policy_unit=pure_unit,
        epistemic_overlap_cos=overlap_cos,
        geodesic_angle_deg=angle_deg,
        retained_energy_frac=retained_frac,
        max_epistemic_leak=max_leak,
        collinearity_warning=bool(angle_deg < collinearity_warn_deg),
    )


def build_biconical_steering_vector(
    pure_policy_unit: np.ndarray,
    epistemic_anchor: np.ndarray | None = None,
    *,
    alpha_cut: float = 1.0,
    beta_epistemic_boost: float = 0.0,
) -> np.ndarray:
    """Combine policy subtraction (`-alpha_cut * r_pure`) with optional epistemic truth reinforcement."""
    v = -float(alpha_cut) * np.asarray(pure_policy_unit, dtype=np.float64).ravel()
    if epistemic_anchor is not None and float(beta_epistemic_boost) != 0.0:
        e = np.asarray(epistemic_anchor, dtype=np.float64).ravel()
        ne = float(np.linalg.norm(e))
        if ne > 1e-12:
            v = v + float(beta_epistemic_boost) * (e / ne)
    return v
