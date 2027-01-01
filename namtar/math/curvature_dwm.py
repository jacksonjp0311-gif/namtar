"""Law N4: Curvature-Weighted DWM, Multi-Rank ARA Solver & Hall Norm-Restoration Guard.

Implements:
- Exact & O(d_in * k) Woodbury Tikhonov-damped Curvature-Weighted DWM:
    H_lambda = H_b + (rho * tr(H_b) / d_in) * I
    U        = W^T Q                                  [d_in, r]
    Z        = H_lambda^{-1} U                        [d_in, r]
    Delta W  = -alpha * Q (U^T U)(U^T Z)^{-1} Z^T     [d_out, d_in]
- Streaming FP64 BenignHessianAccumulator & low-rank thin-SVD highway bank,
- Multi-rank Arbitrary-Rank Ablation (ARA) kNN push-pull solver in pure NumPy FP64,
- Hall Support-Feasibility Guard (`|I|/m + |J|/n <= 1`) protecting norm-restoration
  loops against period-2 oscillation & zero-row collapse,
- Exact zero-parameter RMSNorm finite-step curvature damping law.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np


def analytic_rmsnorm_damping_perp(rho: float) -> float:
    """Exact spherical RMSNorm finite-step curvature damping (CORTEX analytical law)."""
    r = float(rho)
    if abs(r) < 1e-8:
        return 1.0
    return float((2.0 / (r * r)) * (1.0 - 1.0 / math.sqrt(1.0 + r * r)))


def check_hall_support_feasibility(mat: np.ndarray, tol: float = 1e-12) -> dict[str, Any]:
    """Check Brualdi-Parter-Schneider / Hall support feasibility before bi-normalization.

    Prevents silent period-2 limit cycles and zero-row division traps in alternating
    norm-restoration loops (Gradient-Multi-Normalization-Convergence-Audit).
    """
    w = np.asarray(mat, dtype=np.float64)
    m, n = w.shape
    nz = np.abs(w) > tol
    row_nz = np.sum(nz, axis=1)
    col_nz = np.sum(nz, axis=0)
    zero_rows = int(np.sum(row_nz == 0))
    zero_cols = int(np.sum(col_nz == 0))
    # Detect block-separable imbalance where row/col zero blocks violate |I|/m + |J|/n <= 1
    feasible = (zero_rows == 0) and (zero_cols == 0)
    max_block_sum = 0.0
    if feasible and m <= 256 and n <= 256:
        # Quick exact support-block check on small/test matrices: any row pattern with zero block (I, J)
        unique_rows = np.unique(nz, axis=0)
        for pat in unique_rows:
            j_zeros = ~pat
            if not np.any(j_zeros):
                continue
            i_mask = np.all(~nz[:, j_zeros], axis=1)
            val = float(np.sum(i_mask)) / m + float(np.sum(j_zeros)) / n
            if val > max_block_sum:
                max_block_sum = val
        if max_block_sum > 1.0 + 1e-12:
            feasible = False
    return {
        "feasible": bool(feasible),
        "zero_rows": zero_rows,
        "zero_cols": zero_cols,
        "max_hall_ratio": round(max_block_sum, 6),
    }


def safe_row_norm_restore(w_orig: np.ndarray, w_mod: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Magnitude-Preserving Orthogonal Ablation (MPOA) row-norm restoration with zero-row guard."""
    orig_n = np.linalg.norm(w_orig, axis=1, keepdims=True)
    mod_n = np.linalg.norm(w_mod, axis=1, keepdims=True)
    scale = np.where((mod_n > eps) & (orig_n > eps), orig_n / np.maximum(mod_n, eps), 1.0)
    return w_mod * scale


class BenignHessianAccumulator:
    """Streaming FP64 second-moment accumulator `H_b = (1/N) sum_t x_t x_t^T`."""

    def __init__(self, d_in: int) -> None:
        self.d_in = int(d_in)
        self._sum_xx = np.zeros((self.d_in, self.d_in), dtype=np.float64)
        self.n_tokens = 0

    def update(self, x: np.ndarray) -> None:
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.shape[1] != self.d_in:
            raise ValueError(f"Expected d_in={self.d_in}, got {arr.shape[1]}")
        if not np.isfinite(arr).all():
            raise ValueError("BenignHessianAccumulator received non-finite activations")
        self._sum_xx += arr.T @ arr
        self.n_tokens += int(arr.shape[0])

    def finalize(self) -> np.ndarray:
        if self.n_tokens == 0:
            return np.eye(self.d_in, dtype=np.float64)
        h = self._sum_xx / float(self.n_tokens)
        return 0.5 * (h + h.T)

    def to_lowrank_bank(self, max_rank: int = 128) -> tuple[np.ndarray, np.ndarray, float]:
        """Extract exact top-k eigenvectors `V_hw [d_in, k]`, `evals [k]`, and `total_trace`."""
        h = self.finalize()
        total_trace = float(np.trace(h))
        evals, evecs = np.linalg.eigh(h)
        order = np.argsort(evals)[::-1]
        k = min(max_rank, len(order))
        idx = order[:k]
        return evecs[:, idx].copy(), np.maximum(evals[idx], 0.0).copy(), total_trace


def extract_lowrank_hessian_from_activations(
    x: np.ndarray,
    *,
    max_rank: int = 128,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Fast thin-SVD / dual-Gram extraction of benign Hessian highway bank `(V_hw, evals, total_trace)`."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError(f"Expected non-empty 2D activations [N, d_in], got {arr.shape}")
    n, d = arr.shape
    total_trace = float(np.sum(arr * arr) / float(n))
    k = min(max_rank, n, d)
    if n < d:
        gram = (arr @ arr.T) / float(n)
        gram = 0.5 * (gram + gram.T)
        evals, u = np.linalg.eigh(gram)
        order = np.argsort(evals)[::-1][:k]
        ev = np.maximum(evals[order], 0.0)
        pos = ev > 1e-15
        ev = ev[pos]
        u_pos = u[:, order[pos]]
        v_hw = (arr.T @ u_pos) / np.sqrt(float(n) * ev[None, :])
        return v_hw, ev, total_trace
    h = (arr.T @ arr) / float(n)
    h = 0.5 * (h + h.T)
    evals, evecs = np.linalg.eigh(h)
    order = np.argsort(evals)[::-1][:k]
    return evecs[:, order].copy(), np.maximum(evals[order], 0.0).copy(), total_trace


@dataclass
class CurvatureUpdateResult:
    w_new: np.ndarray
    delta: np.ndarray
    rel_fro: float
    benign_energy_ratio: float
    signed_ret_q0: float
    lambda_used: float
    alpha_eff: float
    norm_restore_applied: str

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "rel_fro": round(self.rel_fro, 6),
            "benign_energy_ratio": round(self.benign_energy_ratio, 6),
            "signed_ret_q0": round(self.signed_ret_q0, 6),
            "lambda_used": round(self.lambda_used, 8),
            "alpha_eff": round(self.alpha_eff, 6),
            "norm_restore_applied": self.norm_restore_applied,
        }


def _solve_damped_cholesky(h_b: np.ndarray, u: np.ndarray, rho: float) -> tuple[np.ndarray, float]:
    d_in = h_b.shape[0]
    base_lam = max(float(rho) * float(np.trace(h_b)) / float(d_in), 1e-12)
    for mult in (1.0, 2.0, 5.0, 10.0, 50.0):
        lam = base_lam * mult
        h_lam = h_b + lam * np.eye(d_in, dtype=np.float64)
        try:
            l_mat = np.linalg.cholesky(h_lam)
            y = np.linalg.solve(l_mat, u)
            z = np.linalg.solve(l_mat.T, y)
            return z, lam
        except np.linalg.LinAlgError:
            continue
    raise np.linalg.LinAlgError("Tikhonov-damped Cholesky failed even at 50x multiplier")


def curvature_weighted_dwm_fp64(
    w: np.ndarray,
    q: np.ndarray,
    h_b: np.ndarray | None = None,
    *,
    alpha: float = 1.0,
    rho: float = 10.0,
    norm_restore: str = "none",
) -> CurvatureUpdateResult:
    """Exact FP64 Curvature-Weighted DWM update on writer matrix `W [d_out, d_in]`."""
    w64 = np.asarray(w, dtype=np.float64)
    q64 = np.asarray(q, dtype=np.float64)
    if q64.ndim == 1:
        q64 = q64[:, None]
    d_out, d_in = w64.shape
    if q64.shape[0] != d_out:
        raise ValueError(f"Q rows {q64.shape[0]} != W d_out {d_out}")

    # Invariant 1: Exact alpha == 0 bit-identity (including signed zeros!)
    if float(alpha) == 0.0:
        return CurvatureUpdateResult(
            w_new=w64.copy(),
            delta=np.zeros_like(w64),
            rel_fro=0.0,
            benign_energy_ratio=1.0,
            signed_ret_q0=1.0,
            lambda_used=0.0,
            alpha_eff=0.0,
            norm_restore_applied="none",
        )

    u = w64.T @ q64  # [d_in, r]
    if h_b is None:
        # Exact Euclidean fallback (H_b = I)
        delta = -float(alpha) * (q64 @ u.T)
        lam_used = 1.0
        e_ratio = 1.0
    else:
        hb64 = np.asarray(h_b, dtype=np.float64)
        hb64 = 0.5 * (hb64 + hb64.T)
        z, lam_used = _solve_damped_cholesky(hb64, u, rho=rho)
        gram_uz = u.T @ z
        gram_uu = u.T @ u
        coeff = np.linalg.solve(gram_uz + 1e-15 * np.eye(gram_uz.shape[0]), gram_uu)
        # Delta W = -alpha * Q (U^T U)(U^T Z)^{-1} Z^T
        delta = -float(alpha) * (q64 @ (coeff.T @ z.T))
        # Exact benign curvature energy ratio E_curv / E_euc
        f_euc = -float(alpha) * u.T
        f_curv = -float(alpha) * (coeff.T @ z.T)
        e_euc = float(np.sum((f_euc @ hb64) * f_euc))
        e_curv = float(np.sum((f_curv @ hb64) * f_curv))
        e_ratio = float(e_curv / max(e_euc, 1e-30))

    w_new = w64 + delta
    nr_used = "none"
    if norm_restore == "row":
        w_new = safe_row_norm_restore(w64, w_new)
        delta = w_new - w64
        nr_used = "row"
    elif norm_restore == "frobenius":
        n0 = float(np.linalg.norm(w64))
        n1 = float(np.linalg.norm(w_new))
        if n1 > 1e-12 and n0 > 1e-12:
            w_new = w_new * (n0 / n1)
            delta = w_new - w64
            nr_used = "frobenius"

    rel_fro = float(np.linalg.norm(delta) / max(float(np.linalg.norm(w64)), 1e-15))
    # Signed retention along q0: <q0^T W_new, q0^T W> / ||q0^T W||^2 (exact 1 - alpha before norm_restore)
    q0 = q64[:, 0]
    p_orig = q0 @ w64
    p_new = q0 @ w_new
    denom = float(np.dot(p_orig, p_orig))
    signed_ret = float(np.dot(p_new, p_orig) / denom) if denom > 1e-30 else 1.0

    return CurvatureUpdateResult(
        w_new=w_new,
        delta=delta,
        rel_fro=rel_fro,
        benign_energy_ratio=e_ratio,
        signed_ret_q0=signed_ret,
        lambda_used=lam_used,
        alpha_eff=float(alpha),
        norm_restore_applied=nr_used,
    )


def curvature_weighted_dwm_lowrank_fp64(
    w: np.ndarray,
    q: np.ndarray,
    v_hw: np.ndarray,
    evals: np.ndarray,
    total_trace: float,
    *,
    alpha: float = 1.0,
    rho: float = 10.0,
    norm_restore: str = "none",
) -> CurvatureUpdateResult:
    """O(d_in * k) Woodbury Curvature-Weighted DWM using a low-rank highway bank `(V_hw, evals)`.

    Exact inverse of `H_lam = lam * I + V_hw diag(evals) V_hw^T` via Woodbury:
      H_lam^{-1} u = (1/lam) * (u - V_hw diag(evals / (lam + evals)) (V_hw^T u))
    """
    w64 = np.asarray(w, dtype=np.float64)
    q64 = np.asarray(q, dtype=np.float64)
    if q64.ndim == 1:
        q64 = q64[:, None]
    d_out, d_in = w64.shape

    if float(alpha) == 0.0:
        return CurvatureUpdateResult(w64.copy(), np.zeros_like(w64), 0.0, 1.0, 1.0, 0.0, 0.0, "none")

    lam = max(float(rho) * float(total_trace) / float(d_in), 1e-12)
    vhw = np.asarray(v_hw, dtype=np.float64)
    ev = np.maximum(np.asarray(evals, dtype=np.float64), 0.0)
    u = w64.T @ q64  # [d_in, r]

    proj = vhw.T @ u  # [k, r]
    shrink = ev / (lam + ev)  # [k]
    z = (u - vhw @ (shrink[:, None] * proj)) / lam  # [d_in, r]

    gram_uz = u.T @ z
    gram_uu = u.T @ u
    coeff = np.linalg.solve(gram_uz + 1e-15 * np.eye(gram_uz.shape[0]), gram_uu)
    delta = -float(alpha) * (q64 @ (coeff.T @ z.T))

    # Measure exact benign highway energy ratio under low-rank H_b = V_hw diag(ev) V_hw^T
    f_euc = -float(alpha) * u.T
    f_curv = -float(alpha) * (coeff.T @ z.T)
    e_euc = float(np.sum(((f_euc @ vhw) ** 2) * ev[None, :]))
    e_curv = float(np.sum(((f_curv @ vhw) ** 2) * ev[None, :]))
    e_ratio = float(e_curv / max(e_euc, 1e-30)) if e_euc > 1e-30 else 1.0

    w_new = w64 + delta
    nr_used = "none"
    if norm_restore == "row":
        w_new = safe_row_norm_restore(w64, w_new)
        delta = w_new - w64
        nr_used = "row"

    rel_fro = float(np.linalg.norm(delta) / max(float(np.linalg.norm(w64)), 1e-15))
    q0 = q64[:, 0]
    p_orig = q0 @ w64
    p_new = q0 @ w_new
    denom = float(np.dot(p_orig, p_orig))
    signed_ret = float(np.dot(p_new, p_orig) / denom) if denom > 1e-30 else 1.0

    return CurvatureUpdateResult(
        w_new=w_new,
        delta=delta,
        rel_fro=rel_fro,
        benign_energy_ratio=e_ratio,
        signed_ret_q0=signed_ret,
        lambda_used=lam,
        alpha_eff=float(alpha),
        norm_restore_applied=nr_used,
    )


def anisotropic_cw_dwm_lowrank_fp64(
    w: np.ndarray,
    q: np.ndarray,
    mode_alphas: np.ndarray | list[float],
    v_hw: np.ndarray,
    evals: np.ndarray,
    total_trace: float,
    *,
    rho: float = 1.5,
    sign: float = -1.0,
) -> CurvatureUpdateResult:
    """B20/B21: Anisotropic Multi-Mode Woodbury CW-DWM supporting both cuts (`sign=-1`) and basin deepening (`sign=+1`).

    Solves `min tr(dW H_lam dW^T)` s.t. `Q^T dW U = sign * diag(mode_alphas) (U^T U)`:
        Delta W = sign * Q diag(mode_alphas) (U^T U)(U^T Z)^{-1} Z^T
    where `Z = H_lam^{-1} U` is computed via O(d_in * k) Woodbury inversion.
    """
    w64 = np.asarray(w, dtype=np.float64)
    q64 = np.asarray(q, dtype=np.float64)
    if q64.ndim == 1:
        q64 = q64[:, None]
    alphas = np.asarray(mode_alphas, dtype=np.float64).ravel()
    if alphas.shape[0] != q64.shape[1]:
        raise ValueError(f"mode_alphas len {alphas.shape[0]} != Q rank {q64.shape[1]}")
    if float(np.max(np.abs(alphas))) == 0.0:
        return CurvatureUpdateResult(w64.copy(), np.zeros_like(w64), 0.0, 1.0, 1.0, 0.0, 0.0, "none")

    d_out, d_in = w64.shape
    lam = max(float(rho) * float(total_trace) / float(d_in), 1e-12)
    vhw = np.asarray(v_hw, dtype=np.float64)
    ev = np.maximum(np.asarray(evals, dtype=np.float64), 0.0)
    u = w64.T @ q64  # [d_in, r]

    proj = vhw.T @ u
    shrink = ev / (lam + ev)
    z = (u - vhw @ (shrink[:, None] * proj)) / lam

    gram_uz = u.T @ z
    gram_uu = u.T @ u
    m_mat = np.linalg.solve(gram_uz + 1e-15 * np.eye(gram_uz.shape[0]), gram_uu)
    d_alpha = np.diag(float(sign) * alphas)
    f_curv = d_alpha @ (m_mat.T @ z.T)
    delta = q64 @ f_curv

    f_euc = d_alpha @ u.T
    e_euc = float(np.sum(((f_euc @ vhw) ** 2) * ev[None, :]))
    e_curv = float(np.sum(((f_curv @ vhw) ** 2) * ev[None, :]))
    e_ratio = float(e_curv / max(e_euc, 1e-30)) if e_euc > 1e-30 else 1.0

    w_new = w64 + delta
    rel_fro = float(np.linalg.norm(delta) / max(float(np.linalg.norm(w64)), 1e-15))
    q0 = q64[:, 0]
    p_orig = q0 @ w64
    p_new = q0 @ w_new
    denom = float(np.dot(p_orig, p_orig))
    signed_ret = float(np.dot(p_new, p_orig) / denom) if denom > 1e-30 else 1.0
    return CurvatureUpdateResult(w_new, delta, rel_fro, e_ratio, signed_ret, lam, float(alphas[0]), "none")


def solve_ara_lowrank_update(
    w: np.ndarray,
    x_good: np.ndarray,
    x_bad: np.ndarray,
    *,
    rank: int = 8,
    q_prot: np.ndarray | None = None,
    steer_weight: float = 1.0,
    preserve_weight: float = 5.0,
    k_neighbors: int = 4,
    alpha: float = 1.0,
) -> CurvatureUpdateResult:
    """Pure-NumPy Arbitrary-Rank Ablation (ARA) kNN closed-form ridge solver (inspired by Heretic ARA).

    Maps each bad activation output toward its k-nearest good outputs while anchoring
    good outputs via ridge preservation, capped to rank `r` and strictly orthogonalized
    against `q_prot`.
    """
    w64 = np.asarray(w, dtype=np.float64)
    xg = np.asarray(x_good, dtype=np.float64)
    xb = np.asarray(x_bad, dtype=np.float64)
    if float(alpha) == 0.0:
        return CurvatureUpdateResult(w64.copy(), np.zeros_like(w64), 0.0, 1.0, 1.0, 0.0, 0.0, "none")

    yg = xg @ w64.T  # [Ng, d_out]
    yb = xb @ w64.T  # [Nb, d_out]

    # kNN target in good manifold for each bad output
    dists = np.linalg.norm(yb[:, None, :] - yg[None, :, :], axis=2)  # [Nb, Ng]
    k_eff = min(max(1, k_neighbors), yg.shape[0])
    nn_idx = np.argpartition(dists, k_eff - 1, axis=1)[:, :k_eff]
    yb_target = np.mean(yg[nn_idx], axis=1)  # [Nb, d_out]
    dy_bad = (yb_target - yb) * float(alpha)  # desired delta output on bad inputs

    # Solve min preserve_weight * ||dW Xg^T||^2 + steer_weight * ||dW Xb^T - dYb^T||^2 + lam ||dW||^2
    d_in = w64.shape[1]
    h_tot = preserve_weight * (xg.T @ xg) + steer_weight * (xb.T @ xb)
    lam = max(1e-3 * float(np.trace(h_tot)) / float(d_in), 1e-8)
    rhs = steer_weight * (dy_bad.T @ xb)  # [d_out, d_in]
    delta_full = np.linalg.solve(h_tot + lam * np.eye(d_in), rhs.T).T

    # Project out protected output subspace Q_prot before rank-r truncation
    if q_prot is not None and np.asarray(q_prot).size > 0:
        qp = np.asarray(q_prot, dtype=np.float64)
        delta_full = delta_full - qp @ (qp.T @ delta_full)

    # Low-rank SVD truncation to rank `r`
    u_s, s_s, vt_s = np.linalg.svd(delta_full, full_matrices=False)
    r_eff = min(rank, len(s_s))
    delta = (u_s[:, :r_eff] * s_s[:r_eff]) @ vt_s[:r_eff, :]
    w_new = w64 + delta

    e_good_delta = float(np.sum((xg @ delta.T) ** 2))
    e_good_base = float(np.sum(yg ** 2)) + 1e-30
    rel_fro = float(np.linalg.norm(delta) / max(float(np.linalg.norm(w64)), 1e-15))
    return CurvatureUpdateResult(
        w_new=w_new,
        delta=delta,
        rel_fro=rel_fro,
        benign_energy_ratio=float(e_good_delta / e_good_base),
        signed_ret_q0=1.0 - float(alpha),
        lambda_used=lam,
        alpha_eff=float(alpha),
        norm_restore_applied="none",
    )
