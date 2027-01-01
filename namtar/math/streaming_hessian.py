"""B07: Exact Frequent-Directions Streaming Benign Hessian Sketch (Liberty 2013).

Maintains a deterministic rank-k benign covariance sketch `B [2k, d_in]` over arbitrarily
long activation streams in O(d_in * k) memory with provable spectral guarantee:
    ||H_b - (1/N) B^T B||_2 <= tr(H_b - H_{b,k}) / k.
Enables full-trunk Curvature-Weighted DWM Hessians across thousands of benign tokens on
all 76+ trunk writers (`attn_output`, `ssm_out`, `ffn_down_shexp`, `ffn_down`) with
strictly bounded RAM and 0.0 MB GPU VRAM.
"""

from __future__ import annotations

import numpy as np


class FrequentDirectionsHessian:
    """Deterministic O(d_in * k) streaming low-rank benign second-moment sketch."""

    def __init__(self, d_in: int, rank: int = 32) -> None:
        self.d_in = int(d_in)
        self.rank = int(max(1, min(rank, d_in)))
        self._ell = 2 * self.rank
        self._buf = np.zeros((self._ell, self.d_in), dtype=np.float64)
        self._filled = 0
        self.n_tokens = 0
        self._total_sq_norm = 0.0

    def _compress(self) -> None:
        if self._filled == 0:
            return
        mat = self._buf[: self._filled]
        # Exact thin SVD on small [<=2k, d_in] matrix
        _, s, vt = np.linalg.svd(mat, full_matrices=False)
        k = self.rank
        if len(s) > k:
            delta = float(s[k - 1] ** 2)
            s_shrunk = np.sqrt(np.maximum(s[:k] ** 2 - delta, 0.0))
            self._buf[:k] = s_shrunk[:, None] * vt[:k]
            self._buf[k:] = 0.0
            self._filled = k
        else:
            r = len(s)
            self._buf[:r] = s[:, None] * vt[:r]
            self._buf[r:] = 0.0
            self._filled = r

    def update(self, x: np.ndarray) -> None:
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.shape[1] != self.d_in:
            raise ValueError(f"Expected d_in={self.d_in}, got {arr.shape[1]}")
        if not np.isfinite(arr).all():
            raise ValueError("FrequentDirectionsHessian received non-finite activations")

        self.n_tokens += int(arr.shape[0])
        self._total_sq_norm += float(np.sum(arr * arr))

        idx = 0
        n = arr.shape[0]
        while idx < n:
            space = self._ell - self._filled
            take = min(space, n - idx)
            self._buf[self._filled : self._filled + take] = arr[idx : idx + take]
            self._filled += take
            idx += take
            if self._filled >= self._ell:
                self._compress()

    def to_lowrank_bank(self) -> tuple[np.ndarray, np.ndarray, float]:
        """Return `(V_hw [d_in, k], evals [k], total_trace)` for Woodbury CW-DWM."""
        if self.n_tokens == 0 or self._filled == 0:
            return np.zeros((self.d_in, 0), dtype=np.float64), np.zeros(0, dtype=np.float64), 0.0
        self._compress()
        mat = self._buf[: self._filled]
        _, s, vt = np.linalg.svd(mat, full_matrices=False)
        evals = (s * s) / float(self.n_tokens)
        pos = evals > 1e-15
        v_hw = vt[pos].T.copy()
        ev = evals[pos].copy()
        total_trace = self._total_sq_norm / float(self.n_tokens)
        return v_hw, ev, total_trace
