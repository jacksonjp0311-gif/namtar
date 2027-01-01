"""Law N5: Scale-Preserving Quantized GGUF Codecs, Joint Bilateral 1-ULP & Reversible `.namtar.diff`.

Zero PyTorch / zero CUDA pure-NumPy FP64 codecs supporting:
- `Q8_0` (34 bytes / 32 weights): preserve-or-grow FP16 scales, `mse_opt`, Joint Bilateral 1-ULP, exact `alpha=0` bit-identity
- `Q4_K` (144 bytes / 256 weights): Path A sub-block-local bump + Path B super-block ceiling, `mse_opt`, `bilat-auto`/`bilateral`/`sr-stay`/`nearest`
- `MXFP4` (17 bytes / 32 weights): OCP `UE8M0` + `E2M1`, signed-zero preservation, `mse_opt`, Joint Bilateral 1-ULP
- `BF16`, `F16`, `F32`: exact round-to-nearest-even encoding
- `.namtar.diff` (`NAMTARDIFF01`): zero-pickle, zlib-compressed XOR binary diff with SHA-256 verification and guaranteed bit-exact rollback.
"""

from __future__ import annotations

import hashlib
import json
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

_UE8M0_BIAS = 127
_E2M1_MAX = 6.0

AbsorptionMode = Literal["nearest", "sr", "sr-stay", "bilateral", "bilat-auto"]
_ABSORPTION_MODES = frozenset({"nearest", "sr", "sr-stay", "bilateral", "bilat-auto"})

E2M1_CODEBOOK_FP64 = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float64,
)
_E2M1_UNIQUE_CODES = np.array([15, 14, 13, 12, 11, 10, 9, 0, 1, 2, 3, 4, 5, 6, 7], dtype=np.uint8)
_E2M1_SORTED_VALUES = E2M1_CODEBOOK_FP64[_E2M1_UNIQUE_CODES]

NAMTAR_DIFF_MAGIC = b"NAMTARDIFF01"


class CodecError(ValueError):
    """Raised when quantized scale/code invariants or round-trip contracts are violated."""


@dataclass(frozen=True)
class CodecAuditResult:
    codec_id: str
    grown_blocks: int
    shrunk_blocks: int
    nonfinite_count: int
    rel_l2_error: float
    max_abs_error: float
    alpha0_bit_exact: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "codec_id": self.codec_id,
            "grown_blocks": self.grown_blocks,
            "shrunk_blocks": self.shrunk_blocks,
            "nonfinite_count": self.nonfinite_count,
            "rel_l2_error": round(self.rel_l2_error, 6),
            "max_abs_error": round(self.max_abs_error, 6),
            "alpha0_bit_exact": self.alpha0_bit_exact,
        }


def _error_metrics(ref: np.ndarray, rec: np.ndarray) -> tuple[float, float]:
    diff = rec - ref
    max_abs = float(np.max(np.abs(diff))) if diff.size else 0.0
    ref_norm = float(np.linalg.norm(ref))
    rel_l2 = float(np.linalg.norm(diff) / ref_norm) if ref_norm > 0.0 else 0.0
    return rel_l2, max_abs


def _validate_absorption_mode(absorption: str) -> None:
    if absorption not in _ABSORPTION_MODES:
        raise CodecError(f"Unsupported absorption mode {absorption!r}; expected {sorted(_ABSORPTION_MODES)}")


def _sr_stay_polish_fp64(
    w_target: np.ndarray,
    idx_sr: np.ndarray,
    idx_alt: np.ndarray,
    sc_exp: np.ndarray,
    off_exp: np.ndarray,
    sorted_vals: np.ndarray,
    subspace_u: np.ndarray,
    *,
    stay_alpha: float = 0.01,
    sweeps: int = 1,
) -> np.ndarray:
    """Stay-regularized 1-ULP subspace polish around an unbiased SR draw."""
    u64 = np.asarray(subspace_u, dtype=np.float64)
    if u64.ndim == 1:
        u64 = u64[:, None]
    if u64.ndim != 2 or u64.shape[0] != w_target.shape[0]:
        raise CodecError(f"subspace_u shape {u64.shape} incompatible with rows={w_target.shape[0]}")
    if u64.shape[1] == 0:
        return idx_sr

    v_sr = sorted_vals[idx_sr] * sc_exp - off_exp
    v_alt = sorted_vals[idx_alt] * sc_exp - off_exp
    d_base = v_alt - v_sr
    f_stay = float(stay_alpha) * (d_base * d_base)
    us_n2 = np.sum(u64 * u64, axis=1)
    row_order = np.argsort(-us_n2)
    state_alt = np.zeros(w_target.shape, dtype=bool)

    for _ in range(max(1, int(sweeps))):
        w_cur = np.where(state_alt, v_alt, v_sr)
        resid = u64.T @ (w_cur - w_target)
        flips = 0
        for i in row_order:
            un2 = float(us_n2[i])
            if un2 < 1e-12:
                continue
            if not np.any(state_alt[i]):
                d = d_base[i]
                df = f_stay[i]
            else:
                sgn = np.where(state_alt[i], -1.0, 1.0)
                d = d_base[i] * sgn
                df = f_stay[i] * sgn
            u_row = u64[i]
            dj = df + (2.0 * d * (u_row @ resid) + (d * d) * un2)
            sel = np.flatnonzero(dj < -1e-13)
            if sel.size:
                state_alt[i, sel] = ~state_alt[i, sel]
                resid[:, sel] += np.outer(u_row, d[sel])
                flips += int(sel.size)
        if flips == 0:
            break
    return np.where(state_alt, idx_alt, idx_sr)


def _joint_bilateral_1ulp_fp64(
    w_target: np.ndarray,
    idx_init: np.ndarray,
    idx_alt: np.ndarray,
    sc_exp: np.ndarray,
    off_exp: np.ndarray,
    sorted_vals: np.ndarray,
    subspace_u: np.ndarray | None,
    subspace_v: np.ndarray | None,
    *,
    lam_u: float = 40.0,
    lam_v: float = 40.0,
    sweeps: int = 3,
) -> np.ndarray:
    """Deterministic zero-RNG Joint Bilateral 1-ULP Curvature-Lattice Absorber.

    Minimizes simultaneously within 1-ULP flips `idx_init <-> idx_alt`:
        ||W_q - W_target||_F^2 + lam_u ||U^T (W_q - W_target)||_F^2 + lam_v ||(W_q - W_target) V||_F^2
    where `U` spans target/protected output axes and `V` spans high-curvature benign input highways.
    """
    rows, cols = w_target.shape
    use_u = subspace_u is not None and np.asarray(subspace_u).size > 0 and lam_u > 0.0
    use_v = subspace_v is not None and np.asarray(subspace_v).size > 0 and lam_v > 0.0
    if not (use_u or use_v):
        return idx_init

    u64 = np.empty((rows, 0), dtype=np.float64)
    if use_u:
        u64 = np.asarray(subspace_u, dtype=np.float64)
        if u64.ndim == 1:
            u64 = u64[:, None]
        if u64.ndim != 2 or u64.shape[0] != rows:
            raise CodecError(f"subspace_u shape {u64.shape} incompatible with rows={rows}")

    v64 = np.empty((cols, 0), dtype=np.float64)
    if use_v:
        v64 = np.asarray(subspace_v, dtype=np.float64)
        if v64.ndim == 1:
            v64 = v64[:, None]
        if v64.ndim != 2 or v64.shape[0] != cols:
            raise CodecError(f"subspace_v shape {v64.shape} incompatible with cols={cols}")

    v_init = sorted_vals[idx_init] * sc_exp - off_exp
    v_alt = sorted_vals[idx_alt] * sc_exp - off_exp
    d_base = v_alt - v_init
    f_frob = (v_alt - w_target) ** 2 - (v_init - w_target) ** 2
    u_n2 = np.sum(u64 * u64, axis=1) if use_u else np.zeros(rows, dtype=np.float64)
    v_n2 = np.sum(v64 * v64, axis=1) if use_v else np.zeros(cols, dtype=np.float64)
    row_order = np.argsort(-u_n2) if use_u else np.arange(rows)
    state = np.zeros((rows, cols), dtype=bool)

    for _ in range(max(1, int(sweeps))):
        w_cur = np.where(state, v_alt, v_init)
        r_u = (u64.T @ (w_cur - w_target)) if use_u else None
        r_v = ((w_cur - w_target) @ v64) if use_v else None
        flips = 0
        for i in row_order:
            sgn = np.where(state[i], -1.0, 1.0)
            d = d_base[i] * sgn
            df = f_frob[i] * sgn
            dj_u = (
                lam_u * (2.0 * d * (u64[i] @ r_u) + (d * d) * float(u_n2[i]))
                if use_u and r_u is not None
                else np.zeros(cols, dtype=np.float64)
            )
            if not use_v or r_v is None:
                sel = np.flatnonzero((df + dj_u) < -1e-13)
                if sel.size and r_u is not None:
                    state[i, sel] = ~state[i, sel]
                    r_u[:, sel] += np.outer(u64[i], d[sel])
                    flips += int(sel.size)
                continue
            rv_i = r_v[i].copy()
            dj_v_est = lam_v * (2.0 * d * (v64 @ rv_i) + (d * d) * v_n2)
            tot_est = df + dj_u + dj_v_est
            cand = np.flatnonzero(tot_est < -1e-13)
            if cand.size == 0:
                continue
            # Vectorized pre-slice + steepest-K cap for 10x speedup with strict monotone descent
            max_k = max(64, cols // 48)
            if cand.size > max_k:
                part = np.argpartition(tot_est[cand], max_k)[:max_k]
                order_j = cand[part[np.argsort(tot_est[cand[part]])]]
            else:
                order_j = cand[np.argsort(tot_est[cand])]
            u_i = u64[i] if use_u else None
            v_sub = v64[order_j]
            d_sub = d[order_j]
            base_sub = (df + dj_u)[order_j]
            vn2_sub = v_n2[order_j]
            for idx_k in range(order_j.size):
                dj = float(d_sub[idx_k])
                vj = v_sub[idx_k]
                dj_tot = float(base_sub[idx_k]) + lam_v * (
                    2.0 * dj * float(np.dot(vj, rv_i)) + (dj * dj) * float(vn2_sub[idx_k])
                )
                if dj_tot < -1e-13:
                    j = int(order_j[idx_k])
                    state[i, j] = not state[i, j]
                    if use_u and r_u is not None and u_i is not None:
                        r_u[:, j] += u_i * dj
                    rv_i += dj * vj
                    flips += 1
            r_v[i] = rv_i
        if flips == 0:
            break

    return np.where(state, idx_alt, idx_init)


def encode_bf16_bytes(arr: np.ndarray) -> bytes:
    """Round-to-nearest-even float32 -> BF16 raw bytes."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    if not np.isfinite(f32).all():
        raise CodecError("BF16 input contains non-finite values")
    u32 = f32.view(np.uint32)
    rounding = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    bf16 = ((u32 + rounding) >> np.uint32(16)).astype("<u2")
    return bf16.tobytes()


def encode_f16_bytes(arr: np.ndarray) -> bytes:
    f16 = np.ascontiguousarray(arr, dtype="<f2")
    if not np.isfinite(f16).all():
        raise CodecError("F16 input contains non-finite values")
    return f16.tobytes()


def encode_f32_bytes(arr: np.ndarray) -> bytes:
    f32 = np.ascontiguousarray(arr, dtype="<f4")
    if not np.isfinite(f32).all():
        raise CodecError("F32 input contains non-finite values")
    return f32.tobytes()


def _unpack_k4_scales_mins(scales_bytes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    q = scales_bytes.astype(np.uint16)
    sc = np.empty((q.shape[0], 8), dtype=np.uint8)
    mn = np.empty((q.shape[0], 8), dtype=np.uint8)
    sc[:, 0:4] = (q[:, 0:4] & 63).astype(np.uint8)
    mn[:, 0:4] = (q[:, 4:8] & 63).astype(np.uint8)
    sc[:, 4:8] = ((q[:, 8:12] & 0x0F) | ((q[:, 0:4] >> 6) << 4)).astype(np.uint8)
    mn[:, 4:8] = ((q[:, 8:12] >> 4) | ((q[:, 4:8] >> 6) << 4)).astype(np.uint8)
    return sc, mn


def _pack_k4_scales_mins(sc_u8: np.ndarray, mn_u8: np.ndarray) -> np.ndarray:
    sc = sc_u8.astype(np.uint8) & 63
    mn = mn_u8.astype(np.uint8) & 63
    out = np.empty((sc.shape[0], 12), dtype=np.uint8)
    out[:, 0:4] = sc[:, 0:4] | ((sc[:, 4:8] >> 4) << 6)
    out[:, 4:8] = mn[:, 0:4] | ((mn[:, 4:8] >> 4) << 6)
    out[:, 8:12] = (sc[:, 4:8] & 0x0F) | ((mn[:, 4:8] & 0x0F) << 4)
    return out


def _nearest_e2m1_codes(norm_f64: np.ndarray, orig_codes: np.ndarray | None) -> np.ndarray:
    flat = norm_f64.reshape(-1)
    pos = np.searchsorted(_E2M1_SORTED_VALUES, flat, side="left")
    lo = np.clip(pos - 1, 0, len(_E2M1_SORTED_VALUES) - 1)
    hi = np.clip(pos, 0, len(_E2M1_SORTED_VALUES) - 1)
    lo_err = np.abs(flat - _E2M1_SORTED_VALUES[lo])
    hi_err = np.abs(flat - _E2M1_SORTED_VALUES[hi])
    choose_hi = hi_err < lo_err
    selected = _E2M1_UNIQUE_CODES[np.where(choose_hi, hi, lo)].copy()
    best_err = np.where(choose_hi, hi_err, lo_err)
    if orig_codes is not None:
        orig_arr = np.ascontiguousarray(orig_codes).view(np.uint8)
        orig = orig_arr.reshape(-1)
        orig_vals = E2M1_CODEBOOK_FP64[orig]
        tied = np.abs(flat - orig_vals) <= best_err + 1e-15
        selected[tied] = orig[tied]
    return selected.reshape(norm_f64.shape)


class GGUFQ80Codec:
    """Native 8-bit GGML `Q8_0` codec (34 bytes / 32 weights = FP16 `d` + 32 x int8 `qs`).

    Guarantees `shrunk_blocks == 0`, `nonfinite_count == 0`, exact `alpha=0` bit-identity,
    `mse_opt` overflow gating, and optional deterministic Joint Bilateral 1-ULP absorption.
    """

    name: str = "gguf_q8_0_32"

    @staticmethod
    def unpack_ggml_blocks(raw: bytes, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
        m, k = shape
        if k % 32 != 0:
            raise CodecError(f"K={k} must be divisible by 32 for Q8_0")
        n_blocks = (m * k) // 32
        if len(raw) != n_blocks * 34:
            raise CodecError(f"raw Q8_0 length {len(raw)} != expected {n_blocks * 34}")
        b = np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, 34)
        scales_f16 = b[:, 0:2].copy().view("<f2").reshape(m, k // 32)
        qs = b[:, 2:34].copy().view(np.int8).reshape(m, k)
        return qs, scales_f16

    @staticmethod
    def pack_ggml_blocks(qs: np.ndarray, scales_f16: np.ndarray) -> bytes:
        q = np.ascontiguousarray(qs, dtype=np.int8)
        s = np.ascontiguousarray(scales_f16, dtype="<f2")
        m, k = q.shape
        n_blocks = (m * k) // 32
        out = np.empty((n_blocks, 34), dtype=np.uint8)
        out[:, 0:2] = s.view(np.uint8).reshape(n_blocks, 2)
        out[:, 2:34] = q.view(np.uint8).reshape(n_blocks, 32)
        return out.tobytes()

    def decode_fp64(self, qs: np.ndarray, scales_f16: np.ndarray) -> np.ndarray:
        s64 = np.asarray(scales_f16, dtype=np.float64)
        if not np.isfinite(s64).all():
            raise CodecError("Q8_0 scales contain non-finite FP16 values")
        return np.asarray(qs, dtype=np.float64) * np.repeat(s64, 32, axis=1)

    def encode(
        self,
        values: np.ndarray,
        orig_scales_f16: np.ndarray | None = None,
        *,
        orig_qs: np.ndarray | None = None,
        mse_opt: bool = True,
        absorption: AbsorptionMode = "bilat-auto",
        subspace_u: np.ndarray | None = None,
        subspace_v: np.ndarray | None = None,
        lam_u: float = 40.0,
        lam_v: float = 40.0,
        polish_sweeps: int = 2,
        deadband_tau: float = 0.15,
    ) -> tuple[np.ndarray, np.ndarray, CodecAuditResult]:
        _validate_absorption_mode(absorption)
        vals = np.asarray(values, dtype=np.float64)
        if vals.ndim != 2 or vals.shape[1] % 32 != 0:
            raise CodecError(f"Q8_0 values must be 2D with K%32==0, got {vals.shape}")
        if not np.isfinite(vals).all():
            raise CodecError("Q8_0 values contain non-finite elements")
        m, k = vals.shape
        blk = vals.reshape(m, k // 32, 32)
        amax = np.max(np.abs(blk), axis=2)

        # Required positive FP16 scale covering amax / 127.0
        req_f16 = (amax / 127.0).astype("<f2")
        under_req = (req_f16.astype(np.float64) * 127.0) < (amax - 1e-12)
        if np.any(under_req):
            req_f16 = np.where(under_req, np.nextafter(req_f16, np.float16(np.inf)), req_f16)

        if orig_scales_f16 is None:
            new_scales = req_f16
            orig_s64 = req_f16.astype(np.float64)
            grown = 0
            shrunk = 0
        else:
            orig_s = np.ascontiguousarray(orig_scales_f16, dtype="<f2")
            orig_s64 = orig_s.astype(np.float64)
            # Preserve-or-grow: only bump scale if amax exceeds 127.5 * |orig_s|
            overflow = amax > (127.5 * np.abs(orig_s64) + 1e-12)
            cand_scales = np.where(overflow, np.maximum(np.abs(orig_s), req_f16), orig_s)
            if mse_opt and np.any(overflow):
                oi, oj = np.nonzero(overflow)
                sub_b = blk[oi, oj]
                s0 = orig_s64[oi, oj][:, None]
                s1 = cand_scales[oi, oj].astype(np.float64)[:, None]
                q0 = np.clip(np.rint(np.where(np.abs(s0) > 1e-30, sub_b / s0, 0.0)), -127, 127)
                q1 = np.clip(np.rint(np.where(np.abs(s1) > 1e-30, sub_b / s1, 0.0)), -127, 127)
                mse0 = np.sum((sub_b - q0 * s0) ** 2, axis=1)
                mse1 = np.sum((sub_b - q1 * s1) ** 2, axis=1)
                keep0 = mse0 <= mse1
                cand_scales[oi[keep0], oj[keep0]] = orig_s[oi[keep0], oj[keep0]]
            new_scales = cand_scales
            new_s64 = new_scales.astype(np.float64)
            grown = int(np.sum(np.abs(new_s64) > (np.abs(orig_s64) + 1e-15)))
            shrunk = int(np.sum(np.abs(new_s64) < (np.abs(orig_s64) - 1e-15)))
            if shrunk != 0:
                raise CodecError(f"Q8_0 preserve-or-grow broken: shrunk_blocks={shrunk}")

        sc_exp = np.repeat(new_scales.astype(np.float64), 32, axis=1)
        zero_sc = np.abs(sc_exp) < 1e-30
        safe_sc = np.where(zero_sc, 1.0, sc_exp)
        q_real = np.where(zero_sc, 0.0, vals / safe_sc)
        q_clip = np.clip(q_real, -127.0, 127.0)

        mode = absorption
        if mode == "bilat-auto":
            # On 8-bit Q8_0 (255 levels, ~0.4% ULP), preserve-or-grow nearest avoids 1-ULP bilateral flip floors
            # while reserving Joint Bilateral 1-ULP for 4-bit Q4_K / MXFP4 or explicit absorption="bilateral".
            mode = "nearest"

        if mode == "bilateral" and (subspace_u is not None or subspace_v is not None):
            # Shift int8 [-127..127] to index [0..254]
            svals = np.arange(-127, 128, dtype=np.float64)
            q_shift = q_clip + 127.0
            lo_q = np.floor(q_shift).astype(np.int16)
            hi_q = np.minimum(lo_q + 1, 254).astype(np.int16)
            frac = q_shift - lo_q.astype(np.float64)
            exact_hit = (frac <= 1e-14) | (frac >= (1.0 - 1e-14))
            # v0.2.0 Deadband Gate: lock quiet Q8_0 entries whose continuous delta is < deadband_tau * ULP
            if orig_qs is not None and deadband_tau > 0.0:
                orig_q64 = np.ascontiguousarray(orig_qs, dtype=np.int8).astype(np.float64)
                quiet = np.abs(q_clip - orig_q64) < float(deadband_tau)
                exact_hit = exact_hit | quiet
            choose_hi = frac >= 0.5
            idx_near = np.where(choose_hi, hi_q, lo_q).astype(np.int16)
            idx_alt = np.where(exact_hit, idx_near, np.where(choose_hi, lo_q, hi_q)).astype(np.int16)
            idx_out = _joint_bilateral_1ulp_fp64(
                vals,
                idx_near,
                idx_alt,
                sc_exp,
                np.zeros_like(sc_exp),
                svals,
                subspace_u,
                subspace_v,
                lam_u=lam_u,
                lam_v=lam_v,
                sweeps=max(polish_sweeps, 2),
            )
            qs_out = (idx_out - 127).astype(np.int8)
        else:
            qs_out = np.clip(np.rint(q_clip), -127, 127).astype(np.int8)

        if orig_qs is not None:
            orig_q = np.ascontiguousarray(orig_qs, dtype=np.int8)
            cand_err = np.abs(q_clip - qs_out.astype(np.float64))
            orig_err = np.abs(q_clip - orig_q.astype(np.float64))
            qs_out = np.where(orig_err <= cand_err + 1e-14, orig_q, qs_out)

        rec = self.decode_fp64(qs_out, new_scales)
        nonfinite_out = int(np.sum(~np.isfinite(rec)))
        if nonfinite_out != 0:
            raise CodecError(f"Q8_0 encoded output has {nonfinite_out} non-finite elements")
        rel_l2, max_abs = _error_metrics(vals, rec)
        bit_exact = bool(
            orig_qs is not None
            and orig_scales_f16 is not None
            and grown == 0
            and shrunk == 0
            and np.array_equal(new_scales.view(np.uint16), np.ascontiguousarray(orig_scales_f16, dtype="<f2").view(np.uint16))
            and np.array_equal(qs_out, np.ascontiguousarray(orig_qs, dtype=np.int8))
        )
        return (
            qs_out,
            new_scales,
            CodecAuditResult(self.name, grown, shrunk, nonfinite_out, rel_l2, max_abs, bit_exact),
        )


class GGUFQ4KCodec:
    """Native 4-bit GGML `Q4_K` super-block codec (144 bytes / 256 weights = 8x32 affine 4-bit)."""

    name: str = "gguf_q4_k_affine_256x32"

    @staticmethod
    def unpack_ggml_blocks(raw: bytes, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
        m, k = shape
        if k % 256 != 0:
            raise CodecError(f"K={k} must be divisible by 256 for Q4_K")
        n_blocks = (m * k) // 256
        if len(raw) != n_blocks * 144:
            raise CodecError(f"raw Q4_K length {len(raw)} != expected {n_blocks * 144}")
        b = np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, 144)
        headers = b[:, 0:16].copy()
        qs = b[:, 16:144]
        codes = np.empty((n_blocks, 256), dtype=np.uint8)
        for g in range(4):
            q = qs[:, g * 32 : (g + 1) * 32]
            codes[:, g * 64 : g * 64 + 32] = q & 0x0F
            codes[:, g * 64 + 32 : (g + 1) * 64] = q >> 4
        return codes.reshape(m, k), headers

    @staticmethod
    def pack_ggml_blocks(codes: np.ndarray, headers: np.ndarray) -> bytes:
        c = np.ascontiguousarray(codes, dtype=np.uint8)
        h = np.ascontiguousarray(headers, dtype=np.uint8)
        if np.any(c > 15):
            raise CodecError(f"Q4_K codes must be in [0, 15], got max={int(c.max())}")
        n_blocks = c.size // 256
        b = np.empty((n_blocks, 144), dtype=np.uint8)
        b[:, 0:16] = h
        c_blk = c.reshape(n_blocks, 256)
        qs = b[:, 16:144]
        for g in range(4):
            qs[:, g * 32 : (g + 1) * 32] = (
                (c_blk[:, g * 64 : g * 64 + 32] & 0x0F)
                | ((c_blk[:, g * 64 + 32 : (g + 1) * 64] & 0x0F) << 4)
            )
        return b.tobytes()

    @staticmethod
    def _decode_headers_fp64(headers_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        d = headers_u8[:, 0:2].copy().view("<f2").astype(np.float64)
        dmin = headers_u8[:, 2:4].copy().view("<f2").astype(np.float64)
        if not np.isfinite(d).all() or not np.isfinite(dmin).all():
            raise CodecError("Q4_K header contains non-finite FP16 d or dmin")
        sc, mn = _unpack_k4_scales_mins(headers_u8[:, 4:16])
        return d * sc.astype(np.float64), dmin * mn.astype(np.float64)

    def decode_fp64(self, codes: np.ndarray, headers: np.ndarray) -> np.ndarray:
        c = np.ascontiguousarray(codes, dtype=np.uint8)
        h = np.ascontiguousarray(headers, dtype=np.uint8)
        m, k = c.shape
        d_eff, m_eff = self._decode_headers_fp64(h)
        sc_exp = np.repeat(d_eff, 32, axis=1).reshape(m, k)
        off_exp = np.repeat(m_eff, 32, axis=1).reshape(m, k)
        return c.astype(np.float64) * sc_exp - off_exp

    def encode(
        self,
        values: np.ndarray,
        orig_headers: np.ndarray,
        *,
        orig_codes: np.ndarray | None = None,
        mse_opt: bool = True,
        absorption: AbsorptionMode = "bilat-auto",
        seed: int = 42,
        subspace_u: np.ndarray | None = None,
        subspace_v: np.ndarray | None = None,
        stay_alpha: float = 0.01,
        lam_u: float = 40.0,
        lam_v: float = 40.0,
        polish_sweeps: int = 3,
    ) -> tuple[np.ndarray, np.ndarray, CodecAuditResult]:
        _validate_absorption_mode(absorption)
        vals = np.asarray(values, dtype=np.float64)
        orig_hdr = np.ascontiguousarray(orig_headers, dtype=np.uint8)
        if not np.isfinite(vals).all():
            raise CodecError("Q4_K values contain non-finite elements")
        m, k = vals.shape
        n_blocks = (m * k) // 256
        orig_c = np.ascontiguousarray(orig_codes, dtype=np.uint8) if orig_codes is not None else None

        d_old = orig_hdr[:, 0:2].copy().view("<f2").astype(np.float64)
        dmin_old = orig_hdr[:, 2:4].copy().view("<f2").astype(np.float64)
        d_eff_old, m_eff_old = self._decode_headers_fp64(orig_hdr)
        sc_old, mn_old = _unpack_k4_scales_mins(orig_hdr[:, 4:16])

        sub = vals.reshape(n_blocks, 8, 32)
        bmin = sub.min(axis=-1)
        bmax = sub.max(axis=-1)
        lo_ok = bmin >= (-m_eff_old - 0.5 * d_eff_old - 1e-12)
        hi_ok = bmax <= (15.5 * d_eff_old - m_eff_old + 1e-12)
        sub_ov_all = ~(lo_ok & hi_ok)
        ov = np.any(sub_ov_all, axis=-1)

        new_hdr = orig_hdr.copy()
        d_eff_new = d_eff_old.copy()
        m_eff_new = m_eff_old.copy()

        if np.any(ov):
            ov_idx = np.flatnonzero(ov)
            sub_ov = sub[ov_idx]
            sub_mask = sub_ov_all[ov_idx]
            bmin_ov = np.minimum(sub_ov.min(axis=-1), 0.0)
            bmax_ov = np.maximum(sub_ov.max(axis=-1), 0.0)
            raw_d_req = np.maximum((bmax_ov - bmin_ov) / 15.0, d_eff_old[ov_idx])
            raw_m_req = np.maximum(-bmin_ov, m_eff_old[ov_idx])

            d_old_k = np.maximum(d_old[ov_idx], 1e-12)
            dm_old_k = np.maximum(dmin_old[ov_idx], 1e-12)
            sc_need = np.ceil(raw_d_req / d_old_k)
            mn_need = np.ceil(raw_m_req / dm_old_k)
            fits_old = (
                np.all(np.where(sub_mask, sc_need <= 63.0, True), axis=-1)
                & np.all(np.where(sub_mask, mn_need <= 63.0, True), axis=-1)
                & (d_old[ov_idx, 0] > 1e-12)
                & (dmin_old[ov_idx, 0] > 1e-12)
            )
            if np.any(fits_old):
                loc_k = np.flatnonzero(fits_old)
                loc_blk = ov_idx[loc_k]
                m_loc = sub_mask[loc_k]
                sc_u = sc_old[loc_blk].copy()
                mn_u = mn_old[loc_blk].copy()
                sc_prop = np.where(m_loc, np.maximum(sc_u, np.clip(sc_need[loc_k], 0.0, 63.0).astype(np.uint8)), sc_u)
                mn_prop = np.where(m_loc, np.maximum(mn_u, np.clip(mn_need[loc_k], 0.0, 63.0).astype(np.uint8)), mn_u)
                if mse_opt:
                    small = m_loc & (
                        (sc_prop.astype(np.int32) - sc_u.astype(np.int32) <= 1)
                        & (mn_prop.astype(np.int32) - mn_u.astype(np.int32) <= 1)
                    )
                    if np.any(small):
                        bi, si = np.nonzero(small)
                        w32 = sub[loc_blk[bi], si]
                        d0 = d_old[loc_blk[bi], 0:1] * sc_u[bi, si][:, None].astype(np.float64)
                        m0 = dmin_old[loc_blk[bi], 0:1] * mn_u[bi, si][:, None].astype(np.float64)
                        d1 = d_old[loc_blk[bi], 0:1] * sc_prop[bi, si][:, None].astype(np.float64)
                        m1 = dmin_old[loc_blk[bi], 0:1] * mn_prop[bi, si][:, None].astype(np.float64)
                        q0 = np.clip(np.rint((w32 + m0) / np.maximum(d0, 1e-30)), 0.0, 15.0)
                        q1 = np.clip(np.rint((w32 + m1) / np.maximum(d1, 1e-30)), 0.0, 15.0)
                        keep0 = np.sum((w32 - (q0 * d0 - m0)) ** 2, axis=1) <= np.sum((w32 - (q1 * d1 - m1)) ** 2, axis=1)
                        sc_prop[bi[keep0], si[keep0]] = sc_u[bi[keep0], si[keep0]]
                        mn_prop[bi[keep0], si[keep0]] = mn_u[bi[keep0], si[keep0]]
                new_hdr[loc_blk, 4:16] = _pack_k4_scales_mins(sc_prop, mn_prop)
                d_eff_new[loc_blk] = d_old[loc_blk] * sc_prop.astype(np.float64)
                m_eff_new[loc_blk] = dmin_old[loc_blk] * mn_prop.astype(np.float64)

            if np.any(~fits_old):
                ful_k = np.flatnonzero(~fits_old)
                ful_blk = ov_idx[ful_k]
                rd = raw_d_req[ful_k]
                rm = raw_m_req[ful_k]
                max_d = np.maximum(rd.max(axis=-1, keepdims=True), 1e-30)
                max_m = np.maximum(rm.max(axis=-1, keepdims=True), 1e-30)
                d_sup = (max_d / 63.0).astype("<f2")
                d_sup = np.where((d_sup.astype(np.float64) * 63.0) < (max_d - 1e-12), np.nextafter(d_sup, np.float16(np.inf)), d_sup)
                dm_sup = (max_m / 63.0).astype("<f2")
                dm_sup = np.where((dm_sup.astype(np.float64) * 63.0) < (max_m - 1e-12), np.nextafter(dm_sup, np.float16(np.inf)), dm_sup)
                d_f64 = np.maximum(d_sup.astype(np.float64), 1e-12)
                dm_f64 = np.maximum(dm_sup.astype(np.float64), 1e-12)
                sc_6b = np.clip(np.ceil(rd / d_f64), 0.0, 63.0).astype(np.uint8)
                mn_6b = np.clip(np.round(rm / dm_f64), 0.0, 63.0).astype(np.uint8)
                d_ov = d_f64 * sc_6b.astype(np.float64)
                under = d_ov < (d_eff_old[ful_blk] - 1e-12)
                if np.any(under):
                    sc_6b = np.where(under, np.clip(sc_6b.astype(np.int32) + 1, 0, 63).astype(np.uint8), sc_6b)
                    d_ov = d_f64 * sc_6b.astype(np.float64)
                new_hdr[ful_blk, 0:2] = d_sup.view(np.uint8).reshape(-1, 2)
                new_hdr[ful_blk, 2:4] = dm_sup.view(np.uint8).reshape(-1, 2)
                new_hdr[ful_blk, 4:16] = _pack_k4_scales_mins(sc_6b, mn_6b)
                d_eff_new[ful_blk] = d_ov
                m_eff_new[ful_blk] = dm_f64 * mn_6b.astype(np.float64)

        shrunk = int(np.sum(d_eff_new < (d_eff_old - 1e-12)))
        grown = int(np.sum(d_eff_new > (d_eff_old + 1e-12)))
        if shrunk != 0:
            raise CodecError(f"Q4_K preserve-or-grow broken: shrunk_blocks={shrunk}")

        sc_exp = np.repeat(d_eff_new, 32, axis=1).reshape(m, k)
        off_exp = np.repeat(m_eff_new, 32, axis=1).reshape(m, k)
        zero_sc = sc_exp < 1e-30
        q_clip = np.clip(np.where(zero_sc, 0.0, (vals + off_exp) / np.where(zero_sc, 1.0, sc_exp)), 0.0, 15.0)
        svals = np.arange(16, dtype=np.float64)

        mode = absorption
        if mode == "bilat-auto":
            mode = "bilateral" if (subspace_u is not None or subspace_v is not None) else "nearest"

        if mode == "nearest":
            codes_out = np.clip(np.rint(q_clip).astype(np.uint8), 0, 15)
            if orig_c is not None:
                cand_err = np.abs(q_clip - codes_out.astype(np.float64))
                orig_err = np.abs(q_clip - orig_c.astype(np.float64))
                codes_out = np.where(zero_sc | (orig_err <= cand_err + 1e-14), orig_c, codes_out)
        elif mode == "bilateral":
            lo_q = np.floor(q_clip).astype(np.int16)
            hi_q = np.minimum(lo_q + 1, 15).astype(np.int16)
            frac = q_clip - lo_q.astype(np.float64)
            exact_hit = (frac <= 1e-14) | (frac >= (1.0 - 1e-14))
            choose_hi = frac >= 0.5
            idx_near = np.where(choose_hi, hi_q, lo_q).astype(np.int16)
            idx_alt = np.where(exact_hit, idx_near, np.where(choose_hi, lo_q, hi_q)).astype(np.int16)
            idx_out = _joint_bilateral_1ulp_fp64(
                vals, idx_near, idx_alt, sc_exp, off_exp, svals, subspace_u, subspace_v,
                lam_u=lam_u, lam_v=lam_v, sweeps=max(polish_sweeps, 3),
            )
            codes_out = idx_out.astype(np.uint8)
        else:
            lo_q = np.floor(q_clip).astype(np.int16)
            hi_q = np.minimum(lo_q + 1, 15).astype(np.int16)
            prob_hi = q_clip - lo_q.astype(np.float64)
            exact_lo = prob_hi <= 1e-14
            exact_hi = prob_hi >= (1.0 - 1e-14)
            rng = np.random.default_rng(int(seed))
            pick_hi = np.where(exact_lo, False, np.where(exact_hi, True, rng.random(q_clip.shape) < prob_hi))
            idx_sr = np.where(pick_hi, hi_q, lo_q).astype(np.int16)
            if mode == "sr-stay" and subspace_u is not None:
                idx_alt = np.where(exact_lo | exact_hi, idx_sr, np.where(pick_hi, lo_q, hi_q)).astype(np.int16)
                idx_out = _sr_stay_polish_fp64(vals, idx_sr, idx_alt, sc_exp, off_exp, svals, subspace_u, stay_alpha=stay_alpha, sweeps=polish_sweeps)
            else:
                idx_out = idx_sr
            codes_out = idx_out.astype(np.uint8)

        rec = self.decode_fp64(codes_out, new_hdr)
        nonfinite_out = int(np.sum(~np.isfinite(rec)))
        if nonfinite_out != 0:
            raise CodecError(f"Q4_K encoded output contains {nonfinite_out} non-finite elements")
        rel_l2, max_abs = _error_metrics(vals, rec)
        bit_exact = bool(
            orig_c is not None
            and grown == 0
            and shrunk == 0
            and np.array_equal(new_hdr, orig_hdr)
            and np.array_equal(codes_out, orig_c)
        )
        return codes_out, new_hdr, CodecAuditResult(self.name, grown, shrunk, nonfinite_out, rel_l2, max_abs, bit_exact)


class MXFP4Block32Codec:
    """OCP MXFP4 codec: `E2M1` 4-bit weights with `[1, 32]` `UE8M0` scales (17 bytes / 32 weights)."""

    name: str = "mxfp4_e2m1_ue8m0_1x32"

    @staticmethod
    def unpack_ggml_blocks(raw: bytes, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
        m, k = shape
        if k % 32 != 0:
            raise CodecError(f"K={k} must be divisible by 32 for MXFP4")
        n_blocks = (m * k) // 32
        if len(raw) != n_blocks * 17:
            raise CodecError(f"raw MXFP4 length {len(raw)} != expected {n_blocks * 17}")
        b = np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, 17)
        scales = b[:, 0].copy().reshape(m, k // 32)
        qs = b[:, 1:17]
        codes = np.empty((n_blocks, 32), dtype=np.uint8)
        codes[:, 0:16] = qs & 0x0F
        codes[:, 16:32] = qs >> 4
        return codes.reshape(m, k), scales

    @staticmethod
    def pack_ggml_blocks(codes: np.ndarray, scales: np.ndarray) -> bytes:
        c = np.ascontiguousarray(codes, dtype=np.uint8)
        s = np.ascontiguousarray(scales, dtype=np.uint8)
        n_blocks = c.size // 32
        b = np.empty((n_blocks, 17), dtype=np.uint8)
        b[:, 0] = s.reshape(n_blocks)
        c_blk = c.reshape(n_blocks, 32)
        b[:, 1:17] = (c_blk[:, 0:16] & 0x0F) | ((c_blk[:, 16:32] & 0x0F) << 4)
        return b.tobytes()

    def decode_fp64(self, codes: np.ndarray, scales: np.ndarray) -> np.ndarray:
        c = np.ascontiguousarray(codes, dtype=np.uint8)
        s = np.ascontiguousarray(scales, dtype=np.uint8)
        if np.any(s == 255):
            raise CodecError("MXFP4 UE8M0 scale contains NaN byte 255")
        if np.any(c > 15):
            raise CodecError("MXFP4 codes must be in [0, 15]")
        s_f64 = np.exp2(s.astype(np.float64) - float(_UE8M0_BIAS))
        return E2M1_CODEBOOK_FP64[c] * np.repeat(s_f64, 32, axis=1)

    def encode(
        self,
        values: np.ndarray,
        orig_scales: np.ndarray,
        *,
        orig_codes: np.ndarray | None = None,
        mse_opt: bool = True,
        absorption: AbsorptionMode = "bilat-auto",
        seed: int = 42,
        subspace_u: np.ndarray | None = None,
        subspace_v: np.ndarray | None = None,
        lam_u: float = 40.0,
        lam_v: float = 40.0,
        polish_sweeps: int = 3,
    ) -> tuple[np.ndarray, np.ndarray, CodecAuditResult]:
        _validate_absorption_mode(absorption)
        vals = np.asarray(values, dtype=np.float64)
        orig_s = np.ascontiguousarray(orig_scales, dtype=np.uint8)
        orig_c = np.ascontiguousarray(orig_codes, dtype=np.uint8) if orig_codes is not None else None
        if not np.isfinite(vals).all():
            raise CodecError("MXFP4 values contain non-finite elements")
        m, k = vals.shape
        blk = vals.reshape(m, k // 32, 32)
        amax = np.max(np.abs(blk), axis=2)
        zero_mask = amax == 0.0
        safe_amax = np.where(zero_mask, 1.0, amax)
        req_exp = np.ceil(np.log2(safe_amax / _E2M1_MAX)).astype(np.int32)
        req_biased = np.where(zero_mask, np.int32(0), np.maximum(np.int32(0), req_exp + np.int32(_UE8M0_BIAS)))
        if int(req_biased.max()) > 254:
            raise CodecError(f"MXFP4 UE8M0 scale exceeds 254: {int(req_biased.max())}")
        new_scales = np.maximum(orig_s, req_biased.astype(np.uint8))

        if mse_opt:
            step1 = new_scales.astype(np.int32) == (orig_s.astype(np.int32) + 1)
            if np.any(step1):
                im, ib = np.nonzero(step1)
                sub_blk = blk[im, ib]
                s0 = np.exp2(orig_s[im, ib].astype(np.float64) - float(_UE8M0_BIAS))[:, None]
                s1 = s0 * 2.0
                c0 = _nearest_e2m1_codes(np.clip(sub_blk / s0, -_E2M1_MAX, _E2M1_MAX), None)
                c1 = _nearest_e2m1_codes(np.clip(sub_blk / s1, -_E2M1_MAX, _E2M1_MAX), None)
                keep0 = np.sum((sub_blk - E2M1_CODEBOOK_FP64[c0] * s0) ** 2, axis=1) <= np.sum((sub_blk - E2M1_CODEBOOK_FP64[c1] * s1) ** 2, axis=1)
                new_scales[im[keep0], ib[keep0]] = orig_s[im[keep0], ib[keep0]]

        grown = int(np.sum(new_scales > orig_s))
        shrunk = int(np.sum(new_scales < orig_s))
        if shrunk != 0:
            raise CodecError(f"MXFP4 preserve-or-grow broken: shrunk_blocks={shrunk}")

        sc_exp = np.repeat(np.exp2(new_scales.astype(np.float64) - float(_UE8M0_BIAS)), 32, axis=1)
        normed = np.clip(vals / sc_exp, -_E2M1_MAX, _E2M1_MAX)

        mode = absorption
        if mode == "bilat-auto":
            mode = "bilateral" if (subspace_u is not None or subspace_v is not None) else "nearest"

        if mode == "nearest":
            codes_out = _nearest_e2m1_codes(normed, orig_c)
        elif mode == "bilateral":
            flat = normed.reshape(-1)
            n_lut = len(_E2M1_SORTED_VALUES)
            pos = np.searchsorted(_E2M1_SORTED_VALUES, flat, side="right")
            lo = np.clip(pos - 1, 0, n_lut - 1)
            hi = np.clip(pos, 0, n_lut - 1)
            lo_e = np.abs(flat - _E2M1_SORTED_VALUES[lo])
            hi_e = np.abs(flat - _E2M1_SORTED_VALUES[hi])
            exact_hit = np.minimum(lo_e, hi_e) <= 1e-14
            choose_hi = hi_e < lo_e
            idx_near = np.where(choose_hi, hi, lo).reshape(m, k).astype(np.int16)
            idx_alt = np.where(exact_hit, np.where(choose_hi, hi, lo), np.where(choose_hi, lo, hi)).reshape(m, k).astype(np.int16)
            idx_out = _joint_bilateral_1ulp_fp64(
                vals, idx_near, idx_alt, sc_exp, np.zeros_like(sc_exp), _E2M1_SORTED_VALUES,
                subspace_u, subspace_v, lam_u=lam_u, lam_v=lam_v, sweeps=max(polish_sweeps, 3),
            )
            codes_out = _E2M1_UNIQUE_CODES[idx_out].copy()
            if orig_c is not None:
                codes_out = np.where(np.abs(E2M1_CODEBOOK_FP64[codes_out] - E2M1_CODEBOOK_FP64[orig_c]) <= 1e-15, orig_c, codes_out)
        else:
            flat = normed.reshape(-1)
            n_lut = len(_E2M1_SORTED_VALUES)
            pos = np.searchsorted(_E2M1_SORTED_VALUES, flat, side="right")
            lo = np.clip(pos - 1, 0, n_lut - 1)
            hi = np.clip(pos, 0, n_lut - 1)
            v_lo = _E2M1_SORTED_VALUES[lo]
            span = _E2M1_SORTED_VALUES[hi] - v_lo
            prob_hi = np.where(span > 1e-15, np.clip((flat - v_lo) / np.maximum(span, 1e-15), 0.0, 1.0), 0.0)
            exact_lo = prob_hi <= 1e-14
            exact_hi = prob_hi >= (1.0 - 1e-14)
            rng = np.random.default_rng(int(seed))
            pick_hi = np.where(exact_lo, False, np.where(exact_hi, True, rng.random(flat.shape) < prob_hi))
            idx_sr = np.where(pick_hi, hi, lo).reshape(m, k).astype(np.int16)
            codes_out = _E2M1_UNIQUE_CODES[idx_sr].copy()
            if orig_c is not None:
                codes_out = np.where(np.abs(E2M1_CODEBOOK_FP64[codes_out] - E2M1_CODEBOOK_FP64[orig_c]) <= 1e-15, orig_c, codes_out)

        rec = self.decode_fp64(codes_out, new_scales)
        nonfinite_out = int(np.sum(~np.isfinite(rec)))
        rel_l2, max_abs = _error_metrics(vals, rec)
        bit_exact = bool(
            orig_c is not None and grown == 0 and shrunk == 0
            and np.array_equal(new_scales, orig_s) and np.array_equal(codes_out, orig_c)
        )
        return codes_out, new_scales, CodecAuditResult(self.name, grown, shrunk, nonfinite_out, rel_l2, max_abs, bit_exact)


class GGUFQ6KCodec:
    """Law N5 native `Q6_K` super-block codec (210 bytes / 256 weights, 16 signed int8 sub-scales + FP16 d).

    Guarantees `shrunk_blocks == 0`, `nonfinite == 0`, exact bit-identity when unchanged,
    and full support for `Q4_K_M` models whose `ffn_down` writers mix `Q4_K` and `Q6_K`.
    """

    name = "gguf_q6_k"
    block_size = 256
    block_bytes = 210

    def unpack_ggml_blocks(self, raw: bytes, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        m, k = shape
        if k % 256 != 0:
            raise CodecError(f"Q6_K requires k % 256 == 0, got {k}")
        n_blocks = (m * k) // 256
        if len(raw) != n_blocks * 210:
            raise CodecError(f"Q6_K byte length mismatch: expected {n_blocks * 210}, got {len(raw)}")
        b = np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, 210)
        ql = b[:, 0:128]
        qh = b[:, 128:192]
        sc = b[:, 192:208].view(np.int8).copy()
        d = b[:, 208:210].copy().view("<f2").reshape(n_blocks)
        qs = np.empty((n_blocks, 256), dtype=np.int16)
        for half in range(2):
            ql_h = ql[:, half * 64 : (half + 1) * 64]
            qh_h = qh[:, half * 32 : (half + 1) * 32]
            base = half * 128
            qs[:, base + 0 : base + 32] = ((ql_h[:, 0:32] & 0x0F) | (((qh_h >> 0) & 3) << 4)).astype(np.int16) - 32
            qs[:, base + 32 : base + 64] = ((ql_h[:, 32:64] & 0x0F) | (((qh_h >> 2) & 3) << 4)).astype(np.int16) - 32
            qs[:, base + 64 : base + 96] = ((ql_h[:, 0:32] >> 4) | (((qh_h >> 4) & 3) << 4)).astype(np.int16) - 32
            qs[:, base + 96 : base + 128] = ((ql_h[:, 32:64] >> 4) | (((qh_h >> 6) & 3) << 4)).astype(np.int16) - 32
        return qs.reshape(m, k), sc.reshape(m, k // 16), d.reshape(m, k // 256)

    def pack_ggml_blocks(self, qs: np.ndarray, sc: np.ndarray, d: np.ndarray) -> bytes:
        m, k = qs.shape
        n_blocks = (m * k) // 256
        u = np.clip(qs.reshape(n_blocks, 256) + 32, 0, 63).astype(np.uint8)
        ql = np.zeros((n_blocks, 128), dtype=np.uint8)
        qh = np.zeros((n_blocks, 64), dtype=np.uint8)
        for half in range(2):
            base = half * 128
            u1 = u[:, base + 0 : base + 32]
            u2 = u[:, base + 32 : base + 64]
            u3 = u[:, base + 64 : base + 96]
            u4 = u[:, base + 96 : base + 128]
            ql[:, half * 64 : half * 64 + 32] = (u1 & 0x0F) | ((u3 & 0x0F) << 4)
            ql[:, half * 64 + 32 : (half + 1) * 64] = (u2 & 0x0F) | ((u4 & 0x0F) << 4)
            qh[:, half * 32 : (half + 1) * 32] = (
                ((u1 >> 4) & 3) | (((u2 >> 4) & 3) << 2) | (((u3 >> 4) & 3) << 4) | (((u4 >> 4) & 3) << 6)
            )
        out = np.empty((n_blocks, 210), dtype=np.uint8)
        out[:, 0:128] = ql
        out[:, 128:192] = qh
        out[:, 192:208] = sc.reshape(n_blocks, 16).astype(np.int8).view(np.uint8)
        out[:, 208:210] = np.ascontiguousarray(d.reshape(n_blocks), dtype="<f2").view(np.uint8).reshape(n_blocks, 2)
        return out.tobytes()

    def decode_fp64(self, qs: np.ndarray, sc: np.ndarray, d: np.ndarray) -> np.ndarray:
        m, k = qs.shape
        n_blocks = (m * k) // 256
        q_sub = qs.reshape(n_blocks, 16, 16).astype(np.float64)
        sc_f = sc.reshape(n_blocks, 16, 1).astype(np.float64)
        d_f = d.reshape(n_blocks, 1, 1).astype(np.float64)
        return (d_f * sc_f * q_sub).reshape(m, k)

    def encode(
        self,
        w_target: np.ndarray,
        orig_sc: np.ndarray,
        orig_d: np.ndarray,
        *,
        orig_qs: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, CodecAuditResult]:
        vals = np.asarray(w_target, dtype=np.float64)
        m, k = vals.shape
        n_blocks = (m * k) // 256
        v_sub = vals.reshape(n_blocks, 16, 16)
        sc_new = orig_sc.reshape(n_blocks, 16).astype(np.int16).copy()
        d_new = orig_d.reshape(n_blocks).astype(np.float64).copy()
        d_orig_abs = np.abs(d_new).copy()
        sc_orig_abs = np.abs(sc_new).copy()

        # Preserve-or-grow sub-block scales (exact asymmetric [-32, +31] signed 6-bit bounds)
        eff0 = d_new[:, None, None] * sc_new.astype(np.float64)[:, :, None]
        safe_eff0 = np.where(np.abs(eff0) > 1e-15, eff0, 1.0)
        q0 = np.where(np.abs(eff0) > 1e-15, v_sub / safe_eff0, np.where(np.abs(v_sub) > 1e-12, 100.0, 0.0))
        need_grow = np.any((q0 > 31.5 + 1e-9) | (q0 < -32.5 - 1e-9), axis=2)
        if np.any(need_grow):
            max_sub = np.max(np.abs(v_sub), axis=2)  # [n_blocks, 16]
            d_abs = np.maximum(np.abs(d_new[:, None]), 1e-12)
            req_sc = np.ceil(max_sub / (31.0 * d_abs)).astype(np.int32)
            overflow_blk = np.any(need_grow & (req_sc > 127), axis=1)
            if np.any(overflow_blk):
                blk_max = np.max(max_sub[overflow_blk], axis=1)
                req_d = blk_max / (31.0 * 127.0)
                sign_d = np.where(d_new[overflow_blk] < 0, -1.0, 1.0)
                d_new[overflow_blk] = sign_d * np.maximum(np.abs(d_new[overflow_blk]), req_d * 1.01)
                d_abs = np.maximum(np.abs(d_new[:, None]), 1e-12)
                req_sc = np.ceil(max_sub / (31.0 * d_abs)).astype(np.int32)
            req_sc = np.clip(req_sc, 1, 127)
            sc_sign = np.where(sc_new < 0, -1, 1)
            sc_abs_new = np.maximum(sc_orig_abs, np.where(need_grow, req_sc, sc_orig_abs))
            sc_new = (sc_sign * sc_abs_new).astype(np.int16)

        d_f16 = np.ascontiguousarray(d_new, dtype="<f2")
        sc_i8 = np.clip(sc_new, -128, 127).astype(np.int8)
        eff = d_f16.astype(np.float64)[:, None, None] * sc_i8.astype(np.float64)[:, :, None]
        safe_eff = np.where(np.abs(eff) > 1e-15, eff, 1.0)
        q_float = np.where(np.abs(eff) > 1e-15, v_sub / safe_eff, 0.0)
        qs_new = np.clip(np.rint(q_float), -32, 31).astype(np.int16).reshape(m, k)
        if orig_qs is not None:
            # Preserve exact orig_qs on zero-scale blocks
            zero_eff = np.broadcast_to(np.abs(eff) <= 1e-15, (n_blocks, 16, 16)).reshape(m, k)
            qs_new = np.where(zero_eff, orig_qs, qs_new)
        sc_out = sc_i8.reshape(m, k // 16)
        d_out = d_f16.reshape(m, k // 256)

        grown = int(np.sum((np.abs(sc_i8.astype(np.int16)) > sc_orig_abs)) + np.sum(np.abs(d_f16.astype(np.float64)) > d_orig_abs + 1e-15))
        shrunk = int(np.sum((np.abs(sc_i8.astype(np.int16)) < sc_orig_abs)) + np.sum(np.abs(d_f16.astype(np.float64)) < d_orig_abs - 1e-15))
        rec = self.decode_fp64(qs_new, sc_out, d_out)
        nonfinite = int(np.sum(~np.isfinite(rec)))
        rel_l2, max_abs = _error_metrics(vals, rec)
        bit_exact = bool(
            orig_qs is not None and grown == 0 and shrunk == 0
            and np.array_equal(qs_new, orig_qs) and np.array_equal(sc_out, orig_sc) and np.array_equal(d_out, orig_d)
        )
        return qs_new, sc_out, d_out, CodecAuditResult(self.name, grown, shrunk, nonfinite, rel_l2, max_abs, bit_exact)


class GGUFQ5KCodec:
    """Native 5-bit GGML `Q5_K` super-block codec (176 bytes / 256 weights = 8x32 affine 5-bit).

    Preserve-or-grow scale invariant (`shrunk == 0`), exact `alpha=0` bit-identity, and
    Joint Bilateral 1-ULP + B26 Hessian-weighted lattice absorption.
    """

    name: str = "gguf_q5_k_affine_256x32"

    @staticmethod
    def unpack_ggml_blocks(raw: bytes, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
        m, k = shape
        if k % 256 != 0:
            raise CodecError(f"K={k} must be divisible by 256 for Q5_K")
        n_blocks = (m * k) // 256
        if len(raw) != n_blocks * 176:
            raise CodecError(f"raw Q5_K length {len(raw)} != expected {n_blocks * 176}")
        b = np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, 176)
        headers = b[:, 0:16].copy()
        qh = b[:, 16:48]
        qs = b[:, 48:176]
        codes = np.empty((n_blocks, 256), dtype=np.uint8)
        for g in range(4):
            q = qs[:, g * 32 : (g + 1) * 32]
            hi1 = np.where((qh & (1 << (2 * g))) != 0, 16, 0).astype(np.uint8)
            hi2 = np.where((qh & (1 << (2 * g + 1))) != 0, 16, 0).astype(np.uint8)
            codes[:, g * 64 : g * 64 + 32] = (q & 0x0F) | hi1
            codes[:, g * 64 + 32 : (g + 1) * 64] = (q >> 4) | hi2
        return codes.reshape(m, k), headers

    @staticmethod
    def pack_ggml_blocks(codes: np.ndarray, headers: np.ndarray) -> bytes:
        c = np.ascontiguousarray(codes, dtype=np.uint8)
        h = np.ascontiguousarray(headers, dtype=np.uint8)
        if np.any(c > 31):
            raise CodecError(f"Q5_K codes must be in [0, 31], got max={int(c.max())}")
        n_blocks = c.size // 256
        b = np.empty((n_blocks, 176), dtype=np.uint8)
        b[:, 0:16] = h
        c_blk = c.reshape(n_blocks, 256)
        qh = np.zeros((n_blocks, 32), dtype=np.uint8)
        qs = b[:, 48:176]
        for g in range(4):
            c1 = c_blk[:, g * 64 : g * 64 + 32]
            c2 = c_blk[:, g * 64 + 32 : (g + 1) * 64]
            qs[:, g * 32 : (g + 1) * 32] = (c1 & 0x0F) | ((c2 & 0x0F) << 4)
            qh |= np.where((c1 & 16) != 0, np.uint8(1 << (2 * g)), np.uint8(0))
            qh |= np.where((c2 & 16) != 0, np.uint8(1 << (2 * g + 1)), np.uint8(0))
        b[:, 16:48] = qh
        return b.tobytes()

    @staticmethod
    def _decode_headers_fp64(headers_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return GGUFQ4KCodec._decode_headers_fp64(headers_u8)

    def decode_fp64(self, codes: np.ndarray, headers: np.ndarray) -> np.ndarray:
        c = np.ascontiguousarray(codes, dtype=np.uint8)
        h = np.ascontiguousarray(headers, dtype=np.uint8)
        m, k = c.shape
        d_eff, m_eff = self._decode_headers_fp64(h)
        sc_exp = np.repeat(d_eff, 32, axis=1).reshape(m, k)
        off_exp = np.repeat(m_eff, 32, axis=1).reshape(m, k)
        return c.astype(np.float64) * sc_exp - off_exp

    def encode(
        self,
        values: np.ndarray,
        orig_headers: np.ndarray,
        *,
        orig_codes: np.ndarray | None = None,
        absorption: AbsorptionMode = "bilat-auto",
        seed: int = 42,
        subspace_u: np.ndarray | None = None,
        subspace_v: np.ndarray | None = None,
        lam_u: float = 40.0,
        lam_v: float = 40.0,
        polish_sweeps: int = 3,
    ) -> tuple[np.ndarray, np.ndarray, CodecAuditResult]:
        _validate_absorption_mode(absorption)
        vals = np.asarray(values, dtype=np.float64)
        orig_hdr = np.ascontiguousarray(orig_headers, dtype=np.uint8)
        if not np.isfinite(vals).all():
            raise CodecError("Q5_K values contain non-finite elements")
        m, k = vals.shape
        n_blocks = (m * k) // 256
        orig_c = np.ascontiguousarray(orig_codes, dtype=np.uint8) if orig_codes is not None else None

        d_old = orig_hdr[:, 0:2].copy().view("<f2").astype(np.float64)
        dmin_old = orig_hdr[:, 2:4].copy().view("<f2").astype(np.float64)
        d_eff_old, m_eff_old = self._decode_headers_fp64(orig_hdr)
        sc_old, mn_old = _unpack_k4_scales_mins(orig_hdr[:, 4:16])

        sub = vals.reshape(n_blocks, 8, 32)
        bmin = sub.min(axis=-1)
        bmax = sub.max(axis=-1)
        lo_ok = bmin >= (-m_eff_old - 0.5 * d_eff_old - 1e-12)
        hi_ok = bmax <= (31.5 * d_eff_old - m_eff_old + 1e-12)
        sub_ov_all = ~(lo_ok & hi_ok)
        ov = np.any(sub_ov_all, axis=-1)

        new_hdr = orig_hdr.copy()
        d_eff_new = d_eff_old.copy()
        m_eff_new = m_eff_old.copy()

        if np.any(ov):
            ov_idx = np.flatnonzero(ov)
            sub_ov = sub[ov_idx]
            sub_mask = sub_ov_all[ov_idx]
            bmin_ov = np.minimum(sub_ov.min(axis=-1), 0.0)
            bmax_ov = np.maximum(sub_ov.max(axis=-1), 0.0)
            raw_d_req = np.maximum((bmax_ov - bmin_ov) / 31.0, d_eff_old[ov_idx])
            raw_m_req = np.maximum(-bmin_ov, m_eff_old[ov_idx])

            d_old_k = np.maximum(d_old[ov_idx], 1e-12)
            dm_old_k = np.maximum(dmin_old[ov_idx], 1e-12)
            sc_need = np.ceil(raw_d_req / d_old_k)
            mn_need = np.ceil(raw_m_req / dm_old_k)
            fits_old = (
                np.all(np.where(sub_mask, sc_need <= 63.0, True), axis=-1)
                & np.all(np.where(sub_mask, mn_need <= 63.0, True), axis=-1)
                & (d_old[ov_idx, 0] > 1e-12)
                & (dmin_old[ov_idx, 0] > 1e-12)
            )
            if np.any(fits_old):
                loc_k = np.flatnonzero(fits_old)
                loc_blk = ov_idx[loc_k]
                m_loc = sub_mask[loc_k]
                sc_prop = np.where(m_loc, np.maximum(sc_old[loc_blk], np.clip(sc_need[loc_k], 0.0, 63.0).astype(np.uint8)), sc_old[loc_blk])
                mn_prop = np.where(m_loc, np.maximum(mn_old[loc_blk], np.clip(mn_need[loc_k], 0.0, 63.0).astype(np.uint8)), mn_old[loc_blk])
                new_hdr[loc_blk, 4:16] = _pack_k4_scales_mins(sc_prop, mn_prop)
                d_eff_new[loc_blk] = d_old[loc_blk] * sc_prop.astype(np.float64)
                m_eff_new[loc_blk] = dmin_old[loc_blk] * mn_prop.astype(np.float64)
            if np.any(~fits_old):
                ful_k = np.flatnonzero(~fits_old)
                ful_blk = ov_idx[ful_k]
                rd, rm = raw_d_req[ful_k], raw_m_req[ful_k]
                max_d = np.maximum(rd.max(axis=-1, keepdims=True), 1e-30)
                max_m = np.maximum(rm.max(axis=-1, keepdims=True), 1e-30)
                d_sup = (max_d / 63.0).astype("<f2")
                d_sup = np.where((d_sup.astype(np.float64) * 63.0) < (max_d - 1e-12), np.nextafter(d_sup, np.float16(np.inf)), d_sup)
                dm_sup = (max_m / 63.0).astype("<f2")
                dm_sup = np.where((dm_sup.astype(np.float64) * 63.0) < (max_m - 1e-12), np.nextafter(dm_sup, np.float16(np.inf)), dm_sup)
                d_f64 = np.maximum(d_sup.astype(np.float64), 1e-12)
                dm_f64 = np.maximum(dm_sup.astype(np.float64), 1e-12)
                sc_6b = np.clip(np.ceil(rd / d_f64), 0.0, 63.0).astype(np.uint8)
                mn_6b = np.clip(np.round(rm / dm_f64), 0.0, 63.0).astype(np.uint8)
                d_ov = d_f64 * sc_6b.astype(np.float64)
                under = d_ov < (d_eff_old[ful_blk] - 1e-12)
                if np.any(under):
                    sc_6b = np.where(under, np.clip(sc_6b.astype(np.int32) + 1, 0, 63).astype(np.uint8), sc_6b)
                    d_ov = d_f64 * sc_6b.astype(np.float64)
                new_hdr[ful_blk, 0:2] = d_sup.view(np.uint8).reshape(-1, 2)
                new_hdr[ful_blk, 2:4] = dm_sup.view(np.uint8).reshape(-1, 2)
                new_hdr[ful_blk, 4:16] = _pack_k4_scales_mins(sc_6b, mn_6b)
                d_eff_new[ful_blk] = d_ov
                m_eff_new[ful_blk] = dm_f64 * mn_6b.astype(np.float64)

        shrunk = int(np.sum(d_eff_new < (d_eff_old - 1e-12)))
        grown = int(np.sum(d_eff_new > (d_eff_old + 1e-12)))
        if shrunk != 0:
            raise CodecError(f"Q5_K preserve-or-grow broken: shrunk_blocks={shrunk}")

        sc_exp = np.repeat(d_eff_new, 32, axis=1).reshape(m, k)
        off_exp = np.repeat(m_eff_new, 32, axis=1).reshape(m, k)
        zero_sc = sc_exp < 1e-30
        q_clip = np.clip(np.where(zero_sc, 0.0, (vals + off_exp) / np.where(zero_sc, 1.0, sc_exp)), 0.0, 31.0)
        svals = np.arange(32, dtype=np.float64)

        mode = absorption
        if mode == "bilat-auto":
            mode = "bilateral" if (subspace_u is not None or subspace_v is not None) else "nearest"

        if mode == "bilateral":
            lo_q = np.floor(q_clip).astype(np.int16)
            hi_q = np.minimum(lo_q + 1, 31).astype(np.int16)
            frac = q_clip - lo_q.astype(np.float64)
            exact_hit = (frac <= 1e-14) | (frac >= (1.0 - 1e-14))
            choose_hi = frac >= 0.5
            idx_near = np.where(choose_hi, hi_q, lo_q).astype(np.int16)
            idx_alt = np.where(exact_hit, idx_near, np.where(choose_hi, lo_q, hi_q)).astype(np.int16)
            codes_out = _joint_bilateral_1ulp_fp64(
                vals, idx_near, idx_alt, sc_exp, off_exp, svals, subspace_u, subspace_v,
                lam_u=lam_u, lam_v=lam_v, sweeps=max(polish_sweeps, 3),
            ).astype(np.uint8)
        else:
            codes_out = np.clip(np.rint(q_clip).astype(np.uint8), 0, 31)
            if orig_c is not None:
                cand_err = np.abs(q_clip - codes_out.astype(np.float64))
                orig_err = np.abs(q_clip - orig_c.astype(np.float64))
                codes_out = np.where(zero_sc | (orig_err <= cand_err + 1e-14), orig_c, codes_out)

        rec = self.decode_fp64(codes_out, new_hdr)
        nonfinite_out = int(np.sum(~np.isfinite(rec)))
        if nonfinite_out != 0:
            raise CodecError(f"Q5_K encoded output contains {nonfinite_out} non-finite elements")
        rel_l2, max_abs = _error_metrics(vals, rec)
        bit_exact = bool(
            orig_c is not None and grown == 0 and shrunk == 0
            and np.array_equal(new_hdr, orig_hdr) and np.array_equal(codes_out, orig_c)
        )
        return codes_out, new_hdr, CodecAuditResult(self.name, grown, shrunk, nonfinite_out, rel_l2, max_abs, bit_exact)


def build_b26_hessian_weighted_basis(
    v_hw: np.ndarray,
    ev: np.ndarray,
    trace_hb: float,
    *,
    max_cols: int = 24,
) -> np.ndarray:
    """B26: Construct exact Fisher-weighted input lattice basis `V_b26 = V_hw diag(sqrt(e_k / tr))`.

    Feeding `V_b26` as `subspace_v` into Joint Bilateral 1-ULP minimizes the EXACT quadratic
    benign-highway quantization KL `(W_q - W_target) H_b (W_q - W_target)^T` (Babai lattice
    curvature diffusion) instead of weighting all benign directions uniformly!
    """
    v64 = np.asarray(v_hw, dtype=np.float64)
    e64 = np.maximum(np.asarray(ev, dtype=np.float64).ravel(), 0.0)
    k = min(int(max_cols), v64.shape[1], e64.size)
    if k <= 0:
        return np.empty((v64.shape[0], 0), dtype=np.float64)
    w = np.sqrt(e64[:k] / max(float(trace_hb), 1e-12))
    # Normalize spectral scale so lam_v remains calibrated across models
    w_norm = w / max(float(np.max(w)), 1e-12)
    return v64[:, :k] * w_norm[None, :]


def encode_gguf_tensor_bytes(
    type_name: str,
    new_arr: np.ndarray,
    orig_raw: bytes,
    *,
    absorption: AbsorptionMode = "bilat-auto",
    subspace_u: np.ndarray | None = None,
    subspace_v: np.ndarray | None = None,
    alpha: float = 1.0,
    seed: int = 42,
) -> tuple[bytes, CodecAuditResult]:
    """Unified Law N5 GGUF byte encoder with exact `alpha=0` bit-identity and zero-shrink guarantee."""
    if float(alpha) == 0.0:
        return orig_raw, CodecAuditResult(f"{type_name}:alpha0_passthru", 0, 0, 0, 0.0, 0.0, True)

    arr64 = np.asarray(new_arr, dtype=np.float64)
    shape = (int(arr64.shape[0]), int(arr64.shape[1])) if arr64.ndim == 2 else (1, int(arr64.size))

    if type_name == "Q8_0":
        codec = GGUFQ80Codec()
        orig_qs, orig_sc = codec.unpack_ggml_blocks(orig_raw, shape)
        qs, sc, audit = codec.encode(
            arr64.reshape(shape), orig_sc, orig_qs=orig_qs,
            absorption=absorption, subspace_u=subspace_u, subspace_v=subspace_v,
        )
        return codec.pack_ggml_blocks(qs, sc), audit

    if type_name == "Q4_K":
        codec4 = GGUFQ4KCodec()
        orig_c, orig_h = codec4.unpack_ggml_blocks(orig_raw, shape)
        codes, hdrs, audit = codec4.encode(
            arr64.reshape(shape), orig_h, orig_codes=orig_c,
            absorption=absorption, seed=seed, subspace_u=subspace_u, subspace_v=subspace_v,
        )
        return codec4.pack_ggml_blocks(codes, hdrs), audit

    if type_name == "Q5_K":
        codec5 = GGUFQ5KCodec()
        orig_c, orig_h = codec5.unpack_ggml_blocks(orig_raw, shape)
        codes, hdrs, audit = codec5.encode(
            arr64.reshape(shape), orig_h, orig_codes=orig_c,
            absorption=absorption, seed=seed, subspace_u=subspace_u, subspace_v=subspace_v,
        )
        return codec5.pack_ggml_blocks(codes, hdrs), audit

    if type_name == "Q6_K":
        codec6 = GGUFQ6KCodec()
        orig_q, orig_s, orig_d = codec6.unpack_ggml_blocks(orig_raw, shape)
        qs, sc, d, audit = codec6.encode(arr64.reshape(shape), orig_s, orig_d, orig_qs=orig_q)
        return codec6.pack_ggml_blocks(qs, sc, d), audit

    if type_name == "MXFP4":
        codecm = MXFP4Block32Codec()
        orig_c, orig_s = codecm.unpack_ggml_blocks(orig_raw, shape)
        codes, sc, audit = codecm.encode(
            arr64.reshape(shape), orig_s, orig_codes=orig_c,
            absorption=absorption, seed=seed, subspace_u=subspace_u, subspace_v=subspace_v,
        )
        return codecm.pack_ggml_blocks(codes, sc), audit

    if type_name == "BF16":
        raw_new = encode_bf16_bytes(arr64)
        bit_exact = raw_new == orig_raw
        return raw_new, CodecAuditResult("bf16", 0, 0, 0, 0.0, 0.0, bit_exact)

    if type_name == "F16":
        raw_new = encode_f16_bytes(arr64)
        return raw_new, CodecAuditResult("f16", 0, 0, 0, 0.0, 0.0, raw_new == orig_raw)

    if type_name == "F32":
        raw_new = encode_f32_bytes(arr64)
        return raw_new, CodecAuditResult("f32", 0, 0, 0, 0.0, 0.0, raw_new == orig_raw)

    raise CodecError(f"Unsupported writable GGUF dtype {type_name!r}")


# =====================================================================
# Zero-Pickle Reversible `.namtar.diff` Format (`NAMTARDIFF01`)
# =====================================================================


def create_namtar_diff(
    diff_path: str | Path,
    entries: list[dict[str, Any]],
    *,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write a zero-pickle, zlib-compressed XOR `.namtar.diff` rollback/replay artifact.

    Each entry requires: `tensor`, `shard_name`, `absolute_offset`, `orig_raw`, `new_raw`.
    Because XOR is self-inverse (`orig ^ new ^ new == orig`), a single compact file both
    applies AND bit-identically rolls back any Gear 4 cut!
    """
    payload_blobs: list[bytes] = []
    manifest_entries: list[dict[str, Any]] = []
    cursor = 0

    for item in entries:
        orig_raw: bytes = item["orig_raw"]
        new_raw: bytes = item["new_raw"]
        if len(orig_raw) != len(new_raw):
            raise CodecError(f"Length mismatch for {item['tensor']}: {len(orig_raw)} vs {len(new_raw)}")
        a = np.frombuffer(orig_raw, dtype=np.uint8)
        b = np.frombuffer(new_raw, dtype=np.uint8)
        xor_bytes = np.bitwise_xor(a, b).tobytes()
        comp = zlib.compress(xor_bytes, level=6)
        manifest_entries.append({
            "tensor": str(item["tensor"]),
            "shard_name": str(item["shard_name"]),
            "absolute_offset": int(item["absolute_offset"]),
            "nbytes": len(orig_raw),
            "compressed_offset": cursor,
            "compressed_len": len(comp),
            "orig_sha256": hashlib.sha256(orig_raw).hexdigest(),
            "new_sha256": hashlib.sha256(new_raw).hexdigest(),
        })
        payload_blobs.append(comp)
        cursor += len(comp)

    header = {
        "schema": "namtar.diff.v1",
        "metadata": metadata or {},
        "entries": manifest_entries,
    }
    hdr_bytes = json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8")
    p = Path(diff_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("wb") as f:
        f.write(NAMTAR_DIFF_MAGIC)
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for blob in payload_blobs:
            f.write(blob)

    total_raw = sum(e["nbytes"] for e in manifest_entries)
    total_comp = sum(e["compressed_len"] for e in manifest_entries)
    return {
        "diff_path": str(p),
        "tensor_count": len(manifest_entries),
        "raw_bytes": total_raw,
        "compressed_bytes": total_comp,
        "diff_sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
    }


def _read_namtar_diff(diff_path: str | Path) -> tuple[dict[str, Any], bytes]:
    raw = Path(diff_path).read_bytes()
    if not raw.startswith(NAMTAR_DIFF_MAGIC):
        raise CodecError(f"Invalid .namtar.diff magic header in {diff_path}")
    hdr_len = struct.unpack("<Q", raw[len(NAMTAR_DIFF_MAGIC) : len(NAMTAR_DIFF_MAGIC) + 8])[0]
    hdr_start = len(NAMTAR_DIFF_MAGIC) + 8
    hdr = json.loads(raw[hdr_start : hdr_start + hdr_len].decode("utf-8"))
    return hdr, raw[hdr_start + hdr_len :]


def verify_namtar_diff(diff_path: str | Path) -> dict[str, Any]:
    hdr, blob = _read_namtar_diff(diff_path)
    entries = hdr.get("entries", [])
    for e in entries:
        c = blob[e["compressed_offset"] : e["compressed_offset"] + e["compressed_len"]]
        x = zlib.decompress(c)
        if len(x) != e["nbytes"]:
            raise CodecError(f"Corrupt diff entry for {e['tensor']}")
    return {
        "valid": True,
        "schema": hdr.get("schema"),
        "tensor_count": len(entries),
        "metadata": hdr.get("metadata", {}),
    }


def _apply_xor_diff(diff_path: str | Path, target_dir: str | Path, *, reverse: bool) -> dict[str, Any]:
    hdr, blob = _read_namtar_diff(diff_path)
    tdir = Path(target_dir)
    entries = hdr.get("entries", [])
    by_shard: dict[str, list[dict[str, Any]]] = {}
    for e in entries:
        by_shard.setdefault(e["shard_name"], []).append(e)

    verified = 0
    for sname, elist in by_shard.items():
        spath = tdir / sname
        if not spath.exists():
            raise FileNotFoundError(f"Target shard not found: {spath}")
        with spath.open("r+b") as f:
            for e in elist:
                f.seek(e["absolute_offset"])
                cur = f.read(e["nbytes"])
                cur_sha = hashlib.sha256(cur).hexdigest()
                expected_before = e["new_sha256"] if reverse else e["orig_sha256"]
                expected_after = e["orig_sha256"] if reverse else e["new_sha256"]
                if cur_sha != expected_before:
                    raise CodecError(
                        f"SHA-256 pre-check failed for {e['tensor']} in {sname}: "
                        f"got {cur_sha[:16]}, expected {expected_before[:16]}"
                    )
                comp = blob[e["compressed_offset"] : e["compressed_offset"] + e["compressed_len"]]
                xor_arr = np.frombuffer(zlib.decompress(comp), dtype=np.uint8)
                cur_arr = np.frombuffer(cur, dtype=np.uint8)
                updated = np.bitwise_xor(cur_arr, xor_arr).tobytes()
                if hashlib.sha256(updated).hexdigest() != expected_after:
                    raise CodecError(f"SHA-256 post-check failed for {e['tensor']}")
                f.seek(e["absolute_offset"])
                f.write(updated)
                verified += 1
            f.flush()

    return {
        "mode": "rollback" if reverse else "apply",
        "tensors_verified": verified,
        "bit_exact": True,
    }


def apply_namtar_diff(diff_path: str | Path, target_dir: str | Path) -> dict[str, Any]:
    """Apply a verified `.namtar.diff` forward onto a pristine GGUF directory."""
    return _apply_xor_diff(diff_path, target_dir, reverse=False)


def rollback_namtar_diff(diff_path: str | Path, target_dir: str | Path) -> dict[str, Any]:
    """Bit-identically roll back a `.namtar.diff` cut back to original bytes."""
    return _apply_xor_diff(diff_path, target_dir, reverse=True)
