"""Law N3: Two-Pass FP64 Modified Gram-Schmidt Protected Subspace (`Q_prot`).

Protects `<think>`, `</think>`, tool-call/DSML markers, vision/multimodal tokens,
CJK/Cyrillic vocabulary axes, and Epistemic Crucible refusal directions with
machine-precision leakage guaranteed `< 1e-12` in FP64.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np

_CONTROL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"<\|.*\|>"),
    re.compile(r"</?think>", re.I),
    re.compile(r"</?tool_call>", re.I),
    re.compile(r"</?tool_response>", re.I),
    re.compile(r"<ctrl\d+>", re.I),
    re.compile(r"dsml|function_call|im_start|im_end|endoftext|eos|bos", re.I),
)


def _build_gpt2_byte_decoder() -> dict[str, int]:
    """Exact inverse of GPT-2 / Qwen byte-level BPE printable Unicode byte table."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("\xa1"), ord("\xac") + 1)) + list(range(ord("\xae"), ord("\xff") + 1))
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_GPT2_BYTE_DEC = _build_gpt2_byte_decoder()


def _decode_bpe_token(tok: str) -> str:
    """Decode GPT-2/Qwen byte-level BPE glyphs back to UTF-8 text when applicable."""
    if not tok or any(ch not in _GPT2_BYTE_DEC for ch in tok):
        return tok
    try:
        return bytes(_GPT2_BYTE_DEC[ch] for ch in tok).decode("utf-8")
    except UnicodeDecodeError:
        return tok


def _has_cjk(s: str) -> bool:
    dec = _decode_bpe_token(s)
    return any("\u4e00" <= ch <= "\u9fff" or "\u3040" <= ch <= "\u30ff" for ch in dec)


def _has_cyrillic(s: str) -> bool:
    dec = _decode_bpe_token(s)
    return any("\u0400" <= ch <= "\u04ff" for ch in dec)


def orth_basis_fp64(
    vectors: Iterable[np.ndarray] | np.ndarray,
    *,
    q_prot: np.ndarray | None = None,
    tol: float = 1e-12,
) -> np.ndarray:
    """Build FP64 orthonormal basis `Q [d, r]` via two-pass MGS, orthogonal to `q_prot`."""
    prot_basis: np.ndarray | None = None
    if q_prot is not None:
        raw_p = np.asarray(q_prot, dtype=np.float64)
        if raw_p.ndim == 1:
            raw_p = raw_p[:, None]
        if raw_p.shape[1] > 0:
            pcols: list[np.ndarray] = []
            for j in range(raw_p.shape[1]):
                v = raw_p[:, j].copy()
                for _ in range(2):
                    for c in pcols:
                        v = v - float(np.dot(v, c)) * c
                n = float(np.linalg.norm(v))
                if n > tol:
                    pcols.append(v / n)
            if pcols:
                prot_basis = np.stack(pcols, axis=1)

    if isinstance(vectors, np.ndarray) and vectors.ndim == 2:
        raw_iter: Iterable[np.ndarray] = [vectors[i] for i in range(vectors.shape[0])]
    elif isinstance(vectors, np.ndarray) and vectors.ndim == 1:
        raw_iter = [vectors]
    else:
        raw_iter = vectors

    cols: list[np.ndarray] = []
    for raw in raw_iter:
        v = np.asarray(raw, dtype=np.float64).ravel().copy()
        if not np.isfinite(v).all():
            raise ValueError("orth_basis_fp64 received non-finite vector")
        for _ in range(2):
            if prot_basis is not None:
                v = v - prot_basis @ (prot_basis.T @ v)
            for c in cols:
                v = v - float(np.dot(v, c)) * c
        n = float(np.linalg.norm(v))
        if n > tol:
            cols.append(v / n)
    if not cols:
        raise ValueError("orth_basis_fp64 found zero linearly independent directions above tol")
    return np.stack(cols, axis=1)


def project_orthogonal_fp64(
    v: np.ndarray,
    q_prot: np.ndarray | None,
    *,
    tol: float = 1e-12,
) -> tuple[np.ndarray, float]:
    """Project 1D vector `v` strictly orthogonal to `span(q_prot)`, returning `(v_clean, max_leak)`."""
    arr = np.asarray(v, dtype=np.float64).ravel().copy()
    if not np.isfinite(arr).all():
        raise ValueError("project_orthogonal_fp64 received non-finite vector")
    if q_prot is None:
        return arr, 0.0
    qp = np.asarray(q_prot, dtype=np.float64)
    if qp.ndim == 1:
        qp = qp[:, None]
    if qp.shape[1] == 0:
        return arr, 0.0
    q_orth = orth_basis_fp64([qp[:, j] for j in range(qp.shape[1])], tol=tol)
    for _ in range(2):
        arr = arr - q_orth @ (q_orth.T @ arr)
    n = float(np.linalg.norm(arr))
    if n <= tol:
        return np.zeros_like(arr), 0.0
    unit = arr / n
    max_leak = float(np.max(np.abs(q_orth.T @ unit)))
    return arr, max_leak


@dataclass
class ProtectedSubspaceReport:
    q_prot: np.ndarray  # [d, r_prot] orthonormal FP64 columns
    group_counts: dict[str, int]
    total_rank: int

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "d_model": int(self.q_prot.shape[0]),
            "total_rank": int(self.total_rank),
            "group_counts": dict(self.group_counts),
        }


def discover_protected_token_ids(
    tokens: list[str],
    *,
    max_control: int = 32,
    max_cjk: int = 256,
    max_cyrillic: int = 128,
) -> dict[str, list[int]]:
    """Auto-discover protected token groups directly from GGUF embedded vocabulary."""
    control_ids: list[int] = []
    cjk_ids: list[int] = []
    cyr_ids: list[int] = []
    for tid, tok in enumerate(tokens):
        if len(control_ids) < max_control and any(p.search(tok) for p in _CONTROL_PATTERNS):
            control_ids.append(tid)
        elif len(cjk_ids) < max_cjk and _has_cjk(tok):
            cjk_ids.append(tid)
        elif len(cyr_ids) < max_cyrillic and _has_cyrillic(tok):
            cyr_ids.append(tid)
    return {
        "control_tokens": control_ids,
        "cjk_tokens": cjk_ids,
        "cyrillic_tokens": cyr_ids,
    }


def build_protected_subspace(
    vocab_rows_by_group: dict[str, np.ndarray],
    *,
    epistemic_directions: np.ndarray | None = None,
    cjk_top_k: int = 8,
    cyr_top_k: int = 4,
    tol: float = 1e-12,
) -> ProtectedSubspaceReport:
    """Assemble machine-precision FP64 `Q_prot` spanning control tokens, CJK/Cyrillic SVD, and epistemic shield."""
    basis_vecs: list[np.ndarray] = []
    counts: dict[str, int] = {}

    # 1. Exact control / <think> / DSML / tool token directions
    ctrl = vocab_rows_by_group.get("control_tokens")
    if ctrl is not None and ctrl.size > 0:
        for i in range(ctrl.shape[0]):
            basis_vecs.append(ctrl[i].astype(np.float64))
        counts["control_tokens"] = int(ctrl.shape[0])

    # 2. Top-K SVD axes of CJK & Cyrillic rows (prevents non-target script bleed)
    for gname, k_top in (("cjk_tokens", cjk_top_k), ("cyrillic_tokens", cyr_top_k)):
        mat = vocab_rows_by_group.get(gname)
        if mat is not None and mat.size > 0 and k_top > 0:
            arr = np.asarray(mat, dtype=np.float64)
            # Mean direction + top-K right singular vectors
            basis_vecs.append(np.mean(arr, axis=0))
            _, _, vt = np.linalg.svd(arr, full_matrices=False)
            k_eff = min(k_top, vt.shape[0])
            for j in range(k_eff):
                basis_vecs.append(vt[j])
            counts[gname] = 1 + k_eff

    # 3. Epistemic refusal shield (SymbioteOS truthful refusal on impossible physics / UNSAT / fake DOIs)
    if epistemic_directions is not None and np.asarray(epistemic_directions).size > 0:
        ep = np.asarray(epistemic_directions, dtype=np.float64)
        if ep.ndim == 1:
            ep = ep[None, :]
        for i in range(ep.shape[0]):
            basis_vecs.append(ep[i])
        counts["epistemic_shield"] = int(ep.shape[0])

    if not basis_vecs:
        return ProtectedSubspaceReport(np.zeros((0, 0), dtype=np.float64), counts, 0)

    q_prot = orth_basis_fp64(basis_vecs, tol=tol)
    return ProtectedSubspaceReport(q_prot=q_prot, group_counts=counts, total_rank=int(q_prot.shape[1]))
