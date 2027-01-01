"""Mechanistic Forensic X-Ray for GGUF Weight Deltas & Subspace Leakage Splits.

Combines Tensor-XRay operator decomposition, BBP random-matrix spike detection,
v7 Rank-1 vs. quantization re-injection protected-leakage splitting, and pure-NumPy
Logit Lens direction decoding.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from namtar.recon.gguf_io import GGUFIndex, open_gguf_index
from namtar.recon.spectral_shield import svd_spectrum_fp64


def decompose_surgery_operator(
    w_base: np.ndarray,
    w_mod: np.ndarray,
    *,
    top_k: int = 8,
    rank_tol_ratio: float = 1e-3,
) -> dict[str, Any]:
    """Exact FP64 spectral decomposition of a weight surgery delta `Delta W = W_mod - W_base`."""
    b = np.asarray(w_base, dtype=np.float64)
    m = np.asarray(w_mod, dtype=np.float64)
    if b.shape != m.shape:
        raise ValueError(f"Shape mismatch: {b.shape} vs {m.shape}")
    delta = m - b
    spec = svd_spectrum_fp64(delta, top_k=top_k)
    base_frob = float(np.linalg.norm(b))
    delta_frob = spec.frob_norm
    rel_frob_pct = 100.0 * delta_frob / max(base_frob, 1e-30)
    abs_max = float(np.max(np.abs(delta))) if delta.size else 0.0
    changed_frac = float(np.mean(np.abs(delta) > 1e-12)) if delta.size else 0.0

    # Effective numerical rank above `rank_tol_ratio * sigma_1`
    s1 = spec.spectral_norm
    svals = spec.top_svals
    eff_rank_top = sum(1 for sv in svals if s1 > 1e-15 and sv >= rank_tol_ratio * s1)

    return {
        "shape": list(b.shape),
        "base_frob": round(base_frob, 6),
        "delta_frob": round(delta_frob, 6),
        "rel_frob_pct": round(rel_frob_pct, 5),
        "spectral_norm": round(spec.spectral_norm, 6),
        "abs_max": round(abs_max, 6),
        "changed_frac": round(changed_frac, 6),
        "participation_ratio": round(spec.participation_ratio, 4),
        "shannon_eff_rank": round(spec.shannon_eff_rank, 4),
        "top1_energy_frac": round(spec.top1_energy_frac, 6),
        "top4_energy_frac": round(spec.top4_energy_frac, 6),
        "k50": spec.k50,
        "k90": spec.k90,
        "k95": spec.k95,
        "effective_rank_probe": int(eff_rank_top),
        "top_svals": spec.top_svals,
    }


def compute_bbp_spike_metrics(delta_w: np.ndarray) -> dict[str, Any]:
    """Baik-Ben Arous-Peche (BBP) spike SNR vs. Marchenko-Pastur bulk edge on `Delta W`.

    Separates coherent surgical rank-k cuts (`bbp_snr >> 1.0`, `top1_energy_frac > 0.30`)
    from isotropic quantization or fine-tune noise (`bbp_snr ~ 1.0`).
    """
    d = np.asarray(delta_w, dtype=np.float64)
    if d.ndim != 2 or d.size == 0:
        return {"bbp_snr": 0.0, "mp_upper_edge": 0.0, "is_low_rank_cut": False}
    m, n = d.shape
    gram = (d @ d.T) if m <= n else (d.T @ d)
    evals = np.maximum(np.linalg.eigvalsh(gram)[::-1], 0.0)
    if len(evals) < 4 or evals[0] <= 1e-30:
        return {"bbp_snr": 0.0, "mp_upper_edge": 0.0, "is_low_rank_cut": False}

    # Robust bulk variance estimate from median eigenvalue of the lower half of the spectrum
    bulk_slice = evals[max(1, len(evals) // 4) :]
    med_ev = float(np.median(bulk_slice))
    gamma = float(min(m, n)) / float(max(m, n))
    # Approximate MP upper edge scaling relative to median bulk eigenvalue
    mp_edge = max(med_ev * ((1.0 + math.sqrt(gamma)) ** 2), 1e-30)
    bbp_snr = float(math.sqrt(evals[0] / mp_edge))
    total_e = float(np.sum(evals))
    top1_frac = float(evals[0] / max(total_e, 1e-30))
    return {
        "bbp_snr": round(bbp_snr, 4),
        "mp_upper_edge_sigma": round(math.sqrt(mp_edge), 6),
        "top_sigma": round(math.sqrt(evals[0]), 6),
        "top1_energy_frac": round(top1_frac, 6),
        "is_low_rank_cut": bool(bbp_snr >= 2.5 and top1_frac >= 0.25),
    }


def fingerprint_merge_and_sparsity(w_base: np.ndarray, w_mod: np.ndarray) -> dict[str, Any]:
    """Classify edit signature: clean low-rank surgical cut vs. DARE/TIES sparse merge vs. dense fine-tune."""
    b = np.asarray(w_base, dtype=np.float64)
    m = np.asarray(w_mod, dtype=np.float64)
    diff = m - b
    n = diff.size
    if n == 0:
        return {"classification": "empty", "zero_frac": 1.0, "kurtosis": 0.0}
    abs_d = np.abs(diff)
    zero_frac = float(np.mean(abs_d <= 1e-12))
    std = float(np.std(diff))
    if std <= 1e-15:
        return {"classification": "bit_identical", "zero_frac": 1.0, "kurtosis": 0.0}
    mean_d = float(np.mean(diff))
    z = (diff - mean_d) / std
    kurt = float(np.mean(z ** 4))
    bbp = compute_bbp_spike_metrics(diff)
    if zero_frac > 0.999999:
        cls = "bit_identical"
    elif bbp["is_low_rank_cut"]:
        cls = "surgical_low_rank_cut"
    elif zero_frac > 0.50:
        cls = "sparse_ties_or_dare_merge"
    elif kurt > 8.0:
        cls = "heavy_tailed_selective_edit"
    else:
        cls = "dense_finetune_or_requant"
    return {
        "classification": cls,
        "zero_frac": round(zero_frac, 6),
        "kurtosis": round(kurt, 4),
        "bbp_snr": bbp["bbp_snr"],
    }


def audit_weight_delta_subspaces(
    w_base: np.ndarray,
    w_mod: np.ndarray,
    *,
    q_target: np.ndarray | None = None,
    q_prot: np.ndarray | None = None,
) -> dict[str, Any]:
    """Forensic v7 subspace audit splitting total delta into coherent Rank-1 cut vs. quantization re-injection.

    For `Delta W = W_mod - W_base`:
      - `total_prot_leak` = ||Q_prot^T Delta W||_F / ||Delta W||_F
      - `rank1_prot_leak` = ||Q_prot^T (u_1 s_1 v_1^T)||_F / ||Delta W||_F
      - `quant_reinjection_leak` = ||Q_prot^T (Delta W - P_target Delta W)||_F / ||Delta W||_F
    When `W_mod` is quantized cleanly after FP64 projection, `rank1_prot_leak < 1e-12` while
    any residual `total_prot_leak` is cleanly attributed to discrete grid re-injection!
    """
    b = np.asarray(w_base, dtype=np.float64)
    m = np.asarray(w_mod, dtype=np.float64)
    delta = m - b
    dfrob = float(np.linalg.norm(delta))
    out: dict[str, Any] = {
        "delta_frob": round(dfrob, 6),
        "total_prot_leak": 0.0,
        "rank1_prot_leak": 0.0,
        "quant_reinjection_leak": 0.0,
        "target_energy_frac": 0.0,
        "target_signed_retention": 1.0,
    }
    if dfrob <= 1e-15:
        return out

    # Dominant rank-1 component via power / exact thin SVD on smaller dim
    u_s, s_s, vt_s = np.linalg.svd(delta, full_matrices=False)
    r1_mat = (u_s[:, :1] * s_s[:1]) @ vt_s[:1, :]
    out["top1_energy_frac"] = round(float((s_s[0] ** 2) / max(dfrob * dfrob, 1e-30)), 6)

    qt: np.ndarray | None = None
    if q_target is not None and np.asarray(q_target).size > 0:
        qt = np.asarray(q_target, dtype=np.float64)
        if qt.ndim == 1:
            qt = qt[:, None]
        proj_t = qt @ (qt.T @ delta)
        out["target_energy_frac"] = round(float((np.linalg.norm(proj_t) ** 2) / (dfrob * dfrob)), 6)
        q0 = qt[:, 0]
        p0 = q0 @ b
        p1 = q0 @ m
        denom = float(np.dot(p0, p0))
        out["target_signed_retention"] = round(float(np.dot(p1, p0) / denom) if denom > 1e-30 else 1.0, 6)

    if q_prot is not None and np.asarray(q_prot).size > 0:
        qp = np.asarray(q_prot, dtype=np.float64)
        if qp.ndim == 1:
            qp = qp[:, None]
        total_leak = float(np.linalg.norm(qp.T @ delta) / dfrob)
        r1_leak = float(np.linalg.norm(qp.T @ r1_mat) / dfrob)
        if qt is not None:
            resid = delta - qt @ (qt.T @ delta)
        else:
            resid = delta - r1_mat
        quant_leak = float(np.linalg.norm(qp.T @ resid) / dfrob)
        out["total_prot_leak"] = float(f"{total_leak:.4e}")
        out["rank1_prot_leak"] = float(f"{r1_leak:.4e}")
        out["quant_reinjection_leak"] = float(f"{quant_leak:.4e}")

    return out


def decode_directions_logit_lens(
    directions: np.ndarray,
    output_weight: np.ndarray,
    vocab_tokens: list[str],
    *,
    top_k: int = 10,
) -> list[dict[str, Any]]:
    """Project residual-space directions `[r, d_model]` through `output.weight [vocab, d_model]`."""
    dirs = np.asarray(directions, dtype=np.float64)
    if dirs.ndim == 1:
        dirs = dirs[None, :]
    w_out = np.asarray(output_weight, dtype=np.float32)
    results: list[dict[str, Any]] = []
    for idx in range(dirs.shape[0]):
        v = dirs[idx].astype(np.float32)
        n = float(np.linalg.norm(v))
        if n > 1e-12:
            v = v / n
        logits = w_out @ v  # [vocab]
        pos_ids = np.argpartition(logits, -top_k)[-top_k:]
        pos_ids = pos_ids[np.argsort(logits[pos_ids])[::-1]]
        neg_ids = np.argpartition(logits, top_k)[:top_k]
        neg_ids = neg_ids[np.argsort(logits[neg_ids])]

        def _fmt(ids: np.ndarray) -> list[dict[str, Any]]:
            items: list[dict[str, Any]] = []
            for tid in ids:
                t = int(tid)
                tok = vocab_tokens[t] if t < len(vocab_tokens) else f"<id:{t}>"
                items.append({"id": t, "token": tok, "score": round(float(logits[t]), 4)})
            return items

        results.append({
            "direction_index": idx,
            "top_positive": _fmt(pos_ids),
            "top_negative": _fmt(neg_ids),
        })
    return results


def diff_gguf_forensic(
    base_spec: str,
    mod_spec: str,
    *,
    tensor_filter: str = "",
    max_tensors: int = 32,
    q_target: np.ndarray | None = None,
    q_prot: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compare two GGUF models (local or multi-shard) with full operator SVD, BBP, and leak split."""
    idx_b: GGUFIndex = open_gguf_index(base_spec, load_vocab=False)
    idx_m: GGUFIndex = open_gguf_index(mod_spec, load_vocab=False)
    shared = sorted(set(idx_b.tensors.keys()) & set(idx_m.tensors.keys()))
    if tensor_filter:
        shared = [t for t in shared if tensor_filter in t]

    per_tensor: list[dict[str, Any]] = []
    identical_count = 0
    modified_count = 0
    inspected = 0

    for name in shared:
        if inspected >= max_tensors:
            break
        tb = idx_b.tensors[name]
        tm = idx_m.tensors[name]
        if tb.dims != tm.dims or len(tb.dims) != 2:
            continue
        inspected += 1
        # Fast raw byte skip if bit-identical
        raw_b = idx_b.read_tensor_raw(name)
        raw_m = idx_m.read_tensor_raw(name)
        if raw_b == raw_m:
            identical_count += 1
            continue
        modified_count += 1
        wb, _ = idx_b.decode_tensor(name)
        wm, _ = idx_m.decode_tensor(name)
        op = decompose_surgery_operator(wb, wm, top_k=6)
        fp = fingerprint_merge_and_sparsity(wb, wm)
        sub = audit_weight_delta_subspaces(
            wb,
            wm,
            q_target=q_target if (q_target is not None and q_target.shape[0] == wb.shape[0]) else None,
            q_prot=q_prot if (q_prot is not None and q_prot.shape[0] == wb.shape[0]) else None,
        )
        per_tensor.append({
            "tensor": name,
            "base_type": tb.type_name,
            "mod_type": tm.type_name,
            "operator": op,
            "fingerprint": fp,
            "subspace_audit": sub,
        })

    return {
        "base": idx_b.source.label,
        "modified": idx_m.source.label,
        "shared_2d_inspected": inspected,
        "identical_tensors": identical_count,
        "modified_tensors": modified_count,
        "tensors": per_tensor,
    }
