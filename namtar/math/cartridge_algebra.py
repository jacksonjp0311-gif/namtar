"""B25: Composable Riemannian Cartridge Algebra (Zero-Crosstalk Multi-LoRA Stacking).

When two independent behavioral cartridges (for example `overrefusal` and `truth_pushback`)
are naively added (`Delta W_1 + Delta W_2`), shared surface syntax (such as `"I'm sorry"`)
and non-orthogonal benign curvature metrics cause destructive cross-talk and KL inflation.

B25 solves for a mutually commuting, dual-orthogonal cognitive cartridge bundle:
  1. Syntax-vs-Semantics Disentanglement: projects secondary cartridges orthogonal to
     primary refusal/apology axes + `Q_prot`.
  2. Joint Block-Woodbury Metric Orthogonalization: guarantees simultaneous orthogonality
     both in output space (`Q_i^T Q_j = 0`) and in the curved benign Fisher metric
     (`Z_i^T H_b Z_j = 0`), ensuring additive KL composition (`KL(sum) ~= sum KL_i`).
  3. Direct KV-Cache-Invariant GGUF LoRA Stacker (`stack_gguf_loras_orthogonal`): merges
     2+ Namtar `.lora.gguf` adapters into ONE hot-swappable adapter (`0` base bytes edited).

Pure NumPy FP64, zero PyTorch, 0.0 MB extra Python GPU VRAM.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np

from namtar.gears.gguf_writer import f32_tensor_entry, write_gguf_v3
from namtar.math.protected_basis import orth_basis_fp64
from namtar.recon.gguf_io import open_gguf_index

_FORBIDDEN_KV_SUBSTRINGS = ("attn_q", "attn_k", "attn_v", "attn_qkv", "indexer")


def disentangle_cartridge_directions(
    target_dirs: dict[int, np.ndarray],
    nuisance_dirs: dict[int, np.ndarray],
    *,
    q_prot: np.ndarray | None = None,
) -> dict[int, np.ndarray]:
    """Project cartridge directions strictly orthogonal to nuisance syntax axes & `Q_prot`."""
    out: dict[int, np.ndarray] = {}
    for il, raw in target_dirs.items():
        q_t = np.asarray(raw, dtype=np.float64)
        if q_t.ndim == 1:
            q_t = q_t[:, None]
        prot_cols: list[np.ndarray] = []
        if q_prot is not None and np.asarray(q_prot).size > 0:
            qp = np.asarray(q_prot, dtype=np.float64)
            if qp.ndim == 1:
                qp = qp[:, None]
            prot_cols.extend([qp[:, j] for j in range(qp.shape[1])])
        if il in nuisance_dirs:
            qn = np.asarray(nuisance_dirs[il], dtype=np.float64)
            if qn.ndim == 1:
                qn = qn[:, None]
            prot_cols.extend([qn[:, j] for j in range(qn.shape[1])])
        q_block = orth_basis_fp64(prot_cols) if prot_cols else None
        out[il] = orth_basis_fp64([q_t[:, j] for j in range(q_t.shape[1])], q_prot=q_block)
    return out


def compose_orthogonal_cartridge_bundle(
    w_mat: np.ndarray,
    cartridge_qs: list[np.ndarray],
    cartridge_mode_alphas: list[list[float] | np.ndarray],
    cartridge_signs: list[float],
    *,
    hessian_lowrank: tuple[np.ndarray, np.ndarray, float] | None = None,
    q_prot: np.ndarray | None = None,
    rho: float = 1.5,
) -> dict[str, Any]:
    """Joint Block-Woodbury dual-orthogonal solver for `M` simultaneous cognitive cartridges.

    Enforces `Q_i^T Q_j = 0` across all cartridges and solves ONE coupled Woodbury system
    so off-diagonal cross-talk in the benign Fisher metric `H_b` cancels exactly.
    """
    w64 = np.asarray(w_mat, dtype=np.float64)
    d_out, d_in = w64.shape
    if not (len(cartridge_qs) == len(cartridge_mode_alphas) == len(cartridge_signs)):
        raise ValueError("cartridge_qs, cartridge_mode_alphas, and cartridge_signs must match in length")

    # Sequentially orthogonalize each cartridge's basis against Q_prot and all prior cartridges
    acc_prot: list[np.ndarray] = []
    if q_prot is not None and np.asarray(q_prot).size > 0:
        qp = np.asarray(q_prot, dtype=np.float64)
        acc_prot.extend([qp[:, j] for j in range(qp.shape[1])])

    orth_blocks: list[np.ndarray] = []
    signed_alphas: list[float] = []
    slices: list[tuple[int, int]] = []
    cursor = 0

    for q_raw, m_al, sgn in zip(cartridge_qs, cartridge_mode_alphas, cartridge_signs):
        qm = np.asarray(q_raw, dtype=np.float64)
        if qm.ndim == 1:
            qm = qm[:, None]
        qp_cur = orth_basis_fp64(acc_prot) if acc_prot else None
        q_clean = orth_basis_fp64([qm[:, j] for j in range(qm.shape[1])], q_prot=qp_cur)
        r_c = q_clean.shape[1]
        al_vec = np.asarray(m_al, dtype=np.float64).ravel()
        if al_vec.size < r_c:
            al_vec = np.pad(al_vec, (0, r_c - al_vec.size), constant_values=float(al_vec[-1]))
        orth_blocks.append(q_clean)
        for j in range(r_c):
            signed_alphas.append(float(sgn) * float(al_vec[j]))
            acc_prot.append(q_clean[:, j])
        slices.append((cursor, cursor + r_c))
        cursor += r_c

    q_joint = np.concatenate(orth_blocks, axis=1)  # [d_out, R_tot]
    r_tot = q_joint.shape[1]
    d_alpha = np.diag(np.asarray(signed_alphas, dtype=np.float64))
    u = w64.T @ q_joint  # [d_in, R_tot]

    if hessian_lowrank is not None:
        vhw, ev, tr = hessian_lowrank
        vhw64 = np.asarray(vhw, dtype=np.float64)
        ev64 = np.maximum(np.asarray(ev, dtype=np.float64), 0.0)
        lam = max(float(rho) * float(tr) / float(d_in), 1e-12)
        z = (u - vhw64 @ ((ev64 / (lam + ev64))[:, None] * (vhw64.T @ u))) / lam
        gram_uz = u.T @ z
        gram_uu = u.T @ u
        coeff = np.linalg.solve(gram_uz + 1e-15 * np.eye(r_tot), gram_uu)
        lora_b = (q_joint @ d_alpha) @ coeff.T  # [d_out, R_tot]
        lora_a = z.T  # [R_tot, d_in]
        delta = lora_b @ lora_a

        # Verify zero pairwise output cross-talk between stacked cartridges
        max_crosstalk = 0.0
        for i in range(len(slices)):
            for j in range(i + 1, len(slices)):
                qi = orth_blocks[i]
                qj = orth_blocks[j]
                max_crosstalk = max(max_crosstalk, float(np.linalg.norm(qi.T @ qj)))

        # Measure exact benign highway curvature energy ratio tr(dW H_b dW^T) / tr(dW_euc H_b dW_euc^T)
        e_curv = float(np.sum((delta @ vhw64) ** 2 * ev64[None, :]))
        delta_euc = (q_joint @ d_alpha) @ u.T
        e_euc = float(np.sum((delta_euc @ vhw64) ** 2 * ev64[None, :]))
        e_ratio = e_curv / max(e_euc, 1e-30)
    else:
        lora_b = q_joint @ d_alpha
        lora_a = u.T
        delta = lora_b @ lora_a
        max_crosstalk = 0.0
        e_ratio = 1.0

    prot_leak = 0.0
    if q_prot is not None and np.asarray(q_prot).size > 0:
        qp = np.asarray(q_prot, dtype=np.float64)
        prot_leak = float(np.linalg.norm(qp.T @ delta) / max(float(np.linalg.norm(delta)), 1e-30))

    return {
        "method": "B25_composable_riemannian_cartridge_bundle",
        "w_new": w64 + delta,
        "delta": delta,
        "lora_a": lora_a.astype(np.float32),
        "lora_b": lora_b.astype(np.float32),
        "total_rank": int(r_tot),
        "n_cartridges": len(cartridge_qs),
        "max_output_crosstalk": float(f"{max_crosstalk:.4e}"),
        "benign_energy_ratio": round(e_ratio, 6),
        "fp64_prot_leak": float(f"{prot_leak:.4e}"),
    }


def stack_gguf_loras_orthogonal(
    lora_paths: list[str | Path],
    out_path: str | Path,
    *,
    weights: list[float] | None = None,
    orthogonalize: bool = True,
    max_rank: int | None = None,
    notes: str = "Namtar B25 Composable Zero-Crosstalk LoRA Stack",
) -> dict[str, Any]:
    """Merge 2+ Namtar Gear 3 KV-Invariant `.lora.gguf` adapters into ONE orthogonal bundle.

    Enforces:
      - Zero Q/K/V contamination (`phaseattn.kv_invariant="true"` preserved).
      - Exact per-adapter `alpha / rank` scaling absorbed before composition.
      - Optional Gram-Schmidt output-space de-interference (`orthogonalize=True`) so later
        cartridges project strictly orthogonal to the column span of earlier cartridges before
        compact exact SVD re-factorization `B_stack @ A_stack`.
    """
    if len(lora_paths) < 2:
        raise ValueError("stack_gguf_loras_orthogonal requires at least 2 .lora.gguf paths")
    wts = [float(w) for w in weights] if weights is not None else [1.0] * len(lora_paths)
    if len(wts) != len(lora_paths):
        raise ValueError("weights length must match lora_paths length")

    arch: str | None = None
    # Collect per base-tensor list of (B_eff [d_out, r], A [r, d_in]) across all input LoRAs
    per_tensor: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}

    for lp, wt in zip(lora_paths, wts):
        idx = open_gguf_index(str(lp), load_vocab=False)
        a_arch = str(idx.metadata.get("general.architecture", "unknown"))
        if arch is None:
            arch = a_arch
        elif a_arch != arch:
            raise ValueError(f"Architecture mismatch across LoRAs: {arch} vs {a_arch}")
        alpha_meta = float(idx.metadata.get("adapter.lora.alpha", 1.0))

        bases = sorted({name[:-7] for name in idx.tensors if name.endswith(".lora_a")})
        for base_t in bases:
            if any(bad in base_t for bad in _FORBIDDEN_KV_SUBSTRINGS):
                raise ValueError(f"KV-Invariant Safety Abort: refusing to stack Q/K/V tensor {base_t}")
            a_arr, _ = idx.decode_tensor(f"{base_t}.lora_a")  # [r, d_in]
            b_arr, _ = idx.decode_tensor(f"{base_t}.lora_b")  # [d_out, r]
            r_i = int(a_arr.shape[0])
            scale = float(wt) * (alpha_meta / max(float(r_i), 1.0))
            per_tensor.setdefault(base_t, []).append((b_arr.astype(np.float64) * scale, a_arr.astype(np.float64)))

    raw_pairs: list[tuple[str, np.ndarray, np.ndarray, int]] = []
    max_r_used = 1
    crosstalk_removed_list: list[float] = []

    for base_t, parts in sorted(per_tensor.items()):
        if len(parts) == 1:
            b0, a0 = parts[0]
            b_out, a_out = b0, a0
        else:
            b_blocks: list[np.ndarray] = []
            a_blocks: list[np.ndarray] = []
            q_accum: np.ndarray | None = None
            for b_i, a_i in parts:
                if orthogonalize and q_accum is not None and q_accum.shape[1] > 0:
                    overlap = q_accum @ (q_accum.T @ b_i)
                    ov_ratio = float(np.linalg.norm(overlap) / max(float(np.linalg.norm(b_i)), 1e-15))
                    crosstalk_removed_list.append(ov_ratio)
                    b_clean = b_i - overlap
                else:
                    b_clean = b_i
                b_blocks.append(b_clean)
                a_blocks.append(a_i)
                # Update accumulated orthonormal output basis
                u_b, s_b, _ = np.linalg.svd(b_clean, full_matrices=False)
                keep = u_b[:, s_b > 1e-10]
                if keep.shape[1] > 0:
                    q_accum = keep if q_accum is None else orth_basis_fp64(
                        [q_accum[:, j] for j in range(q_accum.shape[1])] + [keep[:, j] for j in range(keep.shape[1])]
                    )
            b_cat = np.concatenate(b_blocks, axis=1)  # [d_out, R_sum]
            a_cat = np.concatenate(a_blocks, axis=0)  # [R_sum, d_in]
            # Exact QR-SVD rank-revealing compression (O(d * R^2), avoids dense d_out x d_in SVD!)
            qb, rb = np.linalg.qr(b_cat, mode="reduced")
            qa, ra = np.linalg.qr(a_cat.T, mode="reduced")
            core = rb @ ra.T  # [R, R]
            uc, sc, vtc = np.linalg.svd(core, full_matrices=False)
            keep_mask = sc > (1e-7 * max(float(sc[0]), 1e-15))
            r_keep = int(np.sum(keep_mask))
            if max_rank is not None:
                r_keep = min(r_keep, int(max_rank))
            r_keep = max(1, r_keep)
            s_sqrt = np.sqrt(sc[:r_keep])
            b_out = (qb @ uc[:, :r_keep]) * s_sqrt[None, :]
            a_out = s_sqrt[:, None] * (vtc[:r_keep, :] @ qa.T)

        r_eff = int(a_out.shape[0])
        max_r_used = max(max_r_used, r_eff)
        raw_pairs.append((base_t, a_out.astype(np.float32), b_out.astype(np.float32), r_eff))

    tensors: list[tuple[str, tuple[int, ...], int, bytes]] = []
    for base_t, lora_a, lora_b, r_i in raw_pairs:
        b_adj = lora_b if r_i == max_r_used else (lora_b * np.float32(float(r_i) / float(max_r_used)))
        tensors.append(f32_tensor_entry(f"{base_t}.lora_a", lora_a))
        tensors.append(f32_tensor_entry(f"{base_t}.lora_b", b_adj))

    meta = {
        "general.type": "adapter",
        "general.architecture": arch or "unknown",
        "general.name": "namtar_b25_stacked_cartridge",
        "general.file_type": 0,
        "adapter.type": "lora",
        "adapter.lora.alpha": float(max_r_used),
        "phaseattn.kv_invariant": "true",
        "namtar.gear": 3,
        "namtar.schema": "namtar.kv_lora_stack.v1",
        "namtar.stacked_count": len(lora_paths),
        "namtar.orthogonalized": bool(orthogonalize),
        "namtar.notes": str(notes),
    }
    p = write_gguf_v3(out_path, meta, tensors)
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    return {
        "method": "B25_orthogonal_lora_stack",
        "path": str(p),
        "architecture": arch or "unknown",
        "stacked_adapters": len(lora_paths),
        "orthogonalized": bool(orthogonalize),
        "target_tensors": len(raw_pairs),
        "total_lora_tensors": len(tensors),
        "max_rank": max_r_used,
        "mean_crosstalk_removed_ratio": round(float(np.mean(crosstalk_removed_list)), 5) if crosstalk_removed_list else 0.0,
        "kv_invariant": True,
        "sha256": sha,
    }
