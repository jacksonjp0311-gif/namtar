"""Gear 3: KV-Cache-Invariant GGUF LoRA Adapter Exporter.

Because a rank-r Curvature-Weighted DWM update has exact low-rank factorization:
    Delta W = -alpha * Q (U^T U)(U^T Z)^{-1} Z^T = B @ A
    B = -alpha * Q (U^T U)(U^T Z)^{-1}   [d_out, r]
    A = Z^T                              [r, d_in]
it exports directly as a lossless, hot-swappable GGUF LoRA adapter (`adapter.type="lora"`,
`phaseattn.kv_invariant="true"`) that NEVER touches `attn_q`, `attn_k`, or `attn_v`,
preserving existing KV caches across hot swaps!
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np

from namtar.gears.gguf_writer import f32_tensor_entry, write_gguf_v3
from namtar.math.curvature_dwm import _solve_damped_cholesky
from namtar.math.protected_basis import orth_basis_fp64
from namtar.recon.arch_contract import ArchContract, inspect_arch_contract
from namtar.recon.gguf_io import GGUFIndex, open_gguf_index

_FORBIDDEN_KV_SUBSTRINGS = ("attn_q", "attn_k", "attn_v", "attn_qkv", "indexer")


def factor_dwm_to_lora_ab(
    w: np.ndarray,
    q: np.ndarray,
    h_b: np.ndarray | None = None,
    *,
    alpha: float = 1.0,
    mode_alphas: np.ndarray | list[float] | None = None,
    hessian_lowrank: tuple[np.ndarray, np.ndarray, float] | None = None,
    rho: float = 10.0,
    sign: float = -1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return exact `(lora_a [r, d_in], lora_b [d_out, r])` such that `lora_b @ lora_a == Delta W`."""
    w64 = np.asarray(w, dtype=np.float64)
    q64 = np.asarray(q, dtype=np.float64)
    if q64.ndim == 1:
        q64 = q64[:, None]
    r = q64.shape[1]
    alphas_vec = np.asarray(mode_alphas, dtype=np.float64).ravel() if mode_alphas is not None else np.full(r, float(alpha), dtype=np.float64)
    if float(np.max(np.abs(alphas_vec))) == 0.0:
        return np.zeros((r, w64.shape[1]), dtype=np.float32), np.zeros((w64.shape[0], r), dtype=np.float32)

    u = w64.T @ q64  # [d_in, r]
    d_alpha = np.diag(float(sign) * alphas_vec[:r])
    if hessian_lowrank is not None:
        vhw, ev, tr = hessian_lowrank
        d_in = w64.shape[1]
        lam = max(float(rho) * float(tr) / float(d_in), 1e-12)
        ev64 = np.maximum(np.asarray(ev, dtype=np.float64), 0.0)
        vhw64 = np.asarray(vhw, dtype=np.float64)
        z = (u - vhw64 @ ((ev64 / (lam + ev64))[:, None] * (vhw64.T @ u))) / lam
        gram_uz = u.T @ z
        gram_uu = u.T @ u
        coeff = np.linalg.solve(gram_uz + 1e-15 * np.eye(r), gram_uu)  # [r, r]
        lora_a = z.T  # [r, d_in]
        lora_b = (q64 @ d_alpha) @ coeff.T  # [d_out, r]
    elif h_b is not None:
        hb64 = 0.5 * (np.asarray(h_b, dtype=np.float64) + np.asarray(h_b, dtype=np.float64).T)
        z, _lam = _solve_damped_cholesky(hb64, u, rho=rho)
        gram_uz = u.T @ z
        gram_uu = u.T @ u
        coeff = np.linalg.solve(gram_uz + 1e-15 * np.eye(r), gram_uu)  # [r, r]
        lora_a = z.T  # [r, d_in]
        lora_b = (q64 @ d_alpha) @ coeff.T  # [d_out, r]
    else:
        lora_a = u.T  # [r, d_in]
        lora_b = q64 @ d_alpha  # [d_out, r]
    return lora_a.astype(np.float32), lora_b.astype(np.float32)


def export_kv_invariant_lora_gguf(
    base_spec: str | Path,
    out_path: str | Path,
    layer_directions: dict[int, np.ndarray],
    *,
    alpha: float = 1.0,
    layer_alphas: dict[int, float] | None = None,
    layer_mode_alphas: dict[int, list[float] | np.ndarray] | None = None,
    families: list[str] | None = None,
    q_prot: np.ndarray | None = None,
    hessians_full: dict[str, np.ndarray] | None = None,
    hessians_lowrank: dict[str, tuple[np.ndarray, np.ndarray, float]] | None = None,
    rho: float = 10.0,
    sign: float = -1.0,
    fp32_gain_scale: float = 1.0,
    swiglu_neuron_masks: dict[int, np.ndarray] | None = None,
    swiglu_extra_gain: float = 1.0,
    notes: str = "Namtar Gear 3 KV-Invariant LoRA",
) -> dict[str, Any]:
    """Export a spec-compliant llama.cpp GGUF LoRA adapter strictly excluding Q/K/V projections."""
    from namtar.math.swiglu_conditional import apply_swiglu_conditional_cut_fp64

    idx: GGUFIndex = open_gguf_index(str(base_spec), load_vocab=False)
    contract: ArchContract = inspect_arch_contract(idx, allow_routed_experts=False, shard_lock_readonly=True)
    targets = contract.active_writers(families=families)

    raw_pairs: list[tuple[str, np.ndarray, np.ndarray, int]] = []
    exported_names: list[str] = []
    max_rank = 1

    for w in targets:
        if any(bad in w.tensor_name for bad in _FORBIDDEN_KV_SUBSTRINGS):
            raise ValueError(f"KV-Invariant Safety Abort: refusing to target {w.tensor_name}")
        raw_dir = layer_directions.get(w.layer)
        if raw_dir is None:
            continue
        la = float(layer_alphas.get(w.layer, alpha)) if layer_alphas else float(alpha)
        eff_alpha = la * float(w.damping) * float(fp32_gain_scale)
        if eff_alpha == 0.0 and not (layer_mode_alphas and w.layer in layer_mode_alphas):
            continue

        w_mat, _ = idx.decode_tensor(w.tensor_name)
        q_mat = np.asarray(raw_dir, dtype=np.float64)
        if q_mat.ndim == 1:
            q_mat = q_mat[:, None]
        q_orth = orth_basis_fp64([q_mat[:, j] for j in range(q_mat.shape[1])], q_prot=q_prot)
        r_i = int(q_orth.shape[1])
        max_rank = max(max_rank, r_i)

        h_b = hessians_full.get(w.tensor_name) if hessians_full else None
        h_lr = hessians_lowrank.get(w.tensor_name) if hessians_lowrank else None
        m_al = None
        if layer_mode_alphas and w.layer in layer_mode_alphas:
            m_al = np.asarray(layer_mode_alphas[w.layer], dtype=np.float64) * float(w.damping) * float(fp32_gain_scale)
        if (
            swiglu_neuron_masks is not None
            and w.family == "ffn_down"
            and w.layer in swiglu_neuron_masks
            and swiglu_neuron_masks[w.layer].shape[0] == w_mat.shape[1]
        ):
            sw_res = apply_swiglu_conditional_cut_fp64(
                w_mat,
                q_orth,
                swiglu_neuron_masks[w.layer],
                alpha=eff_alpha * float(swiglu_extra_gain),
                mode_alphas=(m_al * float(swiglu_extra_gain)) if m_al is not None else None,
                q_prot=q_prot,
                hessian_lowrank=h_lr,
                rho=rho,
                sign=sign,
            )
            lora_a, lora_b = sw_res["lora_a"], sw_res["lora_b"]
        else:
            lora_a, lora_b = factor_dwm_to_lora_ab(
                w_mat, q_orth, h_b, alpha=eff_alpha, mode_alphas=m_al, hessian_lowrank=h_lr, rho=rho, sign=sign
            )
        raw_pairs.append((w.tensor_name, lora_a, lora_b, r_i))
        exported_names.append(w.tensor_name)

    tensors: list[tuple[str, tuple[int, ...], int, bytes]] = []
    for tname, lora_a, lora_b, r_i in raw_pairs:
        # llama.cpp multiplies by (adapter.lora.alpha / r_i). Compensate mixed ranks so effective gain == 1.0 exactly.
        b_adj = lora_b if r_i == max_rank else (lora_b * np.float32(float(r_i) / float(max_rank)))
        # Verify exact llama.cpp GGML dimension contracts:
        # model_tensor ne = (d_in, d_out); lora_a ne = (d_in, r); lora_b ne = (r, d_out)
        tensors.append(f32_tensor_entry(f"{tname}.lora_a", lora_a))
        tensors.append(f32_tensor_entry(f"{tname}.lora_b", b_adj))

    meta = {
        "general.type": "adapter",
        "general.architecture": contract.architecture,
        "general.name": "namtar_gear3_kv_lora",
        "general.file_type": 0,
        "adapter.type": "lora",
        "adapter.lora.alpha": float(max_rank),  # alpha / rank == 1.0 so exact B @ A is applied
        "phaseattn.kv_invariant": "true",
        "namtar.gear": 3,
        "namtar.schema": "namtar.kv_lora.v1",
        "namtar.notes": str(notes),
    }
    p = write_gguf_v3(out_path, meta, tensors)
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    return {
        "gear": 3,
        "path": str(p),
        "architecture": contract.architecture,
        "rank": max_rank,
        "kv_invariant": True,
        "target_tensors": len(exported_names),
        "total_lora_tensors": len(tensors),
        "sha256": sha,
    }
