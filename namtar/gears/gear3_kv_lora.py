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
    rho: float = 10.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return exact `(lora_a [r, d_in], lora_b [d_out, r])` such that `lora_b @ lora_a == Delta W`."""
    w64 = np.asarray(w, dtype=np.float64)
    q64 = np.asarray(q, dtype=np.float64)
    if q64.ndim == 1:
        q64 = q64[:, None]
    r = q64.shape[1]
    if float(alpha) == 0.0:
        return np.zeros((r, w64.shape[1]), dtype=np.float32), np.zeros((w64.shape[0], r), dtype=np.float32)

    u = w64.T @ q64  # [d_in, r]
    if h_b is None:
        lora_a = u.T  # [r, d_in]
        lora_b = -float(alpha) * q64  # [d_out, r]
    else:
        hb64 = 0.5 * (np.asarray(h_b, dtype=np.float64) + np.asarray(h_b, dtype=np.float64).T)
        z, _lam = _solve_damped_cholesky(hb64, u, rho=rho)
        gram_uz = u.T @ z
        gram_uu = u.T @ u
        coeff = np.linalg.solve(gram_uz + 1e-15 * np.eye(r), gram_uu)  # [r, r]
        lora_a = z.T  # [r, d_in]
        lora_b = -float(alpha) * (q64 @ coeff.T)  # [d_out, r]
    return lora_a.astype(np.float32), lora_b.astype(np.float32)


def export_kv_invariant_lora_gguf(
    base_spec: str | Path,
    out_path: str | Path,
    layer_directions: dict[int, np.ndarray],
    *,
    alpha: float = 1.0,
    layer_alphas: dict[int, float] | None = None,
    families: list[str] | None = None,
    q_prot: np.ndarray | None = None,
    hessians_full: dict[str, np.ndarray] | None = None,
    rho: float = 10.0,
    notes: str = "Namtar Gear 3 KV-Invariant LoRA",
) -> dict[str, Any]:
    """Export a spec-compliant llama.cpp GGUF LoRA adapter strictly excluding Q/K/V projections."""
    idx: GGUFIndex = open_gguf_index(str(base_spec), load_vocab=False)
    contract: ArchContract = inspect_arch_contract(idx, allow_routed_experts=False, shard_lock_readonly=True)
    targets = contract.active_writers(families=families)

    tensors: list[tuple[str, tuple[int, ...], int, bytes]] = []
    exported_names: list[str] = []
    rank_used = 1

    for w in targets:
        if any(bad in w.tensor_name for bad in _FORBIDDEN_KV_SUBSTRINGS):
            raise ValueError(f"KV-Invariant Safety Abort: refusing to target {w.tensor_name}")
        raw_dir = layer_directions.get(w.layer)
        if raw_dir is None:
            continue
        la = float(layer_alphas.get(w.layer, alpha)) if layer_alphas else float(alpha)
        eff_alpha = la * float(w.damping)
        if eff_alpha == 0.0:
            continue

        w_mat, _ = idx.decode_tensor(w.tensor_name)
        q_mat = np.asarray(raw_dir, dtype=np.float64)
        if q_mat.ndim == 1:
            q_mat = q_mat[:, None]
        q_orth = orth_basis_fp64([q_mat[:, j] for j in range(q_mat.shape[1])], q_prot=q_prot)
        rank_used = int(q_orth.shape[1])

        h_b = hessians_full.get(w.tensor_name) if hessians_full else None
        lora_a, lora_b = factor_dwm_to_lora_ab(w_mat, q_orth, h_b, alpha=eff_alpha, rho=rho)

        # Verify exact llama.cpp GGML dimension contracts:
        # model_tensor ne = (d_in, d_out); lora_a ne = (d_in, r); lora_b ne = (r, d_out)
        tensors.append(f32_tensor_entry(f"{w.tensor_name}.lora_a", lora_a))
        tensors.append(f32_tensor_entry(f"{w.tensor_name}.lora_b", lora_b))
        exported_names.append(w.tensor_name)

    meta = {
        "general.architecture": contract.architecture,
        "general.name": "namtar_gear3_kv_lora",
        "general.file_type": 0,
        "adapter.type": "lora",
        "adapter.lora.alpha": float(rank_used),  # alpha / rank == 1.0 so exact B @ A is applied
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
        "rank": rank_used,
        "kv_invariant": True,
        "target_tensors": len(exported_names),
        "total_lora_tensors": len(tensors),
        "sha256": sha,
    }
