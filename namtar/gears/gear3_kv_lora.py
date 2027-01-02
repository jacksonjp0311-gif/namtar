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


def purify_gguf_lora(
    lora_in_path: str | Path,
    lora_out_path: str | Path,
    *,
    rank: int = 16,
    gain: float = 1.0,
    soft_shrink_frac: float = 0.5,
    harvest_path: str | Path | None = None,
    q_prot_by_layer: dict[int, np.ndarray] | None = None,
    layer_damping: dict[int, float] | None = None,
    notes: str = "Namtar B29 SVD-denoised & helical-shielded LoRA",
) -> dict[str, Any]:
    """B29: Pure-CPU QR-SVD Spectral Denoising, Helical Epistemic Shielding & Hub Damping for GGUF LoRAs.

    Compresses over-provisioned third-party or Namtar GGUF LoRAs (for example rank=304 -> rank=16,
    cutting file size 10x-16x), applies spectral tail shrinkage against sigma_{r+1}, projects
    every output matrix strictly orthogonal to per-layer helical epistemic subspaces Q_ep(l)
    (< 1e-15 leak), and applies architecture-aware terminal hub damping (e.g. L35=0.35 on qwen4exp).
    """
    from namtar.harvest.vulkan_harvester import parse_harvest_binary

    in_p = Path(lora_in_path)
    in_size = in_p.stat().st_size
    l_idx = open_gguf_index(str(in_p), load_vocab=False)
    arch = str(l_idx.metadata.get("general.architecture", "unknown")).lower()

    # Build optional per-layer helical epistemic shield Q_ep(l) from NAMTARHV01 harvest
    q_map: dict[int, np.ndarray] = {}
    if q_prot_by_layer:
        for il, qm in q_prot_by_layer.items():
            q_map[int(il)] = orth_basis_fp64(np.asarray(qm, dtype=np.float64))
    elif harvest_path is not None:
        hv = parse_harvest_binary(harvest_path)
        l_acts = hv["activations"].get("l_out") or hv["activations"].get("l_last") or {}
        for il, gmap in l_acts.items():
            if 2 in gmap and 0 in gmap:
                vecs = [np.mean(gmap[2], axis=0) - np.mean(gmap[0], axis=0)]
                dm_ep = gmap[2] - np.mean(gmap[0], axis=0, keepdims=True)
                _, _, vt = np.linalg.svd(dm_ep, full_matrices=False)
                if vt.shape[0] >= 2:
                    vecs.extend([vt[0], vt[1]])
                q_l = orth_basis_fp64(np.stack(vecs, axis=0))
                if q_l.shape[0] != gmap[0].shape[1]:
                    q_l = q_l.T
                q_map[int(il)] = q_l

    damps: dict[int, float] = {int(k): float(v) for k, v in (layer_damping or {}).items()}
    if not damps and arch == "qwen4exp":
        damps[35] = 0.35

    pairs: dict[str, dict[str, str]] = {}
    for t in sorted(l_idx.tensors.keys()):
        if t.endswith(".lora_a"):
            pairs.setdefault(t[:-7], {})["a"] = t
        elif t.endswith(".lora_b"):
            pairs.setdefault(t[:-7], {})["b"] = t

    entries = []
    kept_energies: list[float] = []
    max_q_leak = 0.0
    damped_tensors = 0
    max_r_out = 1

    # Honor input adapter.lora.alpha / r_in scaling if present
    raw_alpha = l_idx.metadata.get("adapter.lora.alpha")

    for bt, mp in sorted(pairs.items()):
        if "a" not in mp or "b" not in mp:
            continue
        a = np.asarray(l_idx.decode_tensor(mp["a"])[0], dtype=np.float64)
        b = np.asarray(l_idx.decode_tensor(mp["b"])[0], dtype=np.float64)
        if b.shape[1] != a.shape[0]:
            b = b.T if b.shape[0] == a.shape[0] else b
        r_in = int(b.shape[1])
        alpha_mult = (float(raw_alpha) / float(r_in)) if raw_alpha is not None and r_in > 0 else 1.0

        qb, rb = np.linalg.qr(b, mode="reduced")
        qa, ra = np.linalg.qr(a.T, mode="reduced")
        u_m, sv, vt_m = np.linalg.svd(rb @ ra.T, full_matrices=False)
        sv = sv * abs(alpha_mult)
        sign_mult = -1.0 if alpha_mult < 0.0 else 1.0

        r_eff = max(1, min(int(rank), int(sv.size)))
        max_r_out = max(max_r_out, r_eff)
        s_top = sv[:r_eff].copy()
        if soft_shrink_frac > 0.0 and sv.size > r_eff:
            tau = float(soft_shrink_frac) * float(sv[r_eff])
            s_top = np.sqrt(np.maximum(s_top ** 2 - tau ** 2, 0.0))
        kept_energies.append(float(np.sum(s_top ** 2) / max(float(np.sum(sv ** 2)), 1e-30)))

        parts = bt.split(".")
        il = int(parts[1]) if (len(parts) >= 3 and parts[0] == "blk" and parts[1].isdigit()) else -1
        ldamp = damps.get(il, 1.0)
        if il in damps:
            damped_tensors += 1
        eff_scale = float(gain) * float(ldamp) * sign_mult

        sq = np.sqrt(np.maximum(s_top, 0.0))
        b_new = (qb @ u_m[:, :r_eff]) * (sq * eff_scale)[None, :]
        a_new = sq[:, None] * (qa @ vt_m.T)[:, :r_eff].T

        if il in q_map and b_new.shape[0] == q_map[il].shape[0]:
            ql = q_map[il]
            b_new = b_new - ql @ (ql.T @ b_new)
            b_new = b_new - ql @ (ql.T @ b_new)
            lk = float(np.linalg.norm(ql.T @ b_new)) / max(float(np.linalg.norm(b_new)), 1e-15)
            max_q_leak = max(max_q_leak, lk)

        entries.append((bt, mp["a"], mp["b"], a_new, b_new, r_eff))

    out_tensors = []
    for _bt, aname, bname, a_new, b_new, r_eff in entries:
        b_adj = b_new if r_eff == max_r_out else (b_new * (float(r_eff) / float(max_r_out)))
        out_tensors.append(f32_tensor_entry(aname, a_new.astype(np.float32)))
        out_tensors.append(f32_tensor_entry(bname, b_adj.astype(np.float32)))

    meta = {
        "general.type": "adapter",
        "general.architecture": arch,
        "general.name": "namtar_b29_purified_lora",
        "general.file_type": 0,
        "adapter.type": "lora",
        "adapter.lora.alpha": float(max_r_out),
        "namtar.schema": "namtar.purify_lora.v1",
        "namtar.rank": int(max_r_out),
        "namtar.gain": float(gain),
        "namtar.notes": str(notes),
    }
    out_p = write_gguf_v3(lora_out_path, meta, out_tensors)
    out_size = out_p.stat().st_size
    sha = hashlib.sha256(out_p.read_bytes()).hexdigest()
    return {
        "method": "B29_svd_helical_lora_purification",
        "path": str(out_p),
        "architecture": arch,
        "target_tensors": len(entries),
        "rank_out": int(max_r_out),
        "gain": float(gain),
        "input_size_mb": round(in_size / (1024 * 1024), 2),
        "output_size_mb": round(out_size / (1024 * 1024), 2),
        "compression_ratio": round(float(in_size) / max(float(out_size), 1.0), 2),
        "mean_energy_retained_pct": round(float(np.mean(kept_energies)) * 100.0, 2) if kept_energies else 0.0,
        "max_helical_q_leak": float(f"{max_q_leak:.3e}"),
        "damped_tensors": int(damped_tensors),
        "sha256": sha,
    }
