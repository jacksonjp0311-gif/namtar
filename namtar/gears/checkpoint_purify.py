"""B31: Streaming Pure-CPU Checkpoint-Diff -> Purified LoRA Extractor (0.0 MB GPU VRAM).

Given any unmodified base GGUF (`W_0`) and any modified / abliterated / merged / fine-tuned
GGUF (`W_1`) across all 8 native GGUF codecs (single-file or multi-shard), streams matching
2D weight tensors one by one (< 256 MB peak RAM), automatically skips untouched tensors
(including untouched MoE routed experts and MTP layers), runs exact B30 Covariant
Auto-Purification (Woodbury benign-curvature damping + Gavish-Donoho per-tensor auto-rank +
Helical Q_ep(l) shielding + automatic FTLE/bus hub damping) on `Delta W_l = W_1,l - W_0,l`,
and writes a tiny, reversible, quant-agnostic Purified `.lora.gguf`.
"""

from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import Any

import numpy as np

from namtar.gears.gguf_writer import f32_tensor_entry, write_gguf_v3
from namtar.harvest.vulkan_harvester import parse_harvest_binary
from namtar.math.covariant_purify import (
    _map_family_to_harvest_kind,
    _parse_layer_and_family,
    _preset_hyperparams,
    _purify_single_factor_pair,
    build_helical_epistemic_shields,
    build_input_curvature_factors,
    chunked_logit_lens_gguf,
    compute_auto_ftle_hub_damping,
)
from namtar.recon.gguf_io import SUPPORTED_DEQUANT_TYPES, open_gguf_index

_SKIP_EXACT_TENSORS: frozenset[str] = frozenset({
    "token_embd.weight",
    "output.weight",
    "output_norm.weight",
})


def _fast_truncated_svd_fp64(
    mat: np.ndarray,
    *,
    max_rank: int = 64,
    oversample: int = 16,
    n_power_iter: int = 2,
    seed: int = 20270102,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic FP64 thin SVD (exact when min_dim <= 256, HMT randomized otherwise)."""
    x = np.asarray(mat, dtype=np.float64)
    m, n = x.shape
    min_dim = min(m, n)
    if min_dim <= 256 or (max_rank + oversample) >= min_dim:
        u, s, vt = np.linalg.svd(x, full_matrices=False)
        k = min(int(max_rank + oversample), int(s.size))
        return u[:, :k], s[:k], vt[:k, :]

    k_sub = min(int(max_rank + oversample), min_dim)
    rng = np.random.default_rng(seed)
    omega = rng.normal(size=(n, k_sub))
    y = x @ omega
    q, _ = np.linalg.qr(y, mode="reduced")
    for _ in range(int(n_power_iter)):
        z, _ = np.linalg.qr(x.T @ q, mode="reduced")
        q, _ = np.linalg.qr(x @ z, mode="reduced")
    b_small = q.T @ x  # [k_sub, n]
    ub, s, vt = np.linalg.svd(b_small, full_matrices=False)
    u = q @ ub
    return u, s, vt


def extract_and_purify_checkpoint_diff(
    base_gguf_path: str | Path,
    modified_gguf_path: str | Path,
    out_lora_path: str | Path,
    *,
    preset: str = "auto",
    harvest_path: str | Path | None = None,
    layer_damping: dict[int, float] | None = None,
    tensor_filter: str = "",
    min_rel_frob: float = 1e-4,
    max_rank: int | None = None,
    fixed_rank: int | None = None,
    mu_curv: float | None = None,
    global_gain: float | None = None,
    gd_sensitivity: float | None = None,
    shrink_strength: float | None = None,
    include_3d_experts: bool = False,
    top_logit_lens: int = 8,
    notes: str = "Namtar B31 Checkpoint-Diff Covariant Purified LoRA (Cybernetic Purity Standard v1.0)",
) -> dict[str, Any]:
    """B31: Stream `Delta W = W_modified - W_base` on pure CPU and emit a Purified `.lora.gguf`."""
    t0 = time.perf_counter()
    base_p = Path(base_gguf_path)
    mod_p = Path(modified_gguf_path)

    b_idx = open_gguf_index(str(base_p), load_vocab=True)
    m_idx = open_gguf_index(str(mod_p), load_vocab=False)
    arch = str(b_idx.metadata.get("general.architecture", "unknown")).lower()

    hv = parse_harvest_binary(harvest_path) if harvest_path else None
    hp = _preset_hyperparams(preset)
    eff_mu = float(hp["mu_curv"] if mu_curv is None else mu_curv)
    eff_cmin = float(hp["curv_min_gain"])
    eff_gain = float(hp["global_gain"] if global_gain is None else global_gain)
    eff_sens = float(hp["gd_sensitivity"] if gd_sensitivity is None else gd_sensitivity)
    eff_shrink = float(hp["shrink_strength"] if shrink_strength is None else shrink_strength)
    eff_max_r = int(hp["max_rank"] if max_rank is None else max_rank)

    curv_map = build_input_curvature_factors(hv) if hv is not None else {}
    q_map = build_helical_epistemic_shields(hv, b_idx)
    auto_hub = compute_auto_ftle_hub_damping(hv, b_idx)
    damps: dict[int, float] = dict(auto_hub["damping_by_layer"])
    if layer_damping:
        for k, v in layer_damping.items():
            damps[int(k)] = float(v)

    shared_names = sorted(set(b_idx.tensors.keys()) & set(m_idx.tensors.keys()))
    scanned_2d = 0
    identical_skipped = 0
    changed_detected = 0
    curv_matched = 0
    pruned_tensors: list[str] = []
    kept_entries: list[tuple[str, np.ndarray, np.ndarray, int]] = []
    tensor_reports: list[dict[str, Any]] = []
    u1_items: list[tuple[float, str, int, np.ndarray]] = []
    max_raw_leak = 0.0
    max_post_leak = 0.0
    max_r_out = 1

    filt = str(tensor_filter).strip()

    for tname in shared_names:
        if tname in _SKIP_EXACT_TENSORS:
            continue
        if filt and filt not in tname:
            continue
        bi = b_idx.tensors[tname]
        mi = m_idx.tensors[tname]
        if len(bi.dims) != 2 or len(mi.dims) != 2:
            if not include_3d_experts:
                continue
        if bi.dims != mi.dims:
            continue
        if bi.type_id not in SUPPORTED_DEQUANT_TYPES or mi.type_id not in SUPPORTED_DEQUANT_TYPES:
            continue

        scanned_2d += 1
        # Fast byte-level short-circuit when quant codec & raw bytes are bit-identical!
        if bi.type_id == mi.type_id and bi.nbytes == mi.nbytes and bi.shard_source and mi.shard_source:
            bp_s, mp_s = Path(bi.shard_source), Path(mi.shard_source)
            if bp_s.exists() and mp_s.exists():
                with bp_s.open("rb") as fb, mp_s.open("rb") as fm:
                    fb.seek(bi.absolute_offset)
                    fm.seek(mi.absolute_offset)
                    if fb.read(bi.nbytes) == fm.read(mi.nbytes):
                        identical_skipped += 1
                        continue

        w0 = np.asarray(b_idx.decode_tensor(tname)[0], dtype=np.float64)
        w1 = np.asarray(m_idx.decode_tensor(tname)[0], dtype=np.float64)
        delta = w1 - w0
        w0_frob = float(np.linalg.norm(w0))
        d_frob = float(np.linalg.norm(delta))
        rel_frob = d_frob / max(w0_frob, 1e-30)
        if rel_frob < float(min_rel_frob) or d_frob <= 1e-12:
            identical_skipped += 1
            continue

        changed_detected += 1
        d_out, d_in = delta.shape
        # Factorize Delta W cleanly via truncated FP64 SVD with generous oversampling
        # so the B30 Gavish-Donoho denoiser sees the full spike + bulk tail!
        probe_rank = min(max(eff_max_r * 2, 48), min(d_out, d_in))
        u_d, s_d, vt_d = _fast_truncated_svd_fp64(delta, max_rank=probe_rank, oversample=16)
        sq = np.sqrt(np.maximum(s_d, 0.0))
        b_fac = u_d * sq[None, :]
        a_fac = sq[:, None] * vt_d

        il, fam = _parse_layer_and_family(tname)
        ql = q_map.get(il, q_map.get(-1))
        c_fac = None
        if curv_map and il >= 0:
            for cand_kind in _map_family_to_harvest_kind(fam):
                cf = curv_map.get((cand_kind, il))
                if cf is not None and int(cf["d_in"]) == d_in:
                    c_fac = cf
                    curv_matched += 1
                    break

        ldamp = damps.get(il, 1.0)
        res_t = _purify_single_factor_pair(
            b_fac,
            a_fac,
            alpha_mult=1.0,
            q_ep=ql,
            curv_factor=c_fac,
            mu_curv=eff_mu,
            curv_min_gain=eff_cmin,
            layer_gamma=ldamp,
            global_gain=eff_gain,
            gd_sensitivity=eff_sens,
            shrink_strength=eff_shrink,
            min_rank=0,
            max_rank=eff_max_r,
            fixed_rank=fixed_rank,
            energy_floor_pct=float(hp["energy_floor_pct"]),
            pr_cap_mult=float(hp["pr_cap_mult"]),
        )
        max_raw_leak = max(max_raw_leak, float(res_t["raw_q_leak"]))
        max_post_leak = max(max_post_leak, float(res_t["post_q_leak"]))
        u1_items.append((res_t["frob_raw"], tname, il, res_t["u1"]))

        tensor_reports.append({
            "tensor": tname,
            "layer": il,
            "family": fam,
            "rel_frob_pct": round(100.0 * rel_frob, 4),
            "rank_out": res_t["rank_out"],
            "pruned": res_t["pruned"],
            "frob_raw": res_t["frob_raw"],
            "frob_out": res_t["frob_out"],
            "pr": res_t["gd"]["participation_ratio"],
            "bbp_snr": res_t["gd"]["bbp_snr"],
            "energy_retained_pct": res_t["gd"]["energy_retained_pct"],
            "benign_energy_ratio": res_t["benign_energy_ratio"],
            "curv_matched": c_fac is not None,
            "layer_gamma": res_t["layer_gamma"],
            "raw_q_leak": res_t["raw_q_leak"],
            "post_q_leak": res_t["post_q_leak"],
        })

        if res_t["pruned"] or res_t["a_new"] is None or res_t["b_new"] is None:
            pruned_tensors.append(tname)
        else:
            r_o = int(res_t["rank_out"])
            max_r_out = max(max_r_out, r_o)
            kept_entries.append((tname, res_t["a_new"], res_t["b_new"], r_o))

    if not kept_entries:
        raise ValueError(
            f"No significant 2D weight deltas found between {base_p.name} and {mod_p.name} "
            f"(scanned={scanned_2d}, identical={identical_skipped}, changed={changed_detected})."
        )

    out_tensors = []
    for tname, a_new, b_new, r_o in kept_entries:
        b_adj = b_new if r_o == max_r_out else (b_new * (float(r_o) / float(max_r_out)))
        out_tensors.append(f32_tensor_entry(f"{tname}.lora_a", a_new.astype(np.float32)))
        out_tensors.append(f32_tensor_entry(f"{tname}.lora_b", b_adj.astype(np.float32)))

    meta = {
        "general.type": "adapter",
        "general.architecture": arch,
        "general.name": f"namtar_b31_extracted_{hp['preset']}",
        "general.file_type": 0,
        "adapter.type": "lora",
        "adapter.lora.alpha": float(max_r_out),
        "namtar.schema": "namtar.b31_checkpoint_purify.v1",
        "namtar.standard": "cybernetic_purity_v1",
        "namtar.preset": hp["preset"],
        "namtar.max_rank": int(max_r_out),
        "namtar.mixed_rank": len({e[3] for e in kept_entries}) > 1,
        "namtar.notes": str(notes),
    }
    out_p = write_gguf_v3(out_lora_path, meta, out_tensors)
    out_size = out_p.stat().st_size
    out_sha = hashlib.sha256(out_p.read_bytes()).hexdigest()

    u1_items.sort(key=lambda x: x[0], reverse=True)
    top_ll: list[dict[str, Any]] = []
    if u1_items:
        top_slice = u1_items[: int(top_logit_lens)]
        ll_dec = chunked_logit_lens_gguf(b_idx, [x[3] for x in top_slice], top_k=6)
        for (frob, tname, il, _u1), dec in zip(top_slice, ll_dec):
            top_ll.append({
                "tensor": tname,
                "layer": il,
                "frob_raw": frob,
                "boosted_tokens": dec["boosted"],
                "suppressed_tokens": dec["suppressed"],
            })

    kept_ranks = [e[3] for e in kept_entries]
    kept_energies = [r["energy_retained_pct"] for r in tensor_reports if not r["pruned"]]
    return {
        "schema": "namtar.b31_checkpoint_purify.v1",
        "operator": "B31",
        "standard": "Cybernetic Purity v1.0",
        "preset": hp["preset"],
        "base_path": str(base_p),
        "modified_path": str(mod_p),
        "output_path": str(out_p),
        "sha256": out_sha,
        "architecture": arch,
        "output_size_mb": round(out_size / (1024.0 * 1024.0), 3),
        "scanned_2d_tensors": scanned_2d,
        "identical_skipped": identical_skipped,
        "changed_detected": changed_detected,
        "kept_tensors": len(kept_entries),
        "pruned_tensors": len(pruned_tensors),
        "mixed_rank": len(set(kept_ranks)) > 1,
        "rank_min": int(min(kept_ranks)),
        "rank_median": float(np.median(kept_ranks)),
        "rank_max": int(max_r_out),
        "mean_energy_retained_pct": round(float(np.mean(kept_energies)), 2) if kept_energies else 0.0,
        "curvature_matched_tensors": int(curv_matched),
        "max_raw_helical_q_leak": float(f"{max_raw_leak:.3e}"),
        "max_helical_q_leak": float(f"{max_post_leak:.3e}"),
        "auto_hub_damping": auto_hub["details"],
        "effective_layer_damping": {str(k): v for k, v in sorted(damps.items())},
        "top_logit_lens": top_ll,
        "tensors": tensor_reports,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
    }
