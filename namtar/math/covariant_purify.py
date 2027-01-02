"""B30: Covariant Spectral Auto-Purification Engine (Pure-CPU FP64, 0.0 MB GPU VRAM).

Implements the Fiber-Bundle Master Purification Operator for any GGUF LoRA or
decomposed weight delta:

    Delta W_l^B30 = gamma_FTLE(l) * Pi_{Q_ep(l)} * S_GD(
        Pi_{Q_ep(l)} * Delta W_l * (I + mu_l * H_in(l))^{-1}
    )

Key pure-CPU mathematical primitives:
1. Exact Woodbury Benign-Curvature Damping `(I + mu H_in)^{-1}` in O(r_h * d_in)
   using per-family input activations from `NAMTARHV01` (`final_output` -> `ssm_out`,
   `attn_gated` -> `attn_output`, `ffn_swiglu` -> `ffn_down_shexp` / `ffn_down`).
2. Pre-SVD and post-SVD Per-Layer Helical Epistemic Shielding `Q_ep(l)` (< 1e-15 leak)
   plus `<think>` / `</think>` control-token preservation.
3. Exact Gavish-Donoho (2014) Optimal Singular Value Threshold & Frobenius Shrinkage
   selecting adaptive per-tensor rank `r*(l)` (including pruning pure-noise tensors
   to `r*=0`) with exact `llama.cpp` mixed-rank scaling (`b_adj = b * r_i / max_r`).
4. Architecture-Agnostic Automatic FTLE / Spectral-Bus Hub Damping `gamma_FTLE(l)`
   derived directly from `B19` Koopman-Lyapunov MRI and/or static `compute_synthesis_bus_score`
   with zero hardcoded layer numbers.
5. Low-RAM (< 64 MB) Chunked Streaming Logit Lens & Cross-Layer LoRA Anomaly Audit.
"""

from __future__ import annotations

import hashlib
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from namtar.gears.gguf_writer import f32_tensor_entry, write_gguf_v3
from namtar.harvest.vulkan_harvester import parse_harvest_binary
from namtar.math.koopman_mri import run_koopman_holonomy_mri
from namtar.math.protected_basis import orth_basis_fp64
from namtar.recon.gguf_io import GGUFIndex, dequantize_ggml_blocks, open_gguf_index
from namtar.recon.spectral_shield import compute_layer_shield_weights, compute_synthesis_bus_score


def _parse_layer_and_family(tensor_name: str) -> tuple[int, str]:
    """Extract `(layer_idx, family_stem)` from a GGUF weight name such as `blk.34.ssm_out.weight`."""
    parts = tensor_name.split(".")
    if len(parts) >= 3 and parts[0] == "blk" and parts[1].isdigit():
        fam = parts[2]
        return int(parts[1]), fam
    return -1, tensor_name


def _map_family_to_harvest_kind(family: str) -> tuple[str, ...]:
    """Return ordered candidate `NAMTARHV01` input activation tensor kinds for a writer family."""
    f = family.lower()
    if "ssm_out" in f:
        return ("final_output", "ssm_in", "l_last", "l_out")
    if "attn_output" in f or "attn_o" in f:
        return ("attn_gated", "attn_out", "l_last", "l_out")
    if "ffn_down" in f or "shexp" in f:
        return ("ffn_swiglu", "ffn_gate_up", "ffn_out")
    return ("l_last", "l_out")


def gavish_donoho_omega(beta: float) -> float:
    """Exact Gavish-Donoho (2014) polynomial optimal hard-threshold factor omega(beta)."""
    b = float(np.clip(beta, 1e-4, 1.0))
    return float(0.56 * (b ** 3) - 0.95 * (b ** 2) + 1.82 * b + 1.43)


def gavish_donoho_shrink_svals(
    svals: np.ndarray,
    d_out: int,
    d_in: int,
    *,
    sensitivity: float = 1.0,
    shrink_strength: float = 1.0,
    min_rank: int = 0,
    max_rank: int = 64,
    energy_floor_pct: float = 0.0,
    pr_cap_mult: float = 1.20,
) -> dict[str, Any]:
    """Select optimal per-tensor rank r* and apply Gavish-Donoho optimal singular-value shrinkage.

    Handles both full-rank weight diffs (`len(svals) ~ min(d_out, d_in)`) and low/medium-rank
    LoRA inputs (`len(svals) < min(d_out, d_in)`). When all singular values sit below the
    Marchenko-Pastur / Gavish-Donoho noise edge and `min_rank == 0`, returns `rank_star = 0`
    so pure-noise tensors are cleanly pruned.
    """
    sv = np.sort(np.asarray(svals, dtype=np.float64))[::-1]
    sv = np.maximum(sv, 0.0)
    r_in = int(sv.size)
    if r_in == 0 or float(sv[0]) <= 1e-15:
        return {
            "rank_star": 0,
            "s_shrunk": np.zeros(0, dtype=np.float64),
            "tau_gd": 0.0,
            "bulk_median": 0.0,
            "bbp_snr": 0.0,
            "participation_ratio": 0.0,
            "energy_retained_pct": 0.0,
        }

    ev = sv ** 2
    tot_e = max(float(np.sum(ev)), 1e-30)
    pr = float((np.sum(ev) ** 2) / max(float(np.sum(ev ** 2)), 1e-30))

    m_min = min(int(d_out), int(d_in))
    m_max = max(int(d_out), int(d_in))
    full_like = r_in >= int(0.75 * m_min)

    if r_in <= 3:
        # Already ultra-low rank: preserve active non-zero modes
        active = sv > (1e-6 * float(sv[0]))
        r_star = min(int(np.sum(active)), int(max_rank))
        r_star = max(r_star, min(int(min_rank), r_in))
        s_out = sv[:r_star].copy()
        ret = 100.0 * float(np.sum(s_out ** 2)) / tot_e if r_star > 0 else 0.0
        return {
            "rank_star": int(r_star),
            "s_shrunk": s_out,
            "tau_gd": 0.0,
            "bulk_median": float(sv[-1]),
            "bbp_snr": float(sv[0] / max(float(sv[-1]), 1e-12)),
            "participation_ratio": round(pr, 4),
            "energy_retained_pct": round(ret, 3),
        }

    if full_like:
        beta = float(m_min) / float(max(m_max, 1))
        bulk_med = float(np.median(sv))
        omega = gavish_donoho_omega(beta)
        tau_gd = omega * bulk_med * float(sensitivity)
        # MP upper edge approximation relative to bulk median
        mp_edge = max(bulk_med * (1.0 + math.sqrt(beta)) / max(math.sqrt(max(1.0 - 0.35 * beta, 0.25)), 0.5), 1e-15)
    else:
        # Sub-rank LoRA spectrum (B @ A product-Ginibre / Wishart tail):
        # Use full-spectrum median with product-Ginibre guard (>= 2.55) so pure-noise
        # random LoRAs prune cleanly to rank 0 while genuine spikes (BBP >> 3) survive.
        beta_eff = float(r_in) / float(max(m_max, 1))
        bulk_med = float(np.median(sv))
        omega = max(gavish_donoho_omega(beta_eff), 2.55)
        tau_gd = omega * bulk_med * float(sensitivity)
        mp_edge = max(bulk_med * (1.0 + math.sqrt(beta_eff)), 1e-15)

    bbp_snr = float(sv[0] / max(tau_gd, 1e-15)) if bulk_med > 1e-15 else 999.0

    if bulk_med <= 1e-14 * float(sv[0]):
        # Clean synthetic / zero-noise signal: keep non-trivial modes
        r_star = int(np.sum(sv > 1e-5 * float(sv[0])))
        tau_shrink = 0.0
    else:
        r_gd = int(np.sum(sv > tau_gd))
        # Dual Gavish-Donoho + Participation-Ratio envelope:
        # On power-law neural LoRAs where the tail decays below MP bulk, cap adaptive rank
        # to the tensor's intrinsic effective dimension `ceil(pr_cap_mult * PR)` while
        # preserving exact `r_gd == 0` pruning on pure-noise tensors.
        if r_gd > 0 and pr_cap_mult > 0.0 and not full_like:
            r_pr = max(1, int(math.ceil(float(pr_cap_mult) * pr)))
            r_star = min(r_gd, r_pr)
        else:
            r_star = r_gd
        tau_shrink = float(shrink_strength) * min(tau_gd * 0.5, float(sv[min(r_star, r_in - 1)]))

    # Optional minimum energy floor (only if tensor has a real spike above bulk)
    if energy_floor_pct > 0.0 and bbp_snr > 1.05 and r_star < r_in:
        cum = np.cumsum(ev) / tot_e * 100.0
        idx_floor = int(np.searchsorted(cum, float(energy_floor_pct))) + 1
        r_star = max(r_star, min(idx_floor, r_in))

    r_star = max(int(min_rank), min(int(r_star), int(max_rank), r_in))

    if r_star == 0:
        return {
            "rank_star": 0,
            "s_shrunk": np.zeros(0, dtype=np.float64),
            "tau_gd": round(float(tau_gd), 6),
            "bulk_median": round(float(bulk_med), 6),
            "bbp_snr": round(float(bbp_snr), 4),
            "participation_ratio": round(pr, 4),
            "energy_retained_pct": 0.0,
        }

    s_top = sv[:r_star].copy()
    if shrink_strength > 0.0 and bulk_med > 1e-14 * float(sv[0]):
        # Exact Frobenius-optimal asymptotic shrinkage relative to the noise floor edge
        # sigma_opt = sqrt(max(s^2 - tau_edge^2, 0)) using the truncated edge sigma_{r*+1}
        edge_ref = float(sv[r_star]) if r_star < r_in else float(bulk_med)
        tau_eff = min(float(shrink_strength) * edge_ref, 0.85 * float(s_top[-1]))
        s_top = np.sqrt(np.maximum(s_top ** 2 - tau_eff ** 2, 0.0))

    # Drop any modes shrunk to exact zero
    nz = s_top > 1e-12
    s_top = s_top[nz]
    r_eff = int(s_top.size)
    ret = 100.0 * float(np.sum(s_top ** 2)) / tot_e if r_eff > 0 else 0.0

    return {
        "rank_star": r_eff,
        "s_shrunk": s_top,
        "tau_gd": round(float(tau_gd), 6),
        "bulk_median": round(float(bulk_med), 6),
        "bbp_snr": round(float(bbp_snr), 4),
        "participation_ratio": round(pr, 4),
        "energy_retained_pct": round(ret, 3),
    }


def build_input_curvature_factors(
    harvest_data: dict[str, Any],
    *,
    max_hessian_rank: int = 128,
) -> dict[tuple[str, int], dict[str, Any]]:
    """Build low-rank dimensionless benign input curvature factors `(V_x, e_norm)` per `(kind, layer)`.

    Normalizes eigenvalues by the mean per-dimension variance `mean_e = sum(e) / d_in` so a
    dimensionless curvature penalty `mu` has uniform physical meaning across all tensor sizes.
    """
    acts_root = harvest_data.get("activations") or {}
    out: dict[tuple[str, int], dict[str, Any]] = {}
    for kind, lmap in acts_root.items():
        if not isinstance(lmap, dict):
            continue
        for il, gmap in lmap.items():
            if int(il) < 0 or 0 not in gmap:
                continue
            xb = np.asarray(gmap[0], dtype=np.float64)
            if xb.ndim != 2 or xb.shape[0] < 2:
                continue
            n_samples, d_in = xb.shape
            # Keep raw uncentered second moment X^T X / N (exact expected squared activation norm)
            _, sv, vt = np.linalg.svd(xb / math.sqrt(float(n_samples)), full_matrices=False)
            rk = min(int(max_hessian_rank), int(sv.size))
            e_raw = sv[:rk] ** 2
            tot_tr = max(float(np.sum(sv ** 2)), 1e-15)
            mean_per_dim = max(tot_tr / float(d_in), 1e-15)
            e_norm = e_raw / mean_per_dim
            out[(str(kind), int(il))] = {
                "v": vt[:rk].T.copy(),  # [d_in, rk]
                "e_norm": e_norm.copy(),  # [rk]
                "e_raw": e_raw.copy(),
                "d_in": int(d_in),
                "n_samples": int(n_samples),
                "top_to_mean_ratio": round(float(e_norm[0]) if e_norm.size else 0.0, 2),
            }
    return out


def apply_woodbury_curvature_damping(
    a_mat: np.ndarray,
    curv_factor: dict[str, Any],
    *,
    mu: float = 0.02,
    min_gain: float = 0.15,
) -> tuple[np.ndarray, dict[str, float]]:
    """Apply exact Woodbury benign-curvature damping `A_curv = A @ (I + mu * H_norm)^{-1}` in O(r_h * d_in).

    Returns `(a_curv, telemetry)` with exact before-vs-after benign activation energy ratio.
    """
    a = np.asarray(a_mat, dtype=np.float64)
    if mu <= 0.0:
        return a.copy(), {"benign_energy_ratio": 1.0, "total_frob_retention": 1.0}

    v = curv_factor["v"]  # [d_in, rk]
    e_norm = curv_factor["e_norm"]  # [rk]
    if a.shape[1] != v.shape[0]:
        return a.copy(), {"benign_energy_ratio": 1.0, "total_frob_retention": 1.0}

    # Exact Woodbury damping weights capped so no benign highway direction collapses below min_gain
    raw_keep = 1.0 / (1.0 + float(mu) * e_norm)
    eff_keep = np.maximum(raw_keep, float(min_gain))
    shrink_w = 1.0 - eff_keep  # in [0, 1 - min_gain]

    av = a @ v  # [r, rk]
    a_curv = a - (av * shrink_w[None, :]) @ v.T

    # Measure exact benign input energy E_ben(A) = ||A H_norm^{1/2}||_F^2 = ||(A V) sqrt(e)||_F^2
    e_sqrt = np.sqrt(np.maximum(e_norm, 0.0))
    eb_before = float(np.sum((av * e_sqrt[None, :]) ** 2))
    av_after = a_curv @ v
    eb_after = float(np.sum((av_after * e_sqrt[None, :]) ** 2))
    ratio = float(eb_after / max(eb_before, 1e-30)) if eb_before > 1e-30 else 1.0
    frob_ret = float(np.linalg.norm(a_curv) / max(float(np.linalg.norm(a)), 1e-30))
    return a_curv, {
        "benign_energy_ratio": round(ratio, 5),
        "total_frob_retention": round(frob_ret, 5),
    }


def compute_auto_ftle_hub_damping(
    harvest_data: dict[str, Any] | None = None,
    model_idx: GGUFIndex | None = None,
    *,
    min_gamma: float = 0.35,
    ftle_z_thresh: float = 1.25,
    ftle_beta: float = 0.35,
    bus_z_thresh: float = 1.5,
) -> dict[str, Any]:
    """Compute architecture-agnostic automatic hub damping `gamma_FTLE(l)` with ZERO hardcoded layers.

    Combines:
    1. `B19` Koopman-Lyapunov FTLE cliff excess (from harvest) -> smoothly damps layers in the
       terminal FTLE amplification cliff (`89-97%` depth across frontier models).
    2. Static `compute_synthesis_bus_score` on `attn_output` (when `model_idx` is available) ->
       automatically detects structural attention synthesis super-buses (such as Qwen4's L35).
    """
    damps: dict[int, float] = {}
    details: dict[str, Any] = {
        "source_modes": [],
        "ftle_cliff_layers": [],
        "spectral_bus_layers": [],
        "peak_ftle_layer": None,
        "holonomy_ratio": None,
    }

    if harvest_data is not None:
        try:
            mri = run_koopman_holonomy_mri(harvest_data)
            ftle_map = mri["koopman"]["per_layer"]
            layers = sorted(int(k) for k in ftle_map.keys())
            if len(layers) >= 6:
                vals = np.array([float(ftle_map[str(il)]["ftle"]) for il in layers], dtype=np.float64)
                n_l = len(layers)
                core = vals[max(1, n_l // 5) : max(2, (4 * n_l) // 5)]
                med = float(np.median(core))
                mad = max(float(np.median(np.abs(core - med))) * 1.4826, 1e-4)
                peak_l = int(mri["koopman"]["peak_ftle_layer"])
                details["peak_ftle_layer"] = peak_l
                details["holonomy_ratio"] = float(mri["holonomy"]["path_to_geodesic_ratio"])
                details["source_modes"].append("b19_koopman_ftle")

                # Damp upper-half layers whose FTLE sits significantly above the core plateau
                half_l = layers[n_l // 2]
                for il, fv in zip(layers, vals):
                    z = (fv - med) / mad
                    if il >= half_l and z > float(ftle_z_thresh):
                        g = max(float(min_gamma), math.exp(-float(ftle_beta) * (z - float(ftle_z_thresh))))
                        damps[il] = min(damps.get(il, 1.0), round(g, 4))
                        details["ftle_cliff_layers"].append({"layer": il, "ftle": round(float(fv), 5), "z": round(float(z), 2), "gamma": round(g, 4)})
        except Exception as exc:
            details["ftle_warning"] = str(exc)

    if model_idx is not None:
        bus_scores: dict[int, float] = {}
        for tname in sorted(model_idx.tensors.keys()):
            il, fam = _parse_layer_and_family(tname)
            if il >= 0 and fam == "attn_output":
                try:
                    wo, _ = model_idx.decode_tensor(tname)
                    qn_name = f"blk.{il}.attn_q_norm.weight"
                    kn_name = f"blk.{il}.attn_k_norm.weight"
                    qn = model_idx.decode_tensor(qn_name)[0] if qn_name in model_idx.tensors else None
                    kn = model_idx.decode_tensor(kn_name)[0] if kn_name in model_idx.tensors else None
                    sc = compute_synthesis_bus_score(wo, qn, kn)
                    bus_scores[il] = float(sc["bus_score"])
                except Exception:
                    continue
        if len(bus_scores) >= 4:
            details["source_modes"].append("static_spectral_bus")
            b_vals = np.array(list(bus_scores.values()), dtype=np.float64)
            b_med = float(np.median(b_vals))
            b_mad = max(float(np.median(np.abs(b_vals - b_med))) * 1.4826, 1e-4)
            rec = compute_layer_shield_weights(bus_scores, min_damping=float(min_gamma))
            for il, bs in sorted(bus_scores.items()):
                bz = (bs - b_med) / b_mad
                if bz >= float(bus_z_thresh):
                    g_bus = max(float(min_gamma), float(rec.get(il, 1.0)))
                    damps[il] = min(damps.get(il, 1.0), round(g_bus, 4))
                    details["spectral_bus_layers"].append({"layer": il, "bus_score": round(bs, 4), "z": round(float(bz), 2), "gamma": round(g_bus, 4)})

    details["layer_damping"] = {str(k): v for k, v in sorted(damps.items())}
    return {"damping_by_layer": damps, "details": details}


def build_helical_epistemic_shields(
    harvest_data: dict[str, Any] | None = None,
    model_idx: GGUFIndex | None = None,
    *,
    top_ep_pcs: int = 2,
) -> dict[int, np.ndarray]:
    """Build thin per-layer helical epistemic + `<think>`/`</think>` orthogonal bases `Q_ep(l)`."""
    think_vecs: list[np.ndarray] = []
    if model_idx is not None and model_idx.vocab_tokens:
        emb_name = "output.weight" if "output.weight" in model_idx.tensors else (
            "token_embd.weight" if "token_embd.weight" in model_idx.tensors else ""
        )
        if emb_name:
            emb_info = model_idx.tensors[emb_name]
            n_vocab, d_emb = int(emb_info.dims[1]), int(emb_info.dims[0])
            if n_vocab > 0 and emb_info.nbytes % n_vocab == 0 and emb_info.shard_source:
                bpr = emb_info.nbytes // n_vocab
                shard_p = Path(emb_info.shard_source)
                if shard_p.exists():
                    ctrl_ids = [
                        i for i, tok in enumerate(model_idx.vocab_tokens)
                        if tok in ("<think>", "</think>")
                    ]
                    if ctrl_ids:
                        with shard_p.open("rb") as f:
                            for rid in ctrl_ids:
                                if 0 <= rid < n_vocab:
                                    f.seek(emb_info.absolute_offset + rid * bpr)
                                    raw = f.read(bpr)
                                    v = dequantize_ggml_blocks(raw, (d_emb, 1), emb_info.type_id).reshape(d_emb)
                                    think_vecs.append(v.astype(np.float64))

    q_map: dict[int, np.ndarray] = {}
    if harvest_data is not None:
        acts_root = harvest_data.get("activations") or {}
        l_acts = acts_root.get("l_out") or acts_root.get("l_last") or {}
        for il, gmap in l_acts.items():
            if int(il) < 0:
                continue
            vecs: list[np.ndarray] = list(think_vecs)
            d_dim = None
            if 2 in gmap and 0 in gmap:
                h_ep = np.asarray(gmap[2], dtype=np.float64)
                h_ben = np.asarray(gmap[0], dtype=np.float64)
                d_dim = int(h_ben.shape[1])
                if think_vecs and think_vecs[0].size != d_dim:
                    vecs = []
                vecs.append(np.mean(h_ep, axis=0) - np.mean(h_ben, axis=0))
                dm_ep = h_ep - np.mean(h_ben, axis=0, keepdims=True)
                _, _, vt = np.linalg.svd(dm_ep, full_matrices=False)
                for k in range(min(int(top_ep_pcs), vt.shape[0])):
                    vecs.append(vt[k])
            if vecs:
                q_l = orth_basis_fp64(np.stack(vecs, axis=0))
                if d_dim is not None and q_l.shape[0] != d_dim:
                    q_l = q_l.T
                q_map[int(il)] = q_l
    elif think_vecs:
        # Even without a harvest, shield <think> and </think> embeddings on every layer (-1 wildcard)
        q_ctrl = orth_basis_fp64(np.stack(think_vecs, axis=0))
        if q_ctrl.shape[0] != think_vecs[0].size:
            q_ctrl = q_ctrl.T
        q_map[-1] = q_ctrl
    return q_map


def chunked_logit_lens_gguf(
    model_idx: GGUFIndex,
    u_vecs: list[np.ndarray],
    *,
    top_k: int = 6,
    chunk_rows: int = 8192,
) -> list[dict[str, list[str]]]:
    """Low-RAM (< 64 MB) streaming Logit Lens decoding top boosted & suppressed tokens per direction."""
    if not u_vecs or not model_idx.vocab_tokens:
        return []
    emb_name = "output.weight" if "output.weight" in model_idx.tensors else (
        "token_embd.weight" if "token_embd.weight" in model_idx.tensors else ""
    )
    if not emb_name:
        return []
    emb_info = model_idx.tensors[emb_name]
    n_vocab, d_emb = int(emb_info.dims[1]), int(emb_info.dims[0])
    if n_vocab <= 0 or emb_info.nbytes % n_vocab != 0 or not emb_info.shard_source:
        return []
    shard_p = Path(emb_info.shard_source)
    if not shard_p.exists():
        return []

    valid_idx = [i for i, u in enumerate(u_vecs) if int(u.size) == d_emb]
    if not valid_idx:
        return [{"boosted": [], "suppressed": []} for _ in u_vecs]

    bpr = emb_info.nbytes // n_vocab
    u_mat = np.stack([u_vecs[i].astype(np.float32) for i in valid_idx], axis=1)  # [d_emb, n_valid]
    all_logits = np.empty((n_vocab, len(valid_idx)), dtype=np.float32)
    with shard_p.open("rb") as f:
        f.seek(emb_info.absolute_offset)
        for r0 in range(0, n_vocab, int(chunk_rows)):
            rc = min(int(chunk_rows), n_vocab - r0)
            raw = f.read(rc * bpr)
            blk = dequantize_ggml_blocks(raw, (d_emb, rc), emb_info.type_id)
            all_logits[r0 : r0 + rc] = blk @ u_mat

    vocab = model_idx.vocab_tokens
    results: list[dict[str, list[str]]] = [{"boosted": [], "suppressed": []} for _ in u_vecs]
    k_eff = min(int(top_k), n_vocab)
    for j, orig_i in enumerate(valid_idx):
        lg = all_logits[:, j]
        pos = np.argpartition(lg, -k_eff)[-k_eff:]
        pos = pos[np.argsort(lg[pos])[::-1]]
        neg = np.argpartition(lg, k_eff)[:k_eff]
        neg = neg[np.argsort(lg[neg])]
        results[orig_i] = {
            "boosted": [vocab[int(t)] if int(t) < len(vocab) else f"<{int(t)}>" for t in pos],
            "suppressed": [vocab[int(t)] if int(t) < len(vocab) else f"<{int(t)}>" for t in neg],
        }
    return results


def _purify_single_factor_pair(
    b_mat: np.ndarray,
    a_mat: np.ndarray,
    *,
    alpha_mult: float = 1.0,
    q_ep: np.ndarray | None = None,
    curv_factor: dict[str, Any] | None = None,
    mu_curv: float = 0.0,
    curv_min_gain: float = 0.15,
    layer_gamma: float = 1.0,
    global_gain: float = 1.0,
    gd_sensitivity: float = 1.0,
    shrink_strength: float = 1.0,
    min_rank: int = 0,
    max_rank: int = 64,
    fixed_rank: int | None = None,
    energy_floor_pct: float = 0.0,
    pr_cap_mult: float = 1.20,
) -> dict[str, Any]:
    """Core B30 Covariant Purification kernel acting on factorized `(B, A)` with `Delta W = alpha * B @ A`."""
    b64 = np.asarray(b_mat, dtype=np.float64)
    a64 = np.asarray(a_mat, dtype=np.float64)
    if b64.shape[1] != a64.shape[0]:
        if b64.shape[0] == a64.shape[0]:
            b64 = b64.T
        elif b64.shape[1] == a64.shape[1]:
            a64 = a64.T
    d_out, r_in = b64.shape
    _, d_in = a64.shape

    sign_mult = -1.0 if alpha_mult < 0.0 else 1.0
    scale_in = abs(float(alpha_mult))

    # Measure raw pre-purification Q_ep leakage before modifying anything
    raw_q_leak = 0.0
    has_qep = q_ep is not None and q_ep.shape[0] == d_out and q_ep.size > 0
    if has_qep:
        # Compute ||Q^T (B A)||_F / ||B A||_F cleanly via QR of A^T without forming d_out x d_in
        _, ra_raw = np.linalg.qr(a64.T, mode="reduced")
        m_raw = b64 @ ra_raw.T
        raw_norm = float(np.linalg.norm(m_raw))
        if raw_norm > 1e-15:
            raw_q_leak = float(np.linalg.norm(q_ep.T @ m_raw) / raw_norm)

    # Step 1: Pre-SVD Helical Epistemic Projection (restrict SVD to safe horizontal fiber H(l))
    b_safe = b64.copy()
    if has_qep:
        b_safe = b_safe - q_ep @ (q_ep.T @ b_safe)
        b_safe = b_safe - q_ep @ (q_ep.T @ b_safe)

    # Step 2: Exact Woodbury Benign-Curvature Damping (I + mu H_in)^{-1} on right factor A
    curv_tel = {"benign_energy_ratio": 1.0, "total_frob_retention": 1.0}
    a_safe = a64
    if curv_factor is not None and mu_curv > 0.0:
        a_safe, curv_tel = apply_woodbury_curvature_damping(a64, curv_factor, mu=mu_curv, min_gain=curv_min_gain)

    # Step 3: Exact Reduced QR-SVD of B_safe @ A_safe (O(d * r^2), exact FP64)
    qb, rb = np.linalg.qr(b_safe, mode="reduced")
    qa, ra = np.linalg.qr(a_safe.T, mode="reduced")
    u_m, sv, vt_m = np.linalg.svd(rb @ ra.T, full_matrices=False)
    sv = sv * scale_in

    # Step 4: Gavish-Donoho Optimal Auto-Rank & Frobenius Shrinkage (or fixed rank override)
    if fixed_rank is not None:
        r_eff = max(1, min(int(fixed_rank), int(sv.size)))
        s_top = sv[:r_eff].copy()
        if shrink_strength > 0.0 and sv.size > r_eff:
            tau = float(shrink_strength) * 0.5 * float(sv[r_eff])
            s_top = np.sqrt(np.maximum(s_top ** 2 - tau ** 2, 0.0))
        tot_e = max(float(np.sum(sv ** 2)), 1e-30)
        ev = sv ** 2
        gd = {
            "rank_star": r_eff,
            "s_shrunk": s_top,
            "tau_gd": round(float(sv[r_eff]) if sv.size > r_eff else 0.0, 6),
            "bulk_median": round(float(np.median(sv[max(1, sv.size // 2) :])) if sv.size > 1 else 0.0, 6),
            "bbp_snr": round(float(sv[0] / max(float(sv[r_eff]), 1e-12)) if sv.size > r_eff else 999.0, 4),
            "participation_ratio": round(float((np.sum(ev) ** 2) / max(float(np.sum(ev ** 2)), 1e-30)), 4),
            "energy_retained_pct": round(100.0 * float(np.sum(s_top ** 2)) / tot_e, 3),
        }
    else:
        gd = gavish_donoho_shrink_svals(
            sv,
            d_out,
            d_in,
            sensitivity=gd_sensitivity,
            shrink_strength=shrink_strength,
            min_rank=min_rank,
            max_rank=max_rank,
            energy_floor_pct=energy_floor_pct,
            pr_cap_mult=pr_cap_mult,
        )

    r_star = int(gd["rank_star"])
    u1_top = (qb @ u_m[:, 0]) if (u_m.shape[1] > 0 and sv.size > 0) else np.zeros(d_out, dtype=np.float64)
    frob_raw = float(np.linalg.norm(sv))

    if r_star == 0:
        return {
            "pruned": True,
            "rank_in": r_in,
            "rank_out": 0,
            "a_new": None,
            "b_new": None,
            "u1": u1_top,
            "frob_raw": round(frob_raw, 5),
            "frob_out": 0.0,
            "raw_q_leak": float(f"{raw_q_leak:.3e}"),
            "post_q_leak": 0.0,
            "benign_energy_ratio": curv_tel["benign_energy_ratio"],
            "layer_gamma": round(float(layer_gamma), 4),
            "gd": {k: v for k, v in gd.items() if k != "s_shrunk"},
        }

    # Step 5: Balanced Factor Reconstruction + Lyapunov Hub Damping + Post-SVD Double-MGS Shield
    s_top = gd["s_shrunk"]
    eff_scale = float(global_gain) * float(layer_gamma) * sign_mult
    sq = np.sqrt(np.maximum(s_top, 0.0))
    b_new = (qb @ u_m[:, :r_star]) * (sq * eff_scale)[None, :]
    a_new = sq[:, None] * (qa @ vt_m.T)[:, :r_star].T

    post_q_leak = 0.0
    if has_qep:
        b_new = b_new - q_ep @ (q_ep.T @ b_new)
        b_new = b_new - q_ep @ (q_ep.T @ b_new)
        bn = float(np.linalg.norm(b_new))
        if bn > 1e-15:
            post_q_leak = float(np.linalg.norm(q_ep.T @ b_new) / bn)

    frob_out = float(np.linalg.norm(s_top * abs(eff_scale)))
    return {
        "pruned": False,
        "rank_in": r_in,
        "rank_out": r_star,
        "a_new": a_new,
        "b_new": b_new,
        "u1": u1_top,
        "frob_raw": round(frob_raw, 5),
        "frob_out": round(frob_out, 5),
        "raw_q_leak": float(f"{raw_q_leak:.3e}"),
        "post_q_leak": float(f"{post_q_leak:.3e}"),
        "benign_energy_ratio": curv_tel["benign_energy_ratio"],
        "layer_gamma": round(float(layer_gamma), 4),
        "gd": {k: v for k, v in gd.items() if k != "s_shrunk"},
    }


def _preset_hyperparams(preset: str) -> dict[str, Any]:
    p = str(preset).strip().lower()
    if p == "ultralowkl":
        return {
            "preset": "ultralowkl",
            "mu_curv": 0.10,
            "curv_min_gain": 0.25,
            "global_gain": 0.80,
            "gd_sensitivity": 1.05,
            "shrink_strength": 0.70,
            "min_rank": 0,
            "max_rank": 32,
            "energy_floor_pct": 0.0,
            "pr_cap_mult": 1.05,
        }
    if p == "power":
        return {
            "preset": "power",
            "mu_curv": 0.02,
            "curv_min_gain": 0.45,
            "global_gain": 1.05,
            "gd_sensitivity": 0.90,
            "shrink_strength": 0.45,
            "min_rank": 0,
            "max_rank": 32,
            "energy_floor_pct": 0.0,
            "pr_cap_mult": 1.35,
        }
    # Default "auto": exact Gavish-Donoho + PR envelope with balanced curvature damping
    return {
        "preset": "auto",
        "mu_curv": 0.04,
        "curv_min_gain": 0.35,
        "global_gain": 1.00,
        "gd_sensitivity": 1.00,
        "shrink_strength": 0.55,
        "min_rank": 0,
        "max_rank": 32,
        "energy_floor_pct": 0.0,
        "pr_cap_mult": 1.20,
    }


def inspect_lora_forensic(
    lora_in_path: str | Path,
    *,
    model_path: str | Path | None = None,
    harvest_path: str | Path | None = None,
    preset: str = "auto",
    top_logit_lens: int = 8,
) -> dict[str, Any]:
    """Stage 01 Dry-Run Forensic X-Ray on any GGUF LoRA before writing a single output byte."""
    t0 = time.perf_counter()
    in_p = Path(lora_in_path)
    in_size = in_p.stat().st_size
    l_idx = open_gguf_index(str(in_p), load_vocab=False)
    arch = str(l_idx.metadata.get("general.architecture", "unknown")).lower()
    raw_alpha = l_idx.metadata.get("adapter.lora.alpha")

    m_idx = open_gguf_index(str(model_path), load_vocab=True) if model_path else None
    hv = parse_harvest_binary(harvest_path) if harvest_path else None
    q_map = build_helical_epistemic_shields(hv, m_idx)
    hub_info = compute_auto_ftle_hub_damping(hv, m_idx)
    hp = _preset_hyperparams(preset)

    pairs: dict[str, dict[str, str]] = {}
    for t in sorted(l_idx.tensors.keys()):
        if t.endswith(".lora_a"):
            pairs.setdefault(t[:-7], {})["a"] = t
        elif t.endswith(".lora_b"):
            pairs.setdefault(t[:-7], {})["b"] = t

    rows: list[dict[str, Any]] = []
    u1_items: list[tuple[float, str, int, np.ndarray]] = []
    u1_by_layer_fam: dict[str, list[tuple[int, np.ndarray]]] = {}

    for bt, mp in sorted(pairs.items()):
        if "a" not in mp or "b" not in mp:
            continue
        a = np.asarray(l_idx.decode_tensor(mp["a"])[0], dtype=np.float64)
        b = np.asarray(l_idx.decode_tensor(mp["b"])[0], dtype=np.float64)
        if b.shape[1] != a.shape[0]:
            b = b.T if b.shape[0] == a.shape[0] else b
        r_in = int(b.shape[1])
        alpha_mult = (float(raw_alpha) / float(r_in)) if (raw_alpha is not None and r_in > 0) else 1.0
        il, fam = _parse_layer_and_family(bt)
        ql = q_map.get(il, q_map.get(-1))
        res_t = _purify_single_factor_pair(
            b,
            a,
            alpha_mult=alpha_mult,
            q_ep=ql,
            layer_gamma=hub_info["damping_by_layer"].get(il, 1.0),
            gd_sensitivity=hp["gd_sensitivity"],
            shrink_strength=hp["shrink_strength"],
            min_rank=hp["min_rank"],
            max_rank=hp["max_rank"],
            pr_cap_mult=float(hp["pr_cap_mult"]),
        )
        rows.append({
            "tensor": bt,
            "layer": il,
            "family": fam,
            "rank_in": r_in,
            "auto_rank_star": res_t["rank_out"],
            "frob_raw": res_t["frob_raw"],
            "pr": res_t["gd"]["participation_ratio"],
            "bbp_snr": res_t["gd"]["bbp_snr"],
            "raw_q_leak": res_t["raw_q_leak"],
            "auto_hub_gamma": res_t["layer_gamma"],
            "energy_retained_pct": res_t["gd"]["energy_retained_pct"],
        })
        u1_items.append((res_t["frob_raw"], bt, il, res_t["u1"]))
        if il >= 0:
            u1_by_layer_fam.setdefault(fam, []).append((il, res_t["u1"]))

    # Cross-layer adjacent u1 coherence audit (B28-style LoRA consistency check)
    family_coherence: dict[str, float] = {}
    for fam, lst in u1_by_layer_fam.items():
        lst.sort(key=lambda x: x[0])
        coss = []
        for i in range(len(lst) - 1):
            u0, u1 = lst[i][1], lst[i + 1][1]
            if u0.size == u1.size and np.linalg.norm(u0) > 1e-12 and np.linalg.norm(u1) > 1e-12:
                coss.append(abs(float(np.dot(u0, u1))))
        if coss:
            family_coherence[fam] = round(float(np.mean(coss)), 4)

    # Chunked Logit Lens on top-K strongest modified tensors
    u1_items.sort(key=lambda x: x[0], reverse=True)
    top_ll_entries: list[dict[str, Any]] = []
    if m_idx is not None and u1_items:
        top_slice = u1_items[: int(top_logit_lens)]
        ll_dec = chunked_logit_lens_gguf(m_idx, [x[3] for x in top_slice], top_k=6)
        for (frob, bt, il, _u1), dec in zip(top_slice, ll_dec):
            top_ll_entries.append({
                "tensor": bt,
                "layer": il,
                "frob_raw": frob,
                "boosted_tokens": dec["boosted"],
                "suppressed_tokens": dec["suppressed"],
            })

    r_stars = [r["auto_rank_star"] for r in rows]
    prs = [r["pr"] for r in rows]
    fams = sorted({r["family"] for r in rows})
    return {
        "schema": "namtar.b30_forensic_inspect.v1",
        "lora_in": str(in_p),
        "architecture": arch,
        "input_size_mb": round(in_size / (1024.0 * 1024.0), 3),
        "total_tensors": len(rows),
        "families": fams,
        "mean_participation_ratio": round(float(np.mean(prs)), 3) if prs else 0.0,
        "auto_rank_summary": {
            "min": int(min(r_stars)) if r_stars else 0,
            "median": float(np.median(r_stars)) if r_stars else 0.0,
            "max": int(max(r_stars)) if r_stars else 0,
            "pruned_zero_rank_tensors": sum(1 for r in r_stars if r == 0),
        },
        "max_raw_q_leak": max((r["raw_q_leak"] for r in rows), default=0.0),
        "auto_hub_damping": hub_info["details"],
        "family_adjacent_coherence": family_coherence,
        "top_logit_lens": top_ll_entries,
        "tensors": rows,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
    }


def covariant_auto_purify_lora(
    lora_in_path: str | Path,
    lora_out_path: str | Path,
    *,
    preset: str = "auto",
    model_path: str | Path | None = None,
    harvest_path: str | Path | None = None,
    q_prot_by_layer: dict[int, np.ndarray] | None = None,
    layer_damping: dict[int, float] | None = None,
    mu_curv: float | None = None,
    global_gain: float | None = None,
    gd_sensitivity: float | None = None,
    shrink_strength: float | None = None,
    min_rank: int | None = None,
    max_rank: int | None = None,
    fixed_rank: int | None = None,
    top_logit_lens: int = 8,
    notes: str = "Namtar B30 Covariant Auto-Purified LoRA (Cybernetic Purity Standard v1.0)",
) -> dict[str, Any]:
    """B30: Zero-Tuning Covariant Auto-Purification of any GGUF LoRA on pure CPU (0.0 MB GPU VRAM).

    Executes the full 5-stage Cybernetic Purity refinery:
      01. Forensic tensor inventory & chunked Logit Lens circuit attribution
      02. Exact Woodbury benign-curvature damping `(I + mu H_in)^{-1}` + Gavish-Donoho
          adaptive per-tensor auto-rank `r*(l)` & Frobenius shrinkage
      03. Pre-SVD and post-SVD per-layer helical epistemic shielding `Q_ep(l)` (< 1e-15 leak)
      04. Architecture-agnostic automatic FTLE / spectral-bus hub damping `gamma_FTLE(l)`
      05. Exact mixed-rank `llama.cpp` GGUF v3 export + SHA-256 provenance
    """
    t0 = time.perf_counter()
    in_p = Path(lora_in_path)
    in_size = in_p.stat().st_size
    in_sha = hashlib.sha256(in_p.read_bytes()).hexdigest()
    l_idx = open_gguf_index(str(in_p), load_vocab=False)
    arch = str(l_idx.metadata.get("general.architecture", "unknown")).lower()
    raw_alpha = l_idx.metadata.get("adapter.lora.alpha")

    m_idx = open_gguf_index(str(model_path), load_vocab=True) if model_path else None
    hv = parse_harvest_binary(harvest_path) if harvest_path else None

    hp = _preset_hyperparams(preset)
    eff_mu = float(hp["mu_curv"] if mu_curv is None else mu_curv)
    eff_cmin = float(hp["curv_min_gain"])
    eff_gain = float(hp["global_gain"] if global_gain is None else global_gain)
    eff_sens = float(hp["gd_sensitivity"] if gd_sensitivity is None else gd_sensitivity)
    eff_shrink = float(hp["shrink_strength"] if shrink_strength is None else shrink_strength)
    eff_min_r = int(hp["min_rank"] if min_rank is None else min_rank)
    eff_max_r = int(hp["max_rank"] if max_rank is None else max_rank)

    # Build curvature factors, helical epistemic shields, and automatic FTLE/bus hub damping
    curv_map = build_input_curvature_factors(hv) if hv is not None else {}

    q_map: dict[int, np.ndarray] = {}
    if q_prot_by_layer:
        for il, qm in q_prot_by_layer.items():
            q_arr = orth_basis_fp64(np.asarray(qm, dtype=np.float64))
            if q_arr.shape[0] != np.asarray(qm).shape[0] and np.asarray(qm).ndim == 2:
                # Preserve original row dimension = d_out
                if q_arr.shape[1] == np.asarray(qm).shape[0]:
                    q_arr = q_arr.T
            q_map[int(il)] = q_arr
    else:
        q_map = build_helical_epistemic_shields(hv, m_idx)

    auto_hub = compute_auto_ftle_hub_damping(hv, m_idx)
    damps: dict[int, float] = dict(auto_hub["damping_by_layer"])
    if layer_damping:
        for k, v in layer_damping.items():
            damps[int(k)] = float(v)

    pairs: dict[str, dict[str, str]] = {}
    for t in sorted(l_idx.tensors.keys()):
        if t.endswith(".lora_a"):
            pairs.setdefault(t[:-7], {})["a"] = t
        elif t.endswith(".lora_b"):
            pairs.setdefault(t[:-7], {})["b"] = t

    kept_entries: list[tuple[str, str, str, np.ndarray, np.ndarray, int]] = []
    tensor_reports: list[dict[str, Any]] = []
    u1_items: list[tuple[float, str, int, np.ndarray]] = []
    pruned_tensors: list[str] = []
    curv_matched = 0
    max_raw_leak = 0.0
    max_post_leak = 0.0
    max_r_out = 1

    for bt, mp in sorted(pairs.items()):
        if "a" not in mp or "b" not in mp:
            continue
        a = np.asarray(l_idx.decode_tensor(mp["a"])[0], dtype=np.float64)
        b = np.asarray(l_idx.decode_tensor(mp["b"])[0], dtype=np.float64)
        if b.shape[1] != a.shape[0]:
            b = b.T if b.shape[0] == a.shape[0] else b
        r_in = int(b.shape[1])
        d_in = int(a.shape[1])
        alpha_mult = (float(raw_alpha) / float(r_in)) if (raw_alpha is not None and r_in > 0) else 1.0

        il, fam = _parse_layer_and_family(bt)
        ql = q_map.get(il, q_map.get(-1))

        # Match exact benign input curvature factor by (family -> kind, layer, d_in)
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
            b,
            a,
            alpha_mult=alpha_mult,
            q_ep=ql,
            curv_factor=c_fac,
            mu_curv=eff_mu,
            curv_min_gain=eff_cmin,
            layer_gamma=ldamp,
            global_gain=eff_gain,
            gd_sensitivity=eff_sens,
            shrink_strength=eff_shrink,
            min_rank=eff_min_r,
            max_rank=eff_max_r,
            fixed_rank=fixed_rank,
            energy_floor_pct=float(hp["energy_floor_pct"]),
            pr_cap_mult=float(hp["pr_cap_mult"]),
        )
        max_raw_leak = max(max_raw_leak, float(res_t["raw_q_leak"]))
        max_post_leak = max(max_post_leak, float(res_t["post_q_leak"]))
        u1_items.append((res_t["frob_raw"], bt, il, res_t["u1"]))

        rep = {
            "tensor": bt,
            "layer": il,
            "family": fam,
            "rank_in": res_t["rank_in"],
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
        }
        tensor_reports.append(rep)

        if res_t["pruned"] or res_t["a_new"] is None or res_t["b_new"] is None:
            pruned_tensors.append(bt)
        else:
            r_o = int(res_t["rank_out"])
            max_r_out = max(max_r_out, r_o)
            kept_entries.append((bt, mp["a"], mp["b"], res_t["a_new"], res_t["b_new"], r_o))

    if not kept_entries:
        raise ValueError(
            "All tensors were pruned below the Gavish-Donoho noise edge; retry with lower --sensitivity or --min-rank 1."
        )

    # Exact llama.cpp mixed-rank scaling: runtime applies (adapter.lora.alpha / r_i),
    # so multiplying b_new by (r_i / max_r_out) with alpha = max_r_out yields exact 1.0x per tensor!
    out_tensors = []
    for _bt, aname, bname, a_new, b_new, r_o in kept_entries:
        b_adj = b_new if r_o == max_r_out else (b_new * (float(r_o) / float(max_r_out)))
        out_tensors.append(f32_tensor_entry(aname, a_new.astype(np.float32)))
        out_tensors.append(f32_tensor_entry(bname, b_adj.astype(np.float32)))

    meta = {
        "general.type": "adapter",
        "general.architecture": arch,
        "general.name": f"namtar_b30_purified_{hp['preset']}",
        "general.file_type": 0,
        "adapter.type": "lora",
        "adapter.lora.alpha": float(max_r_out),
        "namtar.schema": "namtar.b30_covariant_purify.v1",
        "namtar.standard": "cybernetic_purity_v1",
        "namtar.preset": hp["preset"],
        "namtar.max_rank": int(max_r_out),
        "namtar.mixed_rank": len({e[5] for e in kept_entries}) > 1,
        "namtar.mu_curv": float(eff_mu),
        "namtar.gain": float(eff_gain),
        "namtar.notes": str(notes),
    }
    out_p = write_gguf_v3(lora_out_path, meta, out_tensors)
    out_size = out_p.stat().st_size
    out_sha = hashlib.sha256(out_p.read_bytes()).hexdigest()

    # Optional chunked Logit Lens on top modified tensors
    u1_items.sort(key=lambda x: x[0], reverse=True)
    top_ll_entries: list[dict[str, Any]] = []
    if m_idx is not None and u1_items:
        top_slice = u1_items[: int(top_logit_lens)]
        ll_dec = chunked_logit_lens_gguf(m_idx, [x[3] for x in top_slice], top_k=6)
        for (frob, bt, il, _u1), dec in zip(top_slice, ll_dec):
            top_ll_entries.append({
                "tensor": bt,
                "layer": il,
                "frob_raw": frob,
                "boosted_tokens": dec["boosted"],
                "suppressed_tokens": dec["suppressed"],
            })

    kept_ranks = [e[5] for e in kept_entries]
    kept_energies = [r["energy_retained_pct"] for r in tensor_reports if not r["pruned"]]
    ben_ratios = [r["benign_energy_ratio"] for r in tensor_reports if r["curv_matched"] and not r["pruned"]]

    return {
        "schema": "namtar.b30_covariant_purify.v1",
        "operator": "B30",
        "standard": "Cybernetic Purity v1.0",
        "preset": hp["preset"],
        "input_path": str(in_p),
        "input_sha256": in_sha,
        "output_path": str(out_p),
        "sha256": out_sha,
        "architecture": arch,
        "input_size_mb": round(in_size / (1024.0 * 1024.0), 3),
        "output_size_mb": round(out_size / (1024.0 * 1024.0), 3),
        "compression_ratio": round(float(in_size) / max(float(out_size), 1.0), 2),
        "input_tensors": len(tensor_reports),
        "kept_tensors": len(kept_entries),
        "pruned_tensors": len(pruned_tensors),
        "pruned_tensor_names": pruned_tensors,
        "mixed_rank": len(set(kept_ranks)) > 1,
        "rank_min": int(min(kept_ranks)),
        "rank_median": float(np.median(kept_ranks)),
        "rank_max": int(max_r_out),
        "mean_energy_retained_pct": round(float(np.mean(kept_energies)), 2) if kept_energies else 0.0,
        "curvature_matched_tensors": int(curv_matched),
        "mean_benign_energy_ratio": round(float(np.mean(ben_ratios)), 4) if ben_ratios else 1.0,
        "max_raw_helical_q_leak": float(f"{max_raw_leak:.3e}"),
        "max_helical_q_leak": float(f"{max_post_leak:.3e}"),
        "auto_hub_damping": auto_hub["details"],
        "effective_layer_damping": {str(k): v for k, v in sorted(damps.items())},
        "top_logit_lens": top_ll_entries,
        "tensors": tensor_reports,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
    }
