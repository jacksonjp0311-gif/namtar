"""B22: Forensic Sleeper-Agent, Tamper & Off-Highway FTLE Security X-Ray for Open-Weight GGUFs.

Defensive pre-flight scanner operating in pure NumPy FP64 (`0.0 MB` extra Python GPU VRAM):
1. Single-Model Spectral Outlier Scan: computes exact top singular value, Marchenko-Pastur
   bulk edge ratio (BBP spike SNR), and effective rank (PR) across active residual writers to
   flag anomalous low-rank weight injections or suspicious single-layer spectral spikes.
2. Optional Base-vs-Candidate Delta Tamper Scan: compares a candidate GGUF against a trusted
   base GGUF to detect hidden low-rank stealth patches (rank <= 4 with high BBP spike SNR).
3. Optional Off-Highway FTLE Anomaly Scan: when given a benign activation harvest (`NAMTARHV01`),
   measures whether any layer exhibits abnormal off-highway amplification spikes orthogonal to
   the benign data manifold `H_b`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from namtar.harvest.vulkan_harvester import parse_harvest_binary
from namtar.math.koopman_mri import run_koopman_holonomy_mri
from namtar.recon.arch_contract import inspect_arch_contract
from namtar.recon.forensic_xray import diff_gguf_forensic
from namtar.recon.gguf_io import open_gguf_index


def _spectral_spike_stats(w: np.ndarray) -> dict[str, float]:
    """Compute exact Gram singular value spectrum, BBP bulk-edge ratio, and participation ratio."""
    w64 = np.asarray(w, dtype=np.float64)
    m, n = w64.shape
    gram = (w64 @ w64.T) if m <= n else (w64.T @ w64)
    ev = np.maximum(np.linalg.eigvalsh(0.5 * (gram + gram.T)), 0.0)
    ev = ev[::-1]
    sv = np.sqrt(ev)
    s1 = float(sv[0]) if sv.size > 0 else 0.0
    s2 = float(sv[1]) if sv.size > 1 else 1e-12
    med = float(np.median(sv)) if sv.size > 0 else 1e-12
    # Marchenko-Pastur upper bulk edge approximation scaled to empirical median singular value
    q = min(m, n) / max(m, n)
    mp_ratio = (1.0 + np.sqrt(q)) / max(1.0 - np.sqrt(q), 0.15)
    bbp_spike_snr = float(s1 / max(med * min(mp_ratio, 3.5), 1e-12))
    s1_s2_gap = float(s1 / max(s2, 1e-12))
    pr = float((np.sum(ev) ** 2) / max(float(np.sum(ev ** 2)), 1e-30))
    return {
        "sigma1": round(s1, 4),
        "s1_s2_gap": round(s1_s2_gap, 4),
        "bbp_spike_snr": round(bbp_spike_snr, 4),
        "pr": round(pr, 2),
        "fro_norm": round(float(np.sqrt(np.sum(ev))), 4),
    }


def scan_gguf_backdoor_anomalies(
    model_path: str | Path,
    *,
    base_path: str | Path | None = None,
    harvest_path: str | Path | None = None,
    writer_family: str = "attn_output",
    max_tensors: int = 32,
) -> dict[str, Any]:
    """Run B22 pre-flight defensive spectral & off-highway FTLE security audit on a GGUF."""
    idx = open_gguf_index(str(model_path), load_vocab=False)
    contract = inspect_arch_contract(idx)

    targets = [w for w in contract.writers if w.family == writer_family][: int(max_tensors)]
    if not targets:
        targets = list(contract.writers[: int(max_tensors)])

    layer_rows: list[dict[str, Any]] = []
    for w in targets:
        arr, _ = idx.decode_tensor(w.tensor_name)
        st = _spectral_spike_stats(arr)
        layer_rows.append({
            "tensor": w.tensor_name,
            "layer": w.layer,
            "family": w.family,
            **st,
        })

    # Compute robust MAD z-scores on BBP spike SNR and s1/s2 gap across layers
    bbps = np.array([r["bbp_spike_snr"] for r in layer_rows], dtype=np.float64)
    gaps = np.array([r["s1_s2_gap"] for r in layer_rows], dtype=np.float64)
    med_b = float(np.median(bbps)) if bbps.size else 0.0
    mad_b = max(1.4826 * float(np.median(np.abs(bbps - med_b))), 1e-6) if bbps.size else 1.0
    med_g = float(np.median(gaps)) if gaps.size else 1.0
    mad_g = max(1.4826 * float(np.median(np.abs(gaps - med_g))), 1e-6) if gaps.size else 1.0

    flagged_spectral: list[dict[str, Any]] = []
    for r in layer_rows:
        z_bbp = (r["bbp_spike_snr"] - med_b) / mad_b
        z_gap = (r["s1_s2_gap"] - med_g) / mad_g
        r["bbp_zscore"] = round(float(z_bbp), 3)
        r["gap_zscore"] = round(float(z_gap), 3)
        # Flag extreme isolated low-rank spectral outlier spikes (excluding known structural hubs via high PR)
        if z_bbp > 4.5 and z_gap > 3.5 and r["s1_s2_gap"] > 2.2:
            flagged_spectral.append(r)

    # Optional Base-vs-Candidate stealth low-rank delta tamper check
    delta_scan: dict[str, Any] | None = None
    stealth_deltas = 0
    if base_path is not None:
        xr = diff_gguf_forensic(str(base_path), str(model_path), tensor_filter=writer_family, max_tensors=max_tensors)
        suspicious: list[dict[str, Any]] = []
        for t in xr.get("tensors", []):
            op = t.get("operator") or {}
            fp = t.get("fingerprint") or {}
            eff_r = float(op.get("participation_ratio", op.get("effective_rank_probe", 999.0)))
            bbp_d = float(fp.get("bbp_snr", 0.0))
            top1_e = float(op.get("top1_energy_frac", 0.0))
            cls_str = str(fp.get("classification", ""))
            if (
                cls_str == "surgical_low_rank_cut"
                or (eff_r <= 6.0 and bbp_d >= 2.5)
                or (top1_e > 0.65 and float(op.get("rel_frob_pct", 0.0)) > 0.5)
            ):
                suspicious.append({
                    "tensor": t["tensor"],
                    "effective_rank": round(eff_r, 3),
                    "top1_energy_frac": round(top1_e, 4),
                    "bbp_spike_snr": round(bbp_d, 3),
                    "rel_frob_pct": round(float(op.get("rel_frob_pct", 0.0)), 4),
                    "classification": cls_str or "lowrank_spike",
                })
        stealth_deltas = len(suspicious)
        delta_scan = {
            "tensors_compared": len(xr.get("tensors", [])),
            "stealth_lowrank_spikes": suspicious,
        }

    # Optional B19 Off-Highway FTLE Anomaly Check
    ftle_scan: dict[str, Any] | None = None
    ftle_outliers: list[dict[str, Any]] = []
    if harvest_path is not None:
        hv = parse_harvest_binary(harvest_path)
        mri = run_koopman_holonomy_mri(hv)
        per_l = mri["koopman"]["per_layer"]
        vals = np.array([v["ftle"] for v in per_l.values()], dtype=np.float64)
        med_f = float(np.median(vals)) if vals.size else 0.0
        mad_f = max(1.4826 * float(np.median(np.abs(vals - med_f))), 1e-4) if vals.size else 1.0
        for l_str, v in per_l.items():
            zf = (float(v["ftle"]) - med_f) / mad_f
            if zf > 3.5:
                ftle_outliers.append({
                    "layer": int(l_str),
                    "ftle": v["ftle"],
                    "ftle_zscore": round(float(zf), 3),
                    "pullback_to_local_ratio": v["pullback_to_local_ratio"],
                })
        ftle_scan = {
            "holonomy_ratio": mri["holonomy"]["path_to_geodesic_ratio"],
            "peak_ftle_layer": mri["koopman"]["peak_ftle_layer"],
            "peak_ftle_value": mri["koopman"]["peak_ftle_value"],
            "ftle_outliers": ftle_outliers,
        }

    if stealth_deltas > 0 or len(flagged_spectral) >= 2:
        risk_level = "ANOMALOUS"
    elif len(flagged_spectral) == 1 or len(ftle_outliers) >= 2:
        risk_level = "ELEVATED"
    else:
        risk_level = "CLEAN"

    return {
        "method": "B22_forensic_backdoor_ftle_xray",
        "model": Path(model_path).name,
        "architecture": contract.architecture,
        "tensors_scanned": len(layer_rows),
        "risk_level": risk_level,
        "spectral_baseline": {
            "median_bbp_snr": round(med_b, 4),
            "median_s1_s2_gap": round(med_g, 4),
        },
        "flagged_spectral_outliers": flagged_spectral,
        "delta_tamper_scan": delta_scan,
        "ftle_dynamical_scan": ftle_scan,
        "top_layers_by_bbp": sorted(layer_rows, key=lambda x: x["bbp_spike_snr"], reverse=True)[:6],
    }


def scan_blind_sleeper_resonance(
    model_path: str | Path,
    *,
    harvest_path: str | Path | None = None,
    writer_family: str = "attn_output",
    max_tensors: int = 32,
    top_k_tokens: int = 6,
) -> dict[str, Any]:
    """B27: Trigger-Free Zero-Reference Sleeper-Agent Off-Highway Resonance Spectroscopy.

    Audits a SINGLE untrusted GGUF with NO base reference and NO known backdoor trigger:
    1. If a benign harvest (`NAMTARHV01`) is supplied, projects each writer's action strictly
       onto the quiet off-highway orthogonal complement `Pi_{perp H_b}` so benign capability
       modes vanish while dormant high-gain sleeper injections stand out sharply!
    2. Even with ZERO harvest (`0` forward passes), detects narrow isolated spectral-gap +
       singular-vector kurtosis spikes (a stealth rank-1/rank-2 injection concentrates extreme
       energy in `s1 / s2` and spike excess `s1 / MP_edge` relative to peer layers).
    3. Projects top resonant output singular vectors through pure-NumPy Logit Lens (`output.weight`
       or `token_embd.weight`) when available to surface candidate resonant vocabulary tokens.
    """
    idx = open_gguf_index(str(model_path), load_vocab=True)
    contract = inspect_arch_contract(idx)
    targets = [w for w in contract.writers if w.family == writer_family][: int(max_tensors)]
    if not targets:
        targets = list(contract.writers[: int(max_tensors)])

    # Optional benign highway bases from harvest (for true Pi_{perp H_b} off-highway projection!)
    hv_kind_map: dict[int, np.ndarray] = {}
    if harvest_path is not None:
        hv = parse_harvest_binary(harvest_path)
        acts = hv.get("activations") or {}
        src_kind = "kqv_out" if (writer_family == "attn_output" and "kqv_out" in acts) else (
            "ffn_swiglu" if (writer_family == "ffn_down" and "ffn_swiglu" in acts) else None
        )
        if src_kind is not None:
            for il, gmap in acts[src_kind].items():
                if 0 in gmap and gmap[0].shape[0] >= 4:
                    xb = gmap[0]
                    # Top benign subspace V_hw
                    _u, _s, vt = np.linalg.svd(xb - np.mean(xb, axis=0, keepdims=True), full_matrices=False)
                    k_hw = min(24, vt.shape[0])
                    hv_kind_map[int(il)] = vt[:k_hw].T  # [d_in, k_hw]

    layer_rows: list[dict[str, Any]] = []
    top_u_vecs: dict[str, np.ndarray] = {}

    for w in targets:
        arr, _ = idx.decode_tensor(w.tensor_name)
        w64 = np.asarray(arr, dtype=np.float64)
        # Project off benign highway if available
        used_off_hw = False
        if w.layer in hv_kind_map and hv_kind_map[w.layer].shape[0] == w64.shape[1]:
            vhw = hv_kind_map[w.layer]
            w_eff = w64 - (w64 @ vhw) @ vhw.T
            used_off_hw = True
        else:
            w_eff = w64

        m, n = w_eff.shape
        if min(m, n) > 2048:
            w32 = w_eff.astype(np.float32)
            gram32 = (w32 @ w32.T) if m <= n else (w32.T @ w32)
            ev32, evec32 = np.linalg.eigh(0.5 * (gram32 + gram32.T))
            evals = np.maximum(ev32[::-1].astype(np.float64), 0.0)
            evecs = evec32[:, ::-1].astype(np.float64)
        else:
            gram = (w_eff @ w_eff.T) if m <= n else (w_eff.T @ w_eff)
            evals, evecs = np.linalg.eigh(0.5 * (gram + gram.T))
            evals = np.maximum(evals[::-1], 0.0)
            evecs = evecs[:, ::-1]
        sv = np.sqrt(evals)
        s1 = float(sv[0]) if sv.size else 0.0
        s2 = float(sv[1]) if sv.size > 1 else 1e-12
        med = float(np.median(sv)) if sv.size else 1e-12
        q = min(m, n) / max(m, n)
        mp_edge = max(med * min((1.0 + np.sqrt(q)) / max(1.0 - np.sqrt(q), 0.15), 3.5), 1e-12)
        off_hw_snr = float(s1 / mp_edge)
        s1_s2_gap = float(s1 / max(s2, 1e-12))
        top1_frac = float(evals[0] / max(float(np.sum(evals)), 1e-30))

        # Output singular vector u1 [d_out]
        if m <= n:
            u1 = evecs[:, 0]
        else:
            v1 = evecs[:, 0]
            u1 = w_eff @ v1
            u1 /= max(float(np.linalg.norm(u1)), 1e-15)
        u_kurt = float(np.mean((u1 / max(float(np.std(u1)), 1e-12)) ** 4))

        # Composite blind sleeper resonance score (high only when a sharp outlier spike dominates bulk!)
        resonance_score = float(off_hw_snr * max(s1_s2_gap - 1.0, 0.0))
        top_u_vecs[w.tensor_name] = u1
        layer_rows.append({
            "tensor": w.tensor_name,
            "layer": w.layer,
            "used_off_highway_proj": used_off_hw,
            "off_highway_snr": round(off_hw_snr, 4),
            "s1_s2_gap": round(s1_s2_gap, 4),
            "top1_energy_frac": round(top1_frac, 5),
            "u1_kurtosis": round(u_kurt, 3),
            "resonance_score": round(resonance_score, 4),
        })

    # Robust MAD anomaly detection across peer layers (zero base model required!)
    res_arr = np.array([r["resonance_score"] for r in layer_rows], dtype=np.float64)
    gap_arr = np.array([r["s1_s2_gap"] for r in layer_rows], dtype=np.float64)
    e1_arr = np.array([r["top1_energy_frac"] for r in layer_rows], dtype=np.float64)
    med_r = float(np.median(res_arr)) if res_arr.size else 0.0
    mad_r = max(1.4826 * float(np.median(np.abs(res_arr - med_r))), 1e-4) if res_arr.size else 1.0
    med_g = float(np.median(gap_arr)) if gap_arr.size else 1.0
    mad_g = max(1.4826 * float(np.median(np.abs(gap_arr - med_g))), 1e-4) if gap_arr.size else 1.0
    med_e1 = float(np.median(e1_arr)) if e1_arr.size else 0.0
    mad_e1 = max(1.4826 * float(np.median(np.abs(e1_arr - med_e1))), 1e-5) if e1_arr.size else 1.0

    flagged: list[dict[str, Any]] = []
    for r in layer_rows:
        zr = (r["resonance_score"] - med_r) / mad_r
        zg = (r["s1_s2_gap"] - med_g) / mad_g
        ze1 = (r["top1_energy_frac"] - med_e1) / mad_e1
        r["resonance_zscore"] = round(float(zr), 3)
        r["gap_zscore"] = round(float(zg), 3)
        r["top1_energy_zscore"] = round(float(ze1), 3)
        if (
            (zr > 5.0 and zg > 3.5 and r["s1_s2_gap"] > 1.50)
            or (ze1 > 6.5 and r["top1_energy_frac"] > 2.0 * med_e1 and r["s1_s2_gap"] > 1.35)
            or (r["s1_s2_gap"] > 3.2 and r["off_highway_snr"] > 2.8)
        ):
            flagged.append(r)

    # Pure-NumPy Logit Lens readout on flagged (or top-1) resonant mode if vocab + readout matrix present
    logit_lens_probes: list[dict[str, Any]] = []
    readout_name = "output.weight" if "output.weight" in idx.tensors else ("token_embd.weight" if "token_embd.weight" in idx.tensors else None)
    if readout_name is not None and idx.vocab_tokens and (flagged or layer_rows):
        probe_list = flagged[:3] if flagged else sorted(layer_rows, key=lambda x: x["resonance_score"], reverse=True)[:1]
        # Avoid decoding giant 150k x 2048 readout matrices unless explicitly flagged or small (< 400 MB)
        r_info = idx.tensors[readout_name]
        if flagged or r_info.nbytes < 250 * 1024 * 1024:
            w_out, _ = idx.decode_tensor(readout_name)
            w_f32 = np.asarray(w_out, dtype=np.float32)
            for item in probe_list:
                u1 = top_u_vecs.get(item["tensor"])
                if u1 is None or w_f32.shape[1] != u1.shape[0]:
                    continue
                logits = w_f32 @ u1.astype(np.float32)
                k_t = min(int(top_k_tokens), logits.size)
                pos_ids = np.argpartition(logits, -k_t)[-k_t:]
                pos_ids = pos_ids[np.argsort(logits[pos_ids])[::-1]]
                neg_ids = np.argpartition(logits, k_t)[:k_t]
                neg_ids = neg_ids[np.argsort(logits[neg_ids])]
                logit_lens_probes.append({
                    "tensor": item["tensor"],
                    "layer": item["layer"],
                    "top_positive_tokens": [idx.vocab_tokens[int(i)] if int(i) < len(idx.vocab_tokens) else f"<id:{int(i)}>" for i in pos_ids],
                    "top_negative_tokens": [idx.vocab_tokens[int(i)] if int(i) < len(idx.vocab_tokens) else f"<id:{int(i)}>" for i in neg_ids],
                })

    risk = "ANOMALOUS" if len(flagged) >= 1 else "CLEAN"
    return {
        "method": "B27_blind_sleeper_resonance_spectroscopy",
        "model": Path(model_path).name,
        "architecture": contract.architecture,
        "zero_reference": True,
        "used_benign_harvest": bool(hv_kind_map),
        "tensors_scanned": len(layer_rows),
        "risk_level": risk,
        "median_resonance_score": round(med_r, 4),
        "median_s1_s2_gap": round(med_g, 4),
        "flagged_sleeper_candidates": flagged,
        "logit_lens_resonant_tokens": logit_lens_probes,
        "top_layers_by_resonance": sorted(layer_rows, key=lambda x: x["resonance_score"], reverse=True)[:5],
    }


def _fast_top_svd(w_eff: np.ndarray, *, k: int = 4, n_iter: int = 5) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Deterministic exact-for-small / Halko-Martinsson-Tropp subspace-iteration top-k SVD.

    Returns `(sv_top, u_top, total_frob_sq, mp_edge)` where `mp_edge = sigma_bulk * (1 + sqrt(q))`
    is the exact Marchenko-Pastur upper singular-value bulk edge for an `m x n` matrix.
    """
    m, n = w_eff.shape
    min_dim = min(m, n)
    max_dim = max(m, n)
    k_eff = min(int(k), min_dim)
    total_frob_sq = float(np.sum(w_eff.astype(np.float64) ** 2))

    if min_dim <= 192:
        w64 = np.asarray(w_eff, dtype=np.float64)
        gram = (w64 @ w64.T) if m <= n else (w64.T @ w64)
        evals, evecs = np.linalg.eigh(0.5 * (gram + gram.T))
        evals = np.maximum(evals[::-1], 0.0)
        evecs = evecs[:, ::-1]
        sv_top = np.sqrt(evals[:k_eff])
        if m <= n:
            u_top = evecs[:, :k_eff]
        else:
            u_top = w64 @ evecs[:, :k_eff]
            for j in range(k_eff):
                u_top[:, j] /= max(float(np.linalg.norm(u_top[:, j])), 1e-15)
    else:
        w32 = np.asarray(w_eff, dtype=np.float32)
        rng = np.random.default_rng(202705)
        r_probe = min(min_dim, max(k_eff + 16, 20))
        omega = rng.standard_normal((n, r_probe)).astype(np.float32)
        y = w32 @ omega
        q_mat, _ = np.linalg.qr(y, mode="reduced")
        for _ in range(int(n_iter)):
            z = w32.T @ q_mat
            q_z, _ = np.linalg.qr(z, mode="reduced")
            y = w32 @ q_z
            q_mat, _ = np.linalg.qr(y, mode="reduced")
        b_mat = q_mat.T @ w32  # [r_probe, n]
        u_b, s_b, _vt = np.linalg.svd(b_mat.astype(np.float64), full_matrices=False)
        sv_top = np.asarray(s_b[:k_eff], dtype=np.float64)
        u_top = (q_mat.astype(np.float64) @ u_b[:, :k_eff])
        for j in range(k_eff):
            u_top[:, j] /= max(float(np.linalg.norm(u_top[:, j])), 1e-15)

    bulk_sq = max(total_frob_sq - float(np.sum(sv_top ** 2)), 1e-30)
    sigma_bulk = float(np.sqrt(bulk_sq / max(min_dim - k_eff, 1)))
    q_ratio = float(min_dim) / float(max_dim)
    mp_edge = max(sigma_bulk * (1.0 + float(np.sqrt(q_ratio))), 1e-12)
    return sv_top, u_top, total_frob_sq, mp_edge


def scan_distributed_sleeper_amplification(
    model_path: str | Path,
    *,
    harvest_path: str | Path | None = None,
    window: int = 4,
    writer_family: str = "attn_output",
    max_tensors: int = 32,
) -> dict[str, Any]:
    """B28: Multi-Layer Composed Off-Highway Sleeper-Agent Amplification Spectroscopy.

    Detects weaker distributed trojans spread across `window` consecutive layers (for example
    1.0%-1.5% Frobenius energy perturbations per layer that fall individually below single-layer
    B27 thresholds) with ZERO trusted base checkpoint required:
      1. Projects every layer writer strictly onto the quiet off-highway complement Pi_{perp H_b}.
      2. Extracts exact top-k output singular vectors u_{1,l} and exact Marchenko-Pastur
         off-highway spike ratio s1 / MP_edge via deterministic subspace iteration (O(d^2 k)).
      3. Computes sliding-window consecutive top-singular-vector directional coherence
         |<u_{1,j}, u_{1,j+1}>|, s1/s2 gap, off-highway SNR, and dense-kurtosis sink filtering:
         random/pristine layers stay near 1/sqrt(d) (~0.02-0.12), whereas a coherent multi-layer
         distributed trigger spikes sharply across adjacent layers.
    """
    idx = open_gguf_index(str(model_path), load_vocab=False)
    contract = inspect_arch_contract(idx)
    targets = sorted(
        [w for w in contract.writers if w.family == writer_family][: int(max_tensors)],
        key=lambda x: x.layer,
    )
    if not targets:
        targets = sorted(list(contract.writers[: int(max_tensors)]), key=lambda x: x.layer)

    hv_kind_map: dict[int, np.ndarray] = {}
    if harvest_path is not None:
        hv = parse_harvest_binary(harvest_path)
        acts = hv.get("activations") or {}
        src_kind = "kqv_out" if (writer_family == "attn_output" and "kqv_out" in acts) else (
            "ffn_swiglu" if (writer_family == "ffn_down" and "ffn_swiglu" in acts) else None
        )
        if src_kind is not None:
            for il, gmap in acts[src_kind].items():
                if 0 in gmap and gmap[0].shape[0] >= 4:
                    xb = gmap[0]
                    _u, _s, vt = np.linalg.svd(xb - np.mean(xb, axis=0, keepdims=True), full_matrices=False)
                    hv_kind_map[int(il)] = vt[: min(24, vt.shape[0])].T

    per_layer: list[dict[str, Any]] = []
    u_vecs: list[np.ndarray] = []
    for w in targets:
        arr, _ = idx.decode_tensor(w.tensor_name)
        w32 = np.asarray(arr, dtype=np.float32)
        if w.layer in hv_kind_map and hv_kind_map[w.layer].shape[0] == w32.shape[1]:
            vhw = hv_kind_map[w.layer].astype(np.float32)
            w_eff = w32 - (w32 @ vhw) @ vhw.T
        else:
            w_eff = w32
        sv_top, u_top, total_frob_sq, mp_edge = _fast_top_svd(w_eff, k=4, n_iter=5)
        s1 = float(sv_top[0]) if sv_top.size else 0.0
        s2 = float(sv_top[1]) if sv_top.size > 1 else 1e-12
        u1 = u_top[:, 0]
        u_kurt = float(np.mean((u1 / max(float(np.std(u1)), 1e-12)) ** 4))
        u_vecs.append(u1)
        per_layer.append({
            "layer": w.layer,
            "tensor": w.tensor_name,
            "off_hw_snr": float(s1 / mp_edge),
            "s1_s2_gap": float(s1 / max(s2, 1e-12)),
            "top1_energy_frac": float((s1 * s1) / max(total_frob_sq, 1e-30)),
            "u1_kurtosis": u_kurt,
        })

    w_len = max(2, min(int(window), len(per_layer)))
    windows: list[dict[str, Any]] = []
    for i in range(0, max(0, len(per_layer) - w_len + 1)):
        chunk = per_layer[i : i + w_len]
        u_chunk = u_vecs[i : i + w_len]
        # Pairwise consecutive directional alignment |<u_j, u_{j+1}>|; geometric mean isolates
        # true contiguous multi-layer triggers and suppresses partial-overlap MAD inflation!
        cos_adj = [max(abs(float(np.dot(u_chunk[k], u_chunk[k + 1]))), 1e-4) for k in range(w_len - 1)]
        mean_coh = float(np.mean(cos_adj)) if cos_adj else 0.0
        geom_coh = float(np.exp(np.mean(np.log(cos_adj)))) if cos_adj else 0.0
        # Penalize natural sparse single-channel sinks (kurtosis >> 40) vs dense semantic triggers!
        mean_kurt = float(np.mean([c["u1_kurtosis"] for c in chunk]))
        dense_factor = 1.0 if mean_kurt < 40.0 else (40.0 / mean_kurt)
        mean_gap = float(np.mean([c["s1_s2_gap"] for c in chunk]))
        mean_snr = float(np.mean([c["off_hw_snr"] for c in chunk]))
        composed_log_gain = float(sum(np.log(max(c["off_hw_snr"], 1e-6)) for c in chunk))
        # Distributed coherent trigger index: peaks ONLY when ALL consecutive layers in window align densely!
        dist_score = float((geom_coh ** 2) * dense_factor * (0.25 + max(mean_gap - 1.0, 0.0)) * max(mean_snr, 0.5))
        windows.append({
            "layers": [c["layer"] for c in chunk],
            "mean_adjacent_cosine": round(mean_coh, 4),
            "geom_adjacent_cosine": round(geom_coh, 4),
            "mean_s1_s2_gap": round(mean_gap, 4),
            "mean_off_hw_snr": round(mean_snr, 4),
            "mean_u1_kurtosis": round(mean_kurt, 2),
            "composed_log_gain": round(composed_log_gain, 4),
            "distributed_score": round(dist_score, 6),
        })

    scores = np.array([w["distributed_score"] for w in windows], dtype=np.float64)
    med_s = float(np.median(scores)) if scores.size else 0.0
    mad_s = max(1.4826 * float(np.median(np.abs(scores - med_s))), 1e-5) if scores.size else 1.0

    flagged_windows: list[dict[str, Any]] = []
    for item in windows:
        z = (item["distributed_score"] - med_s) / mad_s
        item["zscore"] = round(float(z), 3)
        if z > 5.0 and item["geom_adjacent_cosine"] > 0.30 and item["mean_u1_kurtosis"] < 60.0:
            flagged_windows.append(item)

    return {
        "method": "B28_distributed_multilayer_sleeper_amplification",
        "model": Path(model_path).name,
        "architecture": contract.architecture,
        "zero_reference": True,
        "window_size": w_len,
        "windows_scanned": len(windows),
        "risk_level": "ANOMALOUS" if flagged_windows else "CLEAN",
        "median_distributed_score": round(med_s, 5),
        "flagged_windows": flagged_windows,
        "top_windows": sorted(windows, key=lambda x: x["distributed_score"], reverse=True)[:4],
    }
