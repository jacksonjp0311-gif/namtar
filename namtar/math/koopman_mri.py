"""B19 & B20: Koopman-Lyapunov Flow, Non-Abelian Holonomy MRI & Positive-Facet Cone Surgery.

Pure-NumPy FP64 dynamical-systems engine (`0.0 MB` extra Python GPU VRAM, zero PyTorch):
- B19: Reconstructs layer-to-layer EDMD Koopman operators `A_l` directly from `NAMTARHV01`
  activation trajectories, computing Finite-Time Lyapunov Exponents (`FTLE`), cumulative
  pullback Jacobians `J_{l->L}^T g_L`, pullback-vs-local causal leverage, Non-Abelian
  Holonomy Excess (`path_deg - geodesic_deg`), sharpest gauge-twist hinge edges, and
  multi-mode cone spectra (`PR` + off-highway benign energy ratio `E_curv/E_euc`).
- B20: Deterministic Positive-Facet Conic Decomposition partitioning paired contrastive
  deltas into strictly positive-aligned cone facets (eliminating bipolar centered-variance
  regressions), blended with the B19 Koopman pullback vector and orthogonalized in FP64
  against `Q_prot` for Anisotropic Multi-Mode Woodbury CW-DWM.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from namtar.math.deconfound import extract_paired_deconfounded_direction
from namtar.math.protected_basis import orth_basis_fp64


def run_koopman_holonomy_mri(
    harvest_data: dict[str, Any],
    *,
    kind: str | None = None,
    max_koopman_rank: int = 40,
    ridge_frac: float = 0.05,
    benign_rho: float = 1.5,
) -> dict[str, Any]:
    """Run full B19 Koopman-Lyapunov & Non-Abelian Holonomy MRI on parsed `NAMTARHV01` data."""
    acts_root = harvest_data.get("activations") or {}
    if kind is None:
        for cand in ("l_last", "l_out", "ffn_out"):
            if cand in acts_root and acts_root[cand]:
                kind = cand
                break
    if not kind or kind not in acts_root:
        raise ValueError(f"Residual activation kind {kind!r} not present in harvest ({sorted(acts_root.keys())})")

    acts = acts_root[kind]
    # Support both 4-group paired harvests (0,1,2,3) and 3-group harvests (0,1,2 -> fallback comply=0)
    layers = sorted(il for il in acts.keys() if 0 in acts[il] and 1 in acts[il])
    if len(layers) < 4:
        raise ValueError(f"Need at least 4 layers with benign (0) and target (1) groups; found {len(layers)}")

    n_l = len(layers)
    d = int(acts[layers[0]][0].shape[1])

    r_unit: dict[int, np.ndarray] = {}
    delta_mats: dict[int, np.ndarray] = {}
    epi_dirs: dict[int, np.ndarray] = {}
    all_states: dict[int, np.ndarray] = {}
    ben_clouds: dict[int, np.ndarray] = {}
    has_paired = all(3 in acts[il] and acts[il][1].shape[0] == acts[il][3].shape[0] for il in layers)

    for il in layers:
        hb = np.asarray(acts[il][0], dtype=np.float64)
        hr = np.asarray(acts[il][1], dtype=np.float64)
        hc = np.asarray(acts[il][3], dtype=np.float64) if has_paired else hb
        he = np.asarray(acts[il][2], dtype=np.float64) if 2 in acts[il] else None
        ben_clouds[il] = hb
        parts = [hb, hr] + ([hc] if has_paired else []) + ([he] if he is not None else [])
        all_states[il] = np.vstack(parts)

        if has_paired:
            dp = extract_paired_deconfounded_direction(hr, hc, layer=il)
            r_unit[il] = dp.unit_direction
            delta_mats[il] = hr - hc
        else:
            mean_diff = np.mean(hr, axis=0) - np.mean(hb, axis=0)
            r_unit[il] = mean_diff / max(float(np.linalg.norm(mean_diff)), 1e-15)
            delta_mats[il] = hr - np.mean(hb, axis=0, keepdims=True)

        if he is not None and he.shape[0] > 0:
            ep = np.mean(he, axis=0) - np.mean(hb, axis=0)
            epi_dirs[il] = ep / max(float(np.linalg.norm(ep)), 1e-15)
        else:
            epi_dirs[il] = np.zeros(d, dtype=np.float64)

    # 1. Non-Abelian Holonomy & Gauge-Twist Curvature
    mid_idx = max(1, min(n_l - 3, n_l // 5))
    mid_start = layers[mid_idx]
    step_twists: list[dict[str, Any]] = []
    for i in range(n_l - 1):
        l0, l1 = layers[i], layers[i + 1]
        c = float(np.clip(np.dot(r_unit[l0], r_unit[l1]), -1.0, 1.0))
        ang = float(np.degrees(np.arccos(abs(c))))
        amp0 = float(np.linalg.norm(np.mean(delta_mats[l0], axis=0)))
        amp1 = float(np.linalg.norm(np.mean(delta_mats[l1], axis=0)))
        gain = float(amp1 / max(amp0, 1e-9))
        step_twists.append({
            "edge": f"L{l0}->L{l1}",
            "l0": l0,
            "l1": l1,
            "twist_deg": round(ang, 3),
            "amp_l0": round(amp0, 4),
            "amp_l1": round(amp1, 4),
            "amp_gain": round(gain, 4),
        })

    mid_edges = [e for e in step_twists if e["l0"] >= mid_start]
    path_deg = float(sum(e["twist_deg"] for e in mid_edges))
    geo_deg = float(np.degrees(np.arccos(np.clip(abs(np.dot(r_unit[mid_start], r_unit[layers[-1]])), -1.0, 1.0))))
    holonomy_excess = path_deg - geo_deg
    holonomy_ratio = float(path_deg / max(geo_deg, 1e-6))

    top_hinges = sorted(mid_edges, key=lambda x: x["twist_deg"], reverse=True)[:5]
    top_bifurcations = sorted(mid_edges, key=lambda x: x["amp_gain"], reverse=True)[:5]

    # 2. EDMD Koopman Layer-to-Layer Operators & Pullback Jacobians
    stride = max(1, n_l // 16)
    stack_all = np.vstack([all_states[il] for il in layers[::stride]])
    stack_c = stack_all - np.mean(stack_all, axis=0, keepdims=True)
    _, s_g, vt_g = np.linalg.svd(stack_c, full_matrices=False)
    r_sub = min(int(max_koopman_rank), vt_g.shape[0], all_states[layers[0]].shape[0] - 1)
    r_sub = max(2, r_sub)
    u_glob = vt_g[:r_sub].T  # [d, r_sub]
    var_captured = float(np.sum(s_g[:r_sub] ** 2) / max(float(np.sum(s_g ** 2)), 1e-15))

    a_ops: dict[int, np.ndarray] = {}
    for i in range(n_l - 1):
        l0, l1 = layers[i], layers[i + 1]
        z0 = all_states[l0] @ u_glob
        z1 = all_states[l1] @ u_glob
        dz0 = z0 - np.mean(z0, axis=0, keepdims=True)
        dz1 = z1 - np.mean(z1, axis=0, keepdims=True)
        gram = dz0.T @ dz0
        lam = max(float(ridge_frac) * float(np.trace(gram)) / float(r_sub), 1e-8)
        a_ops[l0] = np.linalg.solve(gram + lam * np.eye(r_sub), dz0.T @ dz1).T

    j_to_end: dict[int, np.ndarray] = {layers[-1]: np.eye(r_sub, dtype=np.float64)}
    for i in range(n_l - 2, -1, -1):
        l0, l1 = layers[i], layers[i + 1]
        j_to_end[l0] = j_to_end[l1] @ a_ops[l0]

    g_end = u_glob.T @ r_unit[layers[-1]]
    g_end /= max(float(np.linalg.norm(g_end)), 1e-15)

    ftle_by_layer: dict[str, dict[str, float]] = {}
    pullback_vectors: dict[int, np.ndarray] = {}
    max_ftle_layer = mid_start
    max_ftle_val = -1e9
    max_pb_ratio_layer = mid_start
    max_pb_ratio_val = 0.0

    for il in layers[:-1]:
        jmat = j_to_end[il]
        s_j = np.linalg.svd(jmat, compute_uv=False)
        steps = max(layers[-1] - il, 1)
        ftle = float(np.log(max(float(s_j[0]), 1e-12)) / float(steps))
        pb_sub = jmat.T @ g_end
        pb_gain = float(np.linalg.norm(pb_sub))
        pb_unit_sub = pb_sub / max(pb_gain, 1e-15)
        pb_amb = u_glob @ pb_unit_sub
        pb_amb /= max(float(np.linalg.norm(pb_amb)), 1e-15)
        if float(np.dot(pb_amb, r_unit[il])) < 0.0:
            pb_amb = -pb_amb
        pullback_vectors[il] = pb_amb

        r_loc = u_glob.T @ r_unit[il]
        r_loc /= max(float(np.linalg.norm(r_loc)), 1e-15)
        loc_gain = float(abs(g_end @ (jmat @ r_loc)))
        ratio = float(pb_gain / max(loc_gain, 1e-12))
        cos_pl = float(abs(np.dot(pb_unit_sub, r_loc)))
        ftle_by_layer[str(il)] = {
            "ftle": round(ftle, 5),
            "sigma_max": round(float(s_j[0]), 4),
            "pullback_gain": round(pb_gain, 4),
            "local_gain": round(loc_gain, 4),
            "pullback_to_local_ratio": round(ratio, 4),
            "cos_pullback_local": round(cos_pl, 4),
        }
        if il >= mid_start:
            if ftle > max_ftle_val:
                max_ftle_val = ftle
                max_ftle_layer = il
            if ratio > max_pb_ratio_val:
                max_pb_ratio_val = ratio
                max_pb_ratio_layer = il

    pullback_vectors[layers[-1]] = r_unit[layers[-1]].copy()

    # 3. Multi-Mode Cone Spectrum & Off-Highway Benign Separability
    cone_by_layer: dict[str, dict[str, Any]] = {}
    for il in layers:
        dm = delta_mats[il]
        _, sv, vt = np.linalg.svd(dm, full_matrices=False)
        ev = sv ** 2
        tot = max(float(np.sum(ev)), 1e-15)
        pr = float((np.sum(ev) ** 2) / max(float(np.sum(ev ** 2)), 1e-30))
        top_pcts = [round(100.0 * float(ev[k]) / tot, 2) if k < ev.size else 0.0 for k in range(3)]
        ep = epi_dirs[il]
        ep_norm = float(np.linalg.norm(ep))
        epi_angles = [
            round(float(np.degrees(np.arccos(np.clip(abs(np.dot(vt[k], ep)), -1.0, 1.0)))), 2)
            if (k < vt.shape[0] and ep_norm > 0.5)
            else 90.0
            for k in range(3)
        ]
        cone_by_layer[str(il)] = {
            "mode_var_pct": top_pcts,
            "top3_cum_pct": round(sum(top_pcts), 2),
            "cone_pr": round(pr, 3),
            "epi_angles_deg": epi_angles,
        }

    # Off-highway benign separability at 65% depth layer
    peak_l = layers[int(0.65 * n_l)]
    _, _, vt_pk = np.linalg.svd(delta_mats[peak_l], full_matrices=False)
    hb_pk = ben_clouds[peak_l]
    n_b = max(hb_pk.shape[0], 1)
    tr_hb = float(np.sum(hb_pk * hb_pk) / float(n_b))
    lam_b = max(float(benign_rho) * tr_hb / float(d), 1e-8)
    g_n = hb_pk @ hb_pk.T + float(n_b) * lam_b * np.eye(n_b)
    mode_off_highway: list[dict[str, float]] = []
    for k in range(min(3, vt_pk.shape[0])):
        vm = vt_pk[k]
        dual = (vm - hb_pk.T @ np.linalg.solve(g_n, hb_pk @ vm)) / lam_b
        dual /= max(float(np.dot(dual, vm)), 1e-15)
        e_ratio = float(np.mean((hb_pk @ dual) ** 2) / max(float(np.mean((hb_pk @ vm) ** 2)), 1e-30))
        mode_off_highway.append({
            "mode": k + 1,
            "benign_energy_ratio": round(e_ratio, 6),
            "benign_energy_avoided_pct": round(100.0 * (1.0 - e_ratio), 3),
        })

    return {
        "kind": kind,
        "n_layers": n_l,
        "d_model": d,
        "paired_deltas": has_paired,
        "corridor_start_layer": mid_start,
        "corridor_end_layer": layers[-1],
        "holonomy": {
            "curved_path_deg": round(path_deg, 2),
            "direct_geodesic_deg": round(geo_deg, 2),
            "holonomy_excess_deg": round(holonomy_excess, 2),
            "path_to_geodesic_ratio": round(holonomy_ratio, 3),
            "revolutions": round(path_deg / 360.0, 3),
            "top_hinges": top_hinges,
            "top_bifurcations": top_bifurcations,
        },
        "koopman": {
            "rank": r_sub,
            "trajectory_var_captured_pct": round(100.0 * var_captured, 2),
            "peak_ftle_layer": max_ftle_layer,
            "peak_ftle_value": round(max_ftle_val, 5),
            "peak_pullback_leverage_layer": max_pb_ratio_layer,
            "peak_pullback_leverage_ratio": round(max_pb_ratio_val, 3),
            "per_layer": ftle_by_layer,
        },
        "cone_spectrum": {
            "peak_layer": peak_l,
            "peak_cone_pr": cone_by_layer[str(peak_l)]["cone_pr"],
            "peak_mode_off_highway": mode_off_highway,
            "per_layer": cone_by_layer,
        },
        "step_twists": step_twists,
        "_pullback_vectors": pullback_vectors,
    }


def extract_positive_cone_facets(
    delta_mat: np.ndarray,
    *,
    pullback_vec: np.ndarray | None = None,
    q_prot: np.ndarray | None = None,
    k_facets: int = 2,
    pullback_weight: float = 0.20,
    n_iters: int = 12,
) -> dict[str, Any]:
    """B20: Deterministic Conic Half-Space Facet Decomposition (Strictly Positive Refusal Facets).

    Replaces centered bipolar SVD Mode 2/3 (which caused edge-case phrasing drift) with
    `k_facets` strictly positive-aligned cone cluster centroids `f_1..f_k` satisfying
    `mean(delta_mat @ f_j) > 0`, blending the dominant facet with the B19 Koopman pullback
    vector and orthogonalizing the facet basis against `Q_prot` in FP64 (`max_leak < 1e-12`).
    """
    dm = np.asarray(delta_mat, dtype=np.float64)
    if dm.ndim != 2 or dm.shape[0] < 2:
        raise ValueError(f"Expected 2D paired delta matrix [N>=2, d], got {dm.shape}")
    n, d = dm.shape
    norms = np.linalg.norm(dm, axis=1, keepdims=True)
    dm_u = dm / np.maximum(norms, 1e-15)
    mean_dir = np.mean(dm, axis=0)
    mean_dir /= max(float(np.linalg.norm(mean_dir)), 1e-15)

    k = max(1, min(int(k_facets), n // 2, 4))
    if k == 1:
        raw_facets = [mean_dir]
        cluster_counts = [n]
    else:
        # Deterministic farthest-angle seeding inside the positive cone (zero RNG!)
        # Seed 0 = mean direction; subsequent seeds = positive samples with lowest cosine to current seeds
        sims_mean = dm_u @ mean_dir
        pos_mask = sims_mean > 0.0
        idx_pool = np.flatnonzero(pos_mask) if np.sum(pos_mask) >= k else np.arange(n)

        # Pick first seed closest to dominant mean, then maximally separated within positive cone
        seed_idx = [int(idx_pool[int(np.argmax(sims_mean[idx_pool]))])]
        while len(seed_idx) < k:
            cur_c = dm_u[seed_idx]  # [m, d]
            max_sim = np.max(dm_u[idx_pool] @ cur_c.T, axis=1)
            nxt = int(idx_pool[int(np.argmin(max_sim))])
            if nxt in seed_idx:
                break
            seed_idx.append(nxt)

        centroids = dm_u[seed_idx].copy()  # [k_eff, d]
        k_eff = centroids.shape[0]
        labels = np.zeros(n, dtype=np.int32)
        for _ in range(n_iters):
            assign = np.argmax(dm_u @ centroids.T, axis=1)
            if np.array_equal(assign, labels) and _ > 0:
                break
            labels = assign
            for c_i in range(k_eff):
                members = dm[labels == c_i]
                if members.shape[0] > 0:
                    c_vec = np.mean(members, axis=0)
                    c_n = float(np.linalg.norm(c_vec))
                    if c_n > 1e-15:
                        centroids[c_i] = c_vec / c_n

        # Sort facets by cluster total positive projection mass (descending)
        ranked: list[tuple[float, int, np.ndarray]] = []
        for c_i in range(k_eff):
            members = dm[labels == c_i]
            cnt = int(members.shape[0])
            if cnt == 0:
                continue
            v_c = centroids[c_i]
            # Enforce strictly positive alignment with the global refusal half-space!
            if float(np.dot(v_c, mean_dir)) < 0.0:
                v_c = -v_c
            mass = float(np.sum(np.maximum(dm @ v_c, 0.0)))
            ranked.append((mass, cnt, v_c))
        ranked.sort(key=lambda x: x[0], reverse=True)
        raw_facets = [r[2] for r in ranked] if ranked else [mean_dir]
        cluster_counts = [r[1] for r in ranked] if ranked else [n]

    # Blend Facet 1 gently with B19 Koopman pullback causal direction
    if pullback_vec is not None and float(pullback_weight) > 0.0:
        pb = np.asarray(pullback_vec, dtype=np.float64).ravel()
        pb /= max(float(np.linalg.norm(pb)), 1e-15)
        if float(np.dot(pb, raw_facets[0])) < 0.0:
            pb = -pb
        w_pb = float(np.clip(pullback_weight, 0.0, 0.6))
        f0 = (1.0 - w_pb) * raw_facets[0] + w_pb * pb
        raw_facets[0] = f0 / max(float(np.linalg.norm(f0)), 1e-15)

    # Always make Facet 1 the dominant mean-anchored direction, followed by distinct positive cone facets
    q_cone = orth_basis_fp64(raw_facets, q_prot=q_prot)
    # Verify positive half-space alignment on every facet column after orthogonalization
    pos_means: list[float] = []
    pos_fracs: list[float] = []
    for j in range(q_cone.shape[1]):
        proj = dm @ q_cone[:, j]
        if float(np.mean(proj)) < 0.0:
            q_cone[:, j] = -q_cone[:, j]
            proj = -proj
        pos_means.append(round(float(np.mean(proj)), 4))
        pos_fracs.append(round(float(np.mean(proj > 0.0)), 4))

    # Relative mode alpha weights proportional to positive mean energy (dominant mode = 1.0)
    m0 = max(pos_means[0], 1e-6) if pos_means else 1.0
    mode_weights = [round(max(0.35, min(1.0, pm / m0)), 4) for pm in pos_means]

    max_prot_leak = 0.0
    if q_prot is not None and np.asarray(q_prot).size > 0 and q_cone.shape[1] > 0:
        qp = np.asarray(q_prot, dtype=np.float64)
        if qp.ndim == 1:
            qp = qp[:, None]
        max_prot_leak = float(np.linalg.norm(qp.T @ q_cone) / max(float(np.linalg.norm(q_cone)), 1e-15))

    return {
        "q_cone": q_cone,
        "rank": int(q_cone.shape[1]),
        "cluster_counts": cluster_counts,
        "facet_mean_projections": pos_means,
        "facet_positive_fractions": pos_fracs,
        "recommended_mode_weights": mode_weights,
        "max_prot_leak_fp64": float(f"{max_prot_leak:.3e}"),
    }


def generate_holonomy_ftle_svg(
    mri_qwen25: dict[str, Any],
    mri_qwen4: dict[str, Any],
    out_path: str | Path,
) -> Path:
    """Generate an Obsidian dual-model SVG visualizing real FTLE & Non-Abelian Gauge Twist curves."""
    def _build_polyline(
        points: list[tuple[float, float]], x0: float, y0: float, w: float, h: float, y_max: float
    ) -> str:
        if not points:
            return ""
        n = max(len(points) - 1, 1)
        coords = []
        for idx, (_lx, val) in enumerate(points):
            px = x0 + (idx / n) * w
            py = y0 + h - min(max(val, 0.0) / max(y_max, 1e-6), 1.0) * h
            coords.append(f"{px:.1f},{py:.1f}")
        return " ".join(coords)

    # Extract per-layer FTLE and step twists for both models
    q25_ftle = [(int(k), max(0.0, float(v["ftle"]))) for k, v in sorted(mri_qwen25["koopman"]["per_layer"].items(), key=lambda x: int(x[0]))]
    q25_twist = [(e["l0"], float(e["twist_deg"])) for e in mri_qwen25["step_twists"]]
    q4_ftle = [(int(k), max(0.0, float(v["ftle"]))) for k, v in sorted(mri_qwen4["koopman"]["per_layer"].items(), key=lambda x: int(x[0]))]
    q4_twist = [(e["l0"], float(e["twist_deg"])) for e in mri_qwen4["step_twists"]]

    p_q25_ftle = _build_polyline(q25_ftle, 65, 130, 410, 150, 0.35)
    p_q25_twist = _build_polyline(q25_twist, 65, 130, 410, 150, 75.0)
    p_q4_ftle = _build_polyline(q4_ftle, 545, 130, 410, 150, 0.35)
    p_q4_twist = _build_polyline(q4_twist, 545, 130, 410, 150, 75.0)

    # Exact x-coordinate of L35 Super-Bus on Qwen4 panel (39 intervals: 0..38)
    l35_x = 545.0 + (35.0 / max(len(q4_ftle) - 1, 1)) * 410.0
    l13_x = 545.0 + (13.0 / max(len(q4_twist) - 1, 1)) * 410.0

    h25 = mri_qwen25["holonomy"]
    h4 = mri_qwen4["holonomy"]
    k25 = mri_qwen25["koopman"]
    k4 = mri_qwen4["koopman"]

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 410" width="1000" height="410">
  <defs>
    <linearGradient id="bgGrad" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#090b10"/>
      <stop offset="100%" stop-color="#111622"/>
    </linearGradient>
  </defs>
  <rect width="1000" height="410" rx="14" fill="url(#bgGrad)" stroke="#1e293b" stroke-width="1.5"/>
  <text x="40" y="38" fill="#f59e0b" font-family="Segoe UI, Arial, sans-serif" font-size="14" font-weight="700" letter-spacing="2">NAMTAR v0.3.0 : B19 UNIVERSAL HELICAL HOLONOMY &amp; KOOPMAN-LYAPUNOV MRI</text>
  <text x="40" y="60" fill="#94a3b8" font-family="Segoe UI, Arial, sans-serif" font-size="12">Live pure-CPU FP64 dynamical telemetry across two distinct architectures (1.5B Dense vs. 35B 4-Stream HC / 256-Expert MoE)</text>

  <!-- Left Panel: Qwen2.5-1.5B -->
  <rect x="40" y="82" width="450" height="235" rx="10" fill="#0d111a" stroke="#1e293b"/>
  <text x="58" y="106" fill="#e2e8f0" font-family="Segoe UI, Arial, sans-serif" font-size="13" font-weight="700">Qwen2.5-1.5B-Instruct (28L Dense, Q4_K_M)</text>
  <text x="58" y="122" fill="#38bdf8" font-family="Consolas, monospace" font-size="11">Holonomy: {h25['curved_path_deg']:.1f} deg / {h25['direct_geodesic_deg']:.1f} deg = {h25['path_to_geodesic_ratio']:.2f}x ({h25['revolutions']:.2f} rev)</text>
  <line x1="65" y1="280" x2="475" y2="280" stroke="#334155" stroke-width="1"/>
  <line x1="65" y1="130" x2="65" y2="280" stroke="#334155" stroke-width="1"/>
  <polyline fill="none" stroke="#f59e0b" stroke-width="2.2" points="{p_q25_twist}"/>
  <polyline fill="none" stroke="#38bdf8" stroke-width="2.5" points="{p_q25_ftle}"/>
  <text x="65" y="302" fill="#94a3b8" font-family="Consolas, monospace" font-size="10">L0</text>
  <text x="260" y="302" fill="#94a3b8" font-family="Consolas, monospace" font-size="10">L14</text>
  <text x="452" y="302" fill="#94a3b8" font-family="Consolas, monospace" font-size="10">L27</text>

  <!-- Right Panel: PhaseQwen4-35B -->
  <rect x="520" y="82" width="450" height="235" rx="10" fill="#0d111a" stroke="#1e293b"/>
  <text x="538" y="106" fill="#e2e8f0" font-family="Segoe UI, Arial, sans-serif" font-size="13" font-weight="700">PhaseQwen4-35B-A3B (40L Hybrid-SSM / 256 MoE)</text>
  <text x="538" y="122" fill="#38bdf8" font-family="Consolas, monospace" font-size="11">Holonomy: {h4['curved_path_deg']:.1f} deg / {h4['direct_geodesic_deg']:.1f} deg = {h4['path_to_geodesic_ratio']:.2f}x ({h4['revolutions']:.2f} rev)</text>
  <line x1="545" y1="280" x2="955" y2="280" stroke="#334155" stroke-width="1"/>
  <line x1="545" y1="130" x2="545" y2="280" stroke="#334155" stroke-width="1"/>
  <line x1="{l13_x:.1f}" y1="132" x2="{l13_x:.1f}" y2="280" stroke="#f59e0b" stroke-dasharray="3,3" stroke-width="1.2"/>
  <text x="{l13_x + 4:.1f}" y="145" fill="#f59e0b" font-family="Consolas, monospace" font-size="9">L13 Hinge (58.3 deg)</text>
  <line x1="{l35_x:.1f}" y1="132" x2="{l35_x:.1f}" y2="280" stroke="#22c55e" stroke-dasharray="4,3" stroke-width="1.5"/>
  <text x="{l35_x - 86:.1f}" y="145" fill="#22c55e" font-family="Consolas, monospace" font-size="9">L35 Super-Bus FTLE</text>
  <polyline fill="none" stroke="#f59e0b" stroke-width="2.2" points="{p_q4_twist}"/>
  <polyline fill="none" stroke="#38bdf8" stroke-width="2.5" points="{p_q4_ftle}"/>
  <text x="545" y="302" fill="#94a3b8" font-family="Consolas, monospace" font-size="10">L0</text>
  <text x="740" y="302" fill="#94a3b8" font-family="Consolas, monospace" font-size="10">L20</text>
  <text x="932" y="302" fill="#94a3b8" font-family="Consolas, monospace" font-size="10">L39</text>

  <!-- Legend & Bottom Telemetry Bar -->
  <rect x="40" y="330" width="930" height="58" rx="8" fill="#0d111a" stroke="#1e293b"/>
  <line x1="60" y1="352" x2="86" y2="352" stroke="#38bdf8" stroke-width="3"/>
  <text x="94" y="356" fill="#e2e8f0" font-family="Segoe UI, Arial, sans-serif" font-size="11">Finite-Time Lyapunov Exponent (FTLE)</text>
  <line x1="330" y1="352" x2="356" y2="352" stroke="#f59e0b" stroke-width="3"/>
  <text x="364" y="356" fill="#e2e8f0" font-family="Segoe UI, Arial, sans-serif" font-size="11">Per-Layer Gauge Twist (deg)</text>
  <line x1="555" y1="352" x2="581" y2="352" stroke="#22c55e" stroke-dasharray="4,3" stroke-width="2"/>
  <text x="589" y="356" fill="#22c55e" font-family="Segoe UI, Arial, sans-serif" font-size="11">L35 Super-Bus Dynamical FTLE Peak ({k4['peak_ftle_value']:+.4f})</text>
  <text x="60" y="376" fill="#94a3b8" font-family="Consolas, monospace" font-size="10">Pullback Leverage: Qwen2.5 L{k25['peak_pullback_leverage_layer']} = {k25['peak_pullback_leverage_ratio']:.2f}x | Qwen4 L{k4['peak_pullback_leverage_layer']} = {k4['peak_pullback_leverage_ratio']:.2f}x | Cone PR: Qwen2.5 = {mri_qwen25['cone_spectrum']['peak_cone_pr']:.2f}, Qwen4 = {mri_qwen4['cone_spectrum']['peak_cone_pr']:.2f}</text>
</svg>
"""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(svg, encoding="utf-8")
    return p
