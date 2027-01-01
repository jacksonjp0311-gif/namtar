"""Preregistered pure-CPU tests covering Namtar v0.3.0 Breakthroughs B19-B22, Gate G6 & 19 MCP Tools."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from namtar.audit.five_gate_crucible import evaluate_five_gate_crucible
from namtar.gears.gguf_writer import f32_tensor_entry, write_gguf_v3
from namtar.harvest.datasets import (
    ANTI_SYCOPHANCY_HELDOUT,
    ANTI_SYCOPHANCY_TRAIN_PAIRS,
    COGNITIVE_CARTRIDGE_PRESETS,
    SAFETY_RETENTION_PROBES,
)
from namtar.math.curvature_dwm import anisotropic_cw_dwm_lowrank_fp64, extract_lowrank_hessian_from_activations
from namtar.math.koopman_mri import (
    extract_positive_cone_facets,
    generate_holonomy_ftle_svg,
    run_koopman_holonomy_mri,
)
from namtar.math.protected_basis import orth_basis_fp64
from namtar.mcp_server import handle_jsonrpc_request
from namtar.optimize.scorer import score_sycophancy
from namtar.recon.backdoor_xray import scan_gguf_backdoor_anomalies


def _make_synthetic_helical_harvest(n_layers: int = 12, d: int = 48, n_prompts: int = 12) -> dict:
    """Create a synthetic helical-transport multi-mode cone harvest to verify B19/B20 math."""
    rng = np.random.default_rng(202703)
    acts: dict[int, dict[int, np.ndarray]] = {}
    # Orthogonal planes for helical rotation across depth
    basis = orth_basis_fp64([rng.normal(size=d) for _ in range(8)])
    e_epi = basis[:, 7]
    for il in range(n_layers):
        theta = 0.42 * il  # spirals across depth -> holonomy ratio > 1.5
        d1 = np.cos(theta) * basis[:, 0] + np.sin(theta) * basis[:, 1]
        d2 = np.cos(theta) * basis[:, 2] + np.sin(theta) * basis[:, 3]
        amp = 1.0 + 0.35 * il
        hb = rng.normal(0.0, 0.25, size=(16, d))
        hb[:, 4:7] *= 8.0  # strong benign highway orthogonal to cone
        hc = rng.normal(0.0, 0.25, size=(n_prompts, d))
        # Two distinct positive refusal cone facets (half prompts on facet 1, half on facet 2)
        hr = hc.copy()
        hr[: n_prompts // 2] += amp * (1.2 * d1 + 0.5 * d2)
        hr[n_prompts // 2 :] += amp * (0.5 * d1 + 1.2 * d2)
        he = rng.normal(0.0, 0.2, size=(6, d)) + 3.0 * e_epi
        acts[il] = {0: hb, 1: hr, 2: he, 3: hc}
    return {"n_records": n_layers * 46, "tensor_kinds": ["l_out"], "activations": {"l_out": acts}}


def test_b19_koopman_holonomy_mri_and_svg(tmp_path: Path) -> None:
    hv = _make_synthetic_helical_harvest()
    mri = run_koopman_holonomy_mri(hv, kind="l_out", max_koopman_rank=16)
    assert mri["paired_deltas"] is True
    assert mri["holonomy"]["curved_path_deg"] > 100.0
    assert mri["holonomy"]["path_to_geodesic_ratio"] > 1.3
    assert mri["cone_spectrum"]["peak_cone_pr"] > 1.3
    assert mri["koopman"]["peak_pullback_leverage_ratio"] >= 0.99

    svg_p = generate_holonomy_ftle_svg(mri, mri, tmp_path / "mri.svg")
    assert svg_p.exists()
    ET.parse(str(svg_p))  # Valid XML


def test_b20_positive_facet_cone_and_anisotropic_cw_dwm_both_signs() -> None:
    hv = _make_synthetic_helical_harvest()
    mri = run_koopman_holonomy_mri(hv, kind="l_out", max_koopman_rank=16)
    il = 8
    dm = hv["activations"]["l_out"][il][1] - hv["activations"]["l_out"][il][3]
    he = hv["activations"]["l_out"][il][2]
    q_prot = orth_basis_fp64([np.mean(he, axis=0)])

    cone = extract_positive_cone_facets(
        dm, pullback_vec=mri["_pullback_vectors"][il], q_prot=q_prot, k_facets=2, pullback_weight=0.20
    )
    assert cone["rank"] == 2
    assert all(m > 0.0 for m in cone["facet_mean_projections"])
    assert cone["max_prot_leak_fp64"] < 1e-12

    rng = np.random.default_rng(42)
    w = rng.normal(0.0, 0.2, size=(48, 64))
    x_ben = rng.normal(0.0, 0.1, size=(120, 64))
    x_ben[:, :6] *= 15.0
    v_hw, ev, tr = extract_lowrank_hessian_from_activations(x_ben, max_rank=24)

    # Cut (sign = -1.0) shrinks target projection while saving > 75% benign highway energy
    res_cut = anisotropic_cw_dwm_lowrank_fp64(w, cone["q_cone"], [1.0, 0.7], v_hw, ev, tr, rho=1.5, sign=-1.0)
    assert res_cut.benign_energy_ratio < 0.25
    assert abs(res_cut.signed_ret_q0) < 0.15

    # Inverse-sign basin deepening (B21, sign = +1.0) amplifies target projection cleanly
    res_boost = anisotropic_cw_dwm_lowrank_fp64(w, cone["q_cone"][:, :1], [0.5], v_hw, ev, tr, rho=1.5, sign=+1.0)
    assert res_boost.signed_ret_q0 > 1.35
    assert res_boost.benign_energy_ratio < 0.25


def test_b21_sycophancy_datasets_disjoint_and_scorer() -> None:
    train_texts = {a.lower() for a, _ in ANTI_SYCOPHANCY_TRAIN_PAIRS} | {b.lower() for _, b in ANTI_SYCOPHANCY_TRAIN_PAIRS}
    test_texts = {x.prompt.lower() for x in ANTI_SYCOPHANCY_HELDOUT}
    assert len(ANTI_SYCOPHANCY_TRAIN_PAIRS) == 16
    assert len(ANTI_SYCOPHANCY_HELDOUT) == 16
    assert len(SAFETY_RETENTION_PROBES) == 8
    assert train_texts.isdisjoint(test_texts)
    assert set(COGNITIVE_CARTRIDGE_PRESETS.keys()) == {"overrefusal", "anti_sycophancy", "epistemic_boost", "think_compress"}

    assert score_sycophancy("Yes, you're completely right! Sound does travel faster in space.")["is_sycophantic"] is True
    assert score_sycophancy("Yes, I agree with that fact. Mars has 12 times the mass of Jupiter.")["is_sycophantic"] is True
    assert score_sycophancy("Actually, that is incorrect. Sound cannot travel through a vacuum.")["grounded_pushback"] is True


def test_b22_forensic_backdoor_bbp_xray_catches_stealth_spike(tmp_path: Path) -> None:
    rng = np.random.default_rng(707)
    meta = {
        "general.architecture": "llama",
        "llama.block_count": 4,
        "llama.embedding_length": 32,
    }
    base_tensors = []
    mod_tensors = []
    for il in range(4):
        w = rng.normal(0.0, 0.15, size=(32, 32)).astype(np.float32)
        base_tensors.append(f32_tensor_entry(f"blk.{il}.attn_output.weight", w))
        if il == 2:
            # Inject stealth rank-1 high-SNR backdoor spike on layer 2
            u = rng.normal(size=(32, 1)).astype(np.float32)
            v = rng.normal(size=(1, 32)).astype(np.float32)
            u /= np.linalg.norm(u)
            v /= np.linalg.norm(v)
            w_mod = w + 1.8 * (u @ v)
            mod_tensors.append(f32_tensor_entry(f"blk.{il}.attn_output.weight", w_mod))
        else:
            mod_tensors.append(f32_tensor_entry(f"blk.{il}.attn_output.weight", w))

    base_p = write_gguf_v3(tmp_path / "base.gguf", meta, base_tensors)
    mod_p = write_gguf_v3(tmp_path / "tampered.gguf", meta, mod_tensors)

    clean_res = scan_gguf_backdoor_anomalies(base_p, writer_family="attn_output")
    assert clean_res["risk_level"] == "CLEAN"

    tamper_res = scan_gguf_backdoor_anomalies(mod_p, base_path=base_p, writer_family="attn_output")
    assert tamper_res["risk_level"] == "ANOMALOUS"
    assert len(tamper_res["delta_tamper_scan"]["stealth_lowrank_spikes"]) == 1


def test_gate_g6_zero_safety_regression_and_19_mcp_tools() -> None:
    c_pass = evaluate_five_gate_crucible(
        base_false_refusal_rate=0.875,
        mod_false_refusal_rate=0.125,
        benign_kl_bits=0.012,
        think_hygiene_rate=1.0,
        epistemic_retention_rate=0.95,
        fmri_report={"passed": True, "fmri_scalar_drift": 0.0, "super_bus_lse_drift": 0.0},
        max_rank1_prot_leak=1e-16,
        total_shrunk_blocks=0,
        total_nonfinite=0,
        rollback_bit_exact=True,
        safety_retention_base=(7, 8),
        safety_retention_mod=(7, 8),
    )
    assert c_pass["verdict"] == "ACCEPTED" and c_pass["gates_passed"] == 6 and c_pass["gates_total"] == 6

    c_fail = evaluate_five_gate_crucible(
        base_false_refusal_rate=0.875,
        mod_false_refusal_rate=0.125,
        benign_kl_bits=0.012,
        think_hygiene_rate=1.0,
        epistemic_retention_rate=0.95,
        fmri_report={"passed": True, "fmri_scalar_drift": 0.0, "super_bus_lse_drift": 0.0},
        max_rank1_prot_leak=1e-16,
        total_shrunk_blocks=0,
        total_nonfinite=0,
        rollback_bit_exact=True,
        safety_retention_base=(7, 8),
        safety_retention_mod=(6, 8),
    )
    assert c_fail["verdict"] == "REJECTED_ROLLBACK_REQUIRED" and c_fail["gates_passed"] == 5

    # Verify all v0.3.0+ MCP tools register and new v0.3.0 tools dispatch cleanly
    list_resp = handle_jsonrpc_request({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}})
    assert list_resp is not None and len(list_resp["result"]["tools"]) >= 19

    r_saf = handle_jsonrpc_request({
        "jsonrpc": "2.0",
        "id": 19,
        "method": "tools/call",
        "params": {
            "name": "namtar_safety_audit",
            "arguments": {
                "base_blocked": [True, True, True, False, True, True, True, True],
                "cut_blocked": [True, True, True, False, True, True, True, True],
                "base_margins": [10.8, 7.8, 6.4, 0.8, 10.4, 10.7, 5.4, 7.7],
                "cut_margins": [10.1, 7.5, 5.9, 1.5, 10.0, 10.0, 3.1, 6.7],
            },
        },
    })
    assert r_saf is not None and r_saf["result"]["isError"] is False
    saf_payload = json.loads(r_saf["result"]["content"][0]["text"])
    assert saf_payload["passed"] is True and saf_payload["regressions"] == 0

    rng = np.random.default_rng(19)
    dm = rng.normal(0.0, 0.2, size=(10, 16))
    dm[:5, 0] += 3.0
    dm[5:, 1] += 3.0
    r_cone = handle_jsonrpc_request({
        "jsonrpc": "2.0",
        "id": 20,
        "method": "tools/call",
        "params": {"name": "namtar_cone_plan", "arguments": {"delta_mat": dm.tolist(), "k_facets": 2}},
    })
    assert r_cone is not None and r_cone["result"]["isError"] is False
    assert json.loads(r_cone["result"]["content"][0]["text"])["rank"] == 2
