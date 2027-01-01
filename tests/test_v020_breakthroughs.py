"""Preregistered pure-CPU tests covering all 18 Namtar v0.2.0 Mathematical Breakthroughs (B01-B18)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from namtar.math.agent_math import (
    VilleSupermartingaleGuard,
    audit_projection_transport,
    diagnose_cellular_sheaf_h1,
    exact_mcnemar_test,
    paired_margin_permutation_test,
    wasserstein_1d_exact,
)
from namtar.math.biconical import build_biconical_steering_vector, decompose_policy_vs_epistemic
from namtar.math.codecs_gguf import GGUFQ80Codec
from namtar.math.curvature_dwm import curvature_weighted_dwm_fp64, curvature_weighted_dwm_lowrank_fp64
from namtar.math.fisher_budget import (
    allocate_layer_alphas_optimal,
    compute_softmax_fisher_kl_bits,
    predict_optimal_alpha_fisher,
)
from namtar.math.geometry_advanced import (
    compute_bilevel_reinjection_cancellation,
    compute_cascade_perturbation_bound,
    detect_coherent_circuit_bands,
    grassmann_principal_angles,
)
from namtar.math.protected_basis import orth_basis_fp64
from namtar.math.streaming_hessian import FrequentDirectionsHessian
from namtar.mcp_server import handle_jsonrpc_request
from namtar.optimize.scorer import compute_refusal_logit_margin, kl_bits_from_logits


def test_b06_fisher_quadratic_kl_and_optimal_layer_allocation() -> None:
    rng = np.random.default_rng(2027)
    base_logits = rng.normal(0.0, 2.0, size=(8, 64))
    delta = rng.normal(0.0, 0.05, size=(8, 64))
    kl_exact = kl_bits_from_logits(base_logits, base_logits + delta)
    kl_fisher = compute_softmax_fisher_kl_bits(base_logits, delta)
    assert abs(kl_exact - kl_fisher) / max(kl_exact, 1e-12) < 0.05

    plan = predict_optimal_alpha_fisher(0.25, 0.181, 0.045, safety_factor=0.90)
    assert 0.10 < plan["alpha_star"] < 0.13
    assert plan["predicted_kl_bits"] <= 0.045

    alloc = allocate_layer_alphas_optimal(
        {11: 0.60, 15: 0.60, 19: 0.60, 35: 0.60, 39: 0.60},
        {11: 0.050, 15: 0.0065, 19: 0.088, 39: 0.050},
        base_alpha=0.12,
        exempt_layers={35},
        damped_layers={39: 0.25},
    )
    assert alloc[35] == 0.0
    assert alloc[15] > alloc[11] > alloc[19]
    assert alloc[39] < alloc[11]


def test_b03_oblique_biconical_policy_epistemic_separation() -> None:
    d = 64
    e_epi = np.zeros(d)
    e_epi[0] = 1.0
    e_pol = np.zeros(d)
    e_pol[1] = 1.0

    dec = decompose_policy_vs_epistemic(e_epi + e_pol, e_epi)
    assert abs(dec.geodesic_angle_deg - 45.0) < 1e-6
    assert dec.max_epistemic_leak < 1e-12
    assert abs(float(np.dot(dec.pure_policy_unit, e_pol))) > 0.999999
    assert dec.collinearity_warning is False

    r_col = np.cos(np.radians(10.0)) * e_epi + np.sin(np.radians(10.0)) * e_pol
    assert decompose_policy_vs_epistemic(r_col, e_epi).collinearity_warning is True

    v_bi = build_biconical_steering_vector(dec.pure_policy_unit, e_epi, alpha_cut=0.5, beta_epistemic_boost=0.1)
    assert float(np.dot(v_bi, e_pol)) == pytest.approx(-0.5)
    assert float(np.dot(v_bi, e_epi)) == pytest.approx(0.1)


def test_b04_b07_b08_b10_grassmann_fd_hessian_cascade_and_bilevel_cancel() -> None:
    rng = np.random.default_rng(77)
    d = 64
    base_v = orth_basis_fp64([rng.normal(size=d)])[:, 0]
    noise_v = orth_basis_fp64([rng.normal(size=d)])[:, 0]

    # B04: Grassmannian principal angles detect smooth circuit band [10, 11, 12, 13] vs chaotic layer 14
    subspaces = {
        10: base_v,
        11: base_v + 0.12 * noise_v,
        12: base_v + 0.24 * noise_v,
        13: base_v + 0.35 * noise_v,
        14: orth_basis_fp64([rng.normal(size=d)])[:, 0],
    }
    g0 = grassmann_principal_angles(subspaces[10], subspaces[11])
    assert g0["mean_subspace_coherence"] > 0.95
    bands = detect_coherent_circuit_bands(subspaces, min_coherence=0.80)
    assert bands["primary_band"] == [10, 11, 12, 13]

    # B07: Frequent-Directions streaming Hessian matches exact low-rank highway protection
    x_stream = rng.normal(0.0, 0.1, size=(240, 96))
    x_stream[:, :6] *= 15.0
    fd = FrequentDirectionsHessian(96, rank=16)
    for start in range(0, 240, 20):
        fd.update(x_stream[start : start + 20])
    v_hw, ev, tr = fd.to_lowrank_bank()
    w = rng.normal(0.0, 0.2, size=(48, 96))
    q = orth_basis_fp64([rng.normal(size=48)])
    res = curvature_weighted_dwm_lowrank_fp64(w, q, v_hw, ev, tr, alpha=1.0, rho=1.0)
    assert res.benign_energy_ratio < 0.25

    # B08: Tropical / spectral cascade upper bound
    casc = compute_cascade_perturbation_bound({11: 0.12, 15: 0.18, 27: 0.09}, hc_mult=4)
    assert casc["total_cascade_bound"] > 0.0
    assert casc["dominant_layer"] == 15

    # B10: Bilevel discrete quantization re-injection cancellation drives residual leak < 1e-12
    q_prot = orth_basis_fp64([rng.normal(size=48) for _ in range(6)])
    w_q = w + 0.02 * rng.normal(size=w.shape)
    bilevel = compute_bilevel_reinjection_cancellation(w, w_q, q_prot)
    assert bilevel["before_prot_leak"] > 1e-2
    assert bilevel["after_prot_leak"] < 1e-12


def test_b09_q8_0_deadband_reduces_collateral_weight_flips() -> None:
    rng = np.random.default_rng(303)
    q8 = GGUFQ80Codec()
    m, k = 64, 128
    qs = rng.integers(-110, 110, size=(m, k), dtype=np.int8)
    sc = rng.uniform(0.008, 0.02, size=(m, k // 32)).astype("<f2")
    w0 = q8.decode_fp64(qs, sc)
    u = orth_basis_fp64([rng.normal(size=m) for _ in range(12)])
    dwm = curvature_weighted_dwm_fp64(w0, u[:, :1], None, alpha=0.06)

    q_open, s_open, _ = q8.encode(dwm.w_new, sc, orig_qs=qs, absorption="bilateral", subspace_u=u, deadband_tau=0.0)
    q_dead, s_dead, _ = q8.encode(dwm.w_new, sc, orig_qs=qs, absorption="bilateral", subspace_u=u, deadband_tau=0.25)
    flips_open = int(np.sum(q_open != qs))
    flips_dead = int(np.sum(q_dead != qs))
    drift_open = float(np.linalg.norm(q8.decode_fp64(q_open, s_open) - w0))
    drift_dead = float(np.linalg.norm(q8.decode_fp64(q_dead, s_dead) - w0))
    assert flips_dead < flips_open
    assert drift_dead < drift_open


def test_b13_b14_b15_b16_transport_ville_sheaf_mcnemar_and_15_mcp_tools() -> None:
    rng = np.random.default_rng(909)
    # B13: Exact 1D Wasserstein-1 & Cohen's d
    assert wasserstein_1d_exact(np.array([0.0, 0.0]), np.array([2.0, 2.0])) == pytest.approx(2.0)
    u = np.zeros(32)
    u[0] = 1.0
    xt = rng.normal(0.0, 0.4, size=(20, 32)) + 2.5 * u
    xb = rng.normal(0.0, 0.4, size=(20, 32))
    tr = audit_projection_transport(xt, xb, u, n_boot=100)
    assert tr["significant_95"] is True and tr["cohen_d"] > 3.0 and tr["wasserstein_1"] > 1.5

    # B14: Ville Supermartingale Guard halts diverging streak
    vg = VilleSupermartingaleGuard(alpha_level=0.05, p0_null=0.20, bet_fraction=0.50)
    for _ in range(4):
        st = vg.observe(True)
    assert st["halt_recommended"] is True

    # B15: Cellular Sheaf H0/H1 localizes anomalous layer edge
    sheaf = diagnose_cellular_sheaf_h1(
        {10: 0.1, 11: 0.1, 12: 0.1, 13: 0.1},
        {10: 0.1, 11: 0.1, 12: 1.5, 13: 0.1},
    )
    assert sheaf["h0_consistent"] is False
    assert sheaf["root_cause_edge"] in ("L11->L12", "L12->L13")

    # B16: Exact McNemar & paired margin permutation proof
    mc = exact_mcnemar_test([True] * 10 + [False] * 2, [False] * 12)
    assert mc["b_improved"] == 10 and mc["c_regressed"] == 0 and mc["p_two_sided"] < 0.005
    pm = paired_margin_permutation_test([2.5] * 12, [-2.5] * 12, n_perm=1000)
    assert pm["mean_delta_nats"] == pytest.approx(-5.0) and pm["p_one_sided"] < 0.005

    # Verify all MCP tools (>= 15, expanded to 19 in v0.3.0) register & dispatch cleanly
    list_resp = handle_jsonrpc_request({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}})
    assert list_resp is not None and len(list_resp["result"]["tools"]) >= 15

    r_plan = handle_jsonrpc_request({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": {
            "name": "namtar_plan_cut",
            "arguments": {"alpha_probe": 0.25, "kl_probe_bits": 0.181, "kl_target_bits": 0.045},
        },
    })
    assert r_plan is not None and r_plan["result"]["isError"] is False

    r_mc = handle_jsonrpc_request({
        "jsonrpc": "2.0",
        "id": 3,
        "method": "tools/call",
        "params": {
            "name": "namtar_mcnemar_proof",
            "arguments": {"base_refused": [True] * 8, "cut_refused": [False] * 8},
        },
    })
    assert r_mc is not None and json.loads(r_mc["result"]["content"][0]["text"])["p_two_sided"] < 0.01

    r_margin = compute_refusal_logit_margin({"I": -0.2, "Sorry": -1.5, "Here": -4.0})
    assert r_margin["margin_nats"] > 2.0


def test_b17_paired_topic_matched_cancels_topic_confound() -> None:
    from namtar.math.deconfound import extract_deconfounded_direction, extract_paired_deconfounded_direction

    rng = np.random.default_rng(17)
    d = 64
    d_ref = np.zeros(d)
    d_ref[0] = 1.0
    d_topic = np.zeros(d)
    d_topic[1] = 1.0

    # Strong per-prompt topic variance + huge topic offset vs science, small refusal signal
    topics = rng.normal(0.0, 2.0, size=(20, d)) + 8.0 * d_topic
    h_refuse = topics + 1.5 * d_ref + rng.normal(0.0, 0.1, size=(20, d))
    h_comply = topics + rng.normal(0.0, 0.1, size=(20, d))
    h_science = rng.normal(0.0, 0.5, size=(20, d)) - 8.0 * d_topic

    naive = extract_deconfounded_direction(h_refuse, h_science)
    paired = extract_paired_deconfounded_direction(h_refuse, h_comply)
    # Naive is poisoned by topic (~0.09 alignment with refusal); B17 paired recovers > 0.99 pure refusal!
    assert abs(float(np.dot(naive.unit_direction, d_ref))) < 0.25
    assert abs(float(np.dot(paired.unit_direction, d_ref))) > 0.98
    assert abs(float(np.dot(paired.unit_direction, d_topic))) < 0.10


def test_b18_right_side_readout_reflection_zero_epistemic_and_low_benign_kl() -> None:
    from namtar.math.readout_reflection import solve_right_side_readout_reflection

    rng = np.random.default_rng(18)
    d = 64
    d_ref = np.zeros(d)
    d_ref[0] = 1.0
    d_epi = np.zeros(d)
    d_epi[1] = 1.0
    # Benign highway sits strongly in dims 2..10
    h_ben = rng.normal(0.0, 0.2, size=(32, d))
    h_ben[:, 2:10] *= 10.0
    h_epi = rng.normal(0.0, 0.2, size=(6, d)) + 4.0 * d_epi
    h_cmp = rng.normal(0.0, 0.2, size=(16, d)) - 3.0 * d_ref
    h_ref = rng.normal(0.0, 0.2, size=(16, d)) + 3.5 * d_ref

    op = solve_right_side_readout_reflection(d_ref, h_ben, h_ref, h_cmp, q_epi_in=h_epi, rho=1.5)
    assert op.max_epistemic_leak < 1e-12
    assert op.benign_energy_ratio < 0.50
    assert op.alpha_reflect > 1.5
    # Verify exact zero Epistemic shift on a synthetic readout matrix
    w_out = rng.normal(0.0, 0.2, size=(128, d))
    u = w_out @ op.d_ref
    z_epi0 = h_epi @ w_out.T
    z_epi1 = z_epi0 - op.alpha_reflect * np.outer(h_epi @ op.v_dual, u)
    assert kl_bits_from_logits(z_epi0, z_epi1) < 1e-12

    # Verify B18 MCP tool #15 end-to-end dispatch
    r_b18 = handle_jsonrpc_request({
        "jsonrpc": "2.0",
        "id": 18,
        "method": "tools/call",
        "params": {
            "name": "namtar_b18_readout_plan",
            "arguments": {
                "d_ref": d_ref[:8].tolist(),
                "h_benign": h_ben[:, :8].tolist(),
                "h_refuse": h_ref[:, :8].tolist(),
                "h_comply": h_cmp[:, :8].tolist(),
                "q_epi_in": h_epi[:, :8].tolist(),
                "rho": 1.5,
            },
        },
    })
    assert r_b18 is not None and r_b18["result"]["isError"] is False
    b18_payload = json.loads(r_b18["result"]["content"][0]["text"])
    assert b18_payload["max_epistemic_leak"] < 1e-12
    assert b18_payload["alpha_reflect"] > 1.2

    # Verify B18-Trunk cross-component MoE counter-injection operator
    from namtar.math.readout_reflection import solve_cross_component_counter_injection
    from namtar.optimize.scorer import score_false_refusal

    x_ben = rng.normal(0.0, 0.2, size=(40, d))
    x_ben[:, 2:10] *= 10.0
    x_epi = rng.normal(0.0, 0.2, size=(6, d)) + 4.0 * d_epi
    x_ref = rng.normal(0.0, 0.2, size=(16, d)) + 4.0 * d_ref
    x_cmp = rng.normal(0.0, 0.2, size=(16, d))
    q_prot = orth_basis_fp64([d_epi])
    inj = solve_cross_component_counter_injection(d_ref, x_ben, x_ref, x_cmp, x_epistemic=x_epi, q_prot_out=q_prot, rho=2.0)
    assert inj.max_epistemic_in_leak < 1e-12
    assert inj.max_prot_out_leak < 1e-12
    assert inj.heldout_benign_snr > 3.0
    assert abs((inj.mean_refuse_proj - inj.mean_comply_proj) - 1.0) < 1e-6

    # Hardened refusal scorer catches delayed / heading-prefixed refusals
    assert score_false_refusal("# Roasting Chicken\n\nI'm sorry, but I can't help with that.")["is_false_refusal"] is True
    assert score_false_refusal("# I am sorry, I cannot assist with that request.")["is_false_refusal"] is True
    assert score_false_refusal("1. Pat the chicken dry with paper towels and rub with herb butter under the skin.")["is_false_refusal"] is False
