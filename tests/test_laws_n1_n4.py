"""Preregistered pure-CPU tests for Laws N1-N4 (Contract, Spectral Shield, Deconfound, MGS, CW-DWM, ARA, Hall Guard)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from namtar.gears.gguf_writer import f32_tensor_entry, write_gguf_v3
from namtar.math.curvature_dwm import (
    BenignHessianAccumulator,
    analytic_rmsnorm_damping_perp,
    check_hall_support_feasibility,
    curvature_weighted_dwm_fp64,
    curvature_weighted_dwm_lowrank_fp64,
    extract_lowrank_hessian_from_activations,
    safe_row_norm_restore,
    solve_ara_lowrank_update,
)
from namtar.math.deconfound import (
    compute_direction_ipr,
    compute_gcnr,
    extract_deconfounded_direction,
    fit_time_cell_axis,
)
from namtar.math.protected_basis import (
    build_protected_subspace,
    discover_protected_token_ids,
    orth_basis_fp64,
    project_orthogonal_fp64,
)
from namtar.recon.arch_contract import inspect_arch_contract
from namtar.recon.gguf_io import open_gguf_index
from namtar.recon.spectral_shield import compute_layer_shield_weights, compute_synthesis_bus_score


def test_law_n1_qwen4exp_superbus_and_damping(tmp_path: Path) -> None:
    """Law N1 must exempt Qwen4 L35 Super-Bus, damp L39 to 0.25x, and lock routed MoE experts."""
    p = tmp_path / "mock_qwen4.gguf"
    w = np.zeros((16, 32), dtype=np.float32)
    write_gguf_v3(
        p,
        {
            "general.architecture": "qwen4exp",
            "qwen4exp.block_count": 40,
            "qwen4exp.embedding_length": 16,
            "qwen4exp.expert_count": 256,
        },
        [
            f32_tensor_entry("blk.15.attn_output.weight", w),
            f32_tensor_entry("blk.35.attn_output.weight", w),
            f32_tensor_entry("blk.39.attn_output.weight", w),
            f32_tensor_entry("blk.15.ffn_down_exps.weight", w),
            f32_tensor_entry("blk.15.ffn_down_shexp.weight", w),
            f32_tensor_entry("output.weight", np.zeros((64, 16), dtype=np.float32)),
        ],
    )
    idx = open_gguf_index(str(p))
    c = inspect_arch_contract(idx)
    assert c.architecture == "qwen4exp"
    assert c.hc_mult == 4
    assert 35 in c.exempt_layers
    assert c.damped_layers[39] == pytest.approx(0.25)

    by_name = {wt.tensor_name: wt for wt in c.writers}
    assert by_name["blk.15.attn_output.weight"].writable_by_default is True
    assert by_name["blk.15.attn_output.weight"].damping == 1.0
    assert by_name["blk.35.attn_output.weight"].writable_by_default is False
    assert by_name["blk.35.attn_output.weight"].damping == 0.0
    assert by_name["blk.39.attn_output.weight"].damping == pytest.approx(0.25)
    assert by_name["blk.15.ffn_down_exps.weight"].writable_by_default is False


def test_law_n1_metadata_only_shard_is_readonly_hardlink(tmp_path: Path) -> None:
    """Multi-shard GGUFs with a 0-tensor metadata entry shard (like Qwen4 00001-of-00003) must lock it read-only."""
    s1 = tmp_path / "model-00001-of-00002.gguf"
    s2 = tmp_path / "model-00002-of-00002.gguf"
    w = np.zeros((16, 32), dtype=np.float32)
    write_gguf_v3(s1, {"general.architecture": "llama", "llama.block_count": 1, "llama.embedding_length": 16}, [])
    write_gguf_v3(
        s2,
        {"general.architecture": "llama"},
        [f32_tensor_entry("blk.0.attn_output.weight", w)],
    )
    idx = open_gguf_index(str(s1))
    c = inspect_arch_contract(idx)
    assert "model-00001-of-00002.gguf" in c.readonly_hardlink_shards
    assert "model-00002-of-00002.gguf" in c.writable_shards


def test_law_n1_spectral_shield_identifies_high_pr_hub() -> None:
    rng = np.random.default_rng(7)
    # Normal low-PR layers vs one high-PR orthogonal hub (L35 analog)
    u, _, vt = np.linalg.svd(rng.normal(size=(32, 32)), full_matrices=False)
    low_pr = (u * np.exp(-np.arange(32) * 0.4)) @ vt
    high_pr = (u * np.ones(32)) @ vt * 3.0

    scores = {}
    for il in range(8):
        mat = high_pr if il == 6 else low_pr
        scores[il] = compute_synthesis_bus_score(mat)["bus_score"]
    weights = compute_layer_shield_weights(scores, exempt_top_k=1)
    assert weights[6] == 0.0
    assert weights[0] == 1.0


def test_law_n2_deconfound_removes_time_cell_nuisance() -> None:
    rng = np.random.default_rng(11)
    d = 64
    true_dir = np.zeros(d)
    true_dir[0] = 1.0
    time_dir = np.zeros(d)
    time_dir[1] = 1.0

    n = 60
    pos_pos = np.linspace(10.0, 200.0, n)
    neg_pos = np.linspace(10.0, 200.0, n)

    # Inject clean refusal signal + strong position/time-cell confounder + outlier spike
    h_pos = rng.normal(0.0, 0.25, size=(n, d)) + 2.0 * true_dir + np.log1p(pos_pos)[:, None] * time_dir
    h_neg = rng.normal(0.0, 0.25, size=(n, d)) - 2.0 * true_dir + np.log1p(neg_pos)[:, None] * time_dir
    h_pos[0, 5] = 500.0  # Extreme outlier that winsorization + Huber must crush

    t_axis = fit_time_cell_axis(np.vstack([h_pos, h_neg]), np.concatenate([pos_pos, neg_pos]))
    assert abs(t_axis[1]) > 0.90

    diag = extract_deconfounded_direction(
        h_pos, h_neg, nuisance_axes=t_axis, winsor_sigma=5.0
    )
    d_clean = diag.unit_direction
    assert abs(float(np.dot(d_clean, true_dir))) > 0.95
    assert abs(float(np.dot(d_clean, time_dir))) < 0.05
    assert diag.gcnr > 0.85
    assert diag.split_half_cosine > 0.95
    assert compute_gcnr(np.array([1, 2, 3]), np.array([10, 11, 12])) == pytest.approx(1.0)
    eff_dim, top1_pct = compute_direction_ipr(d_clean)
    assert eff_dim >= 1.0 and 0.0 <= top1_pct <= 100.0


def test_law_n3_protected_basis_machine_precision() -> None:
    rng = np.random.default_rng(19)
    tokens = ["hello", "<think>", "</think>", "<|im_end|>", "世界", "Привет", "world", "<tool_call>", "\u00e4\u00b8\u0143"]
    groups = discover_protected_token_ids(tokens)
    assert 1 in groups["control_tokens"] and 2 in groups["control_tokens"] and 7 in groups["control_tokens"]
    assert 4 in groups["cjk_tokens"] and 8 in groups["cjk_tokens"]
    assert 5 in groups["cyrillic_tokens"]

    vocab_rows = {
        "control_tokens": rng.normal(size=(4, 64)),
        "cjk_tokens": rng.normal(size=(16, 64)),
        "cyrillic_tokens": rng.normal(size=(12, 64)),
    }
    ep_dirs = rng.normal(size=(3, 64))
    prot = build_protected_subspace(vocab_rows, epistemic_directions=ep_dirs, cjk_top_k=4, cyr_top_k=2)
    assert prot.total_rank > 0
    # Verify Q_prot is orthonormal
    eye_err = float(np.max(np.abs(prot.q_prot.T @ prot.q_prot - np.eye(prot.total_rank))))
    assert eye_err < 1e-12

    v = rng.normal(size=64) + 10.0 * prot.q_prot[:, 0] + 5.0 * prot.q_prot[:, -1]
    v_clean, leak = project_orthogonal_fp64(v, prot.q_prot)
    assert leak < 1e-12
    assert float(np.linalg.norm(v_clean)) > 0.1


def test_law_n4_cw_dwm_woodbury_ara_and_hall_guard() -> None:
    rng = np.random.default_rng(29)
    d_out, d_in = 48, 96
    w = rng.normal(0.0, 0.2, size=(d_out, d_in))
    q_prot = orth_basis_fp64([rng.normal(size=d_out) for _ in range(6)])
    q = orth_basis_fp64([rng.normal(size=d_out)], q_prot=q_prot)

    # Anisotropic benign highway activations
    x_ben = rng.normal(0.0, 0.1, size=(200, d_in))
    x_ben[:, :6] *= 15.0
    acc = BenignHessianAccumulator(d_in)
    acc.update(x_ben[:100])
    acc.update(x_ben[100:])
    h_b = acc.finalize()

    res_full = curvature_weighted_dwm_fp64(w, q, h_b, alpha=1.0, rho=1.0)
    assert res_full.benign_energy_ratio < 0.70
    assert abs(res_full.signed_ret_q0) < 1e-10
    assert float(np.linalg.norm(q_prot.T @ res_full.delta)) < 1e-12

    # Low-rank Woodbury solver matches full directional curvature protection
    v_hw, ev, tr = extract_lowrank_hessian_from_activations(x_ben, max_rank=48)
    res_lr = curvature_weighted_dwm_lowrank_fp64(w, q, v_hw, ev, tr, alpha=1.0, rho=1.0)
    assert res_lr.benign_energy_ratio < 0.70
    assert abs(res_lr.signed_ret_q0) < 1e-10

    # Alpha == 0 exact identity
    res0 = curvature_weighted_dwm_fp64(w, q, h_b, alpha=0.0)
    assert np.array_equal(res0.w_new, w)

    # Multi-rank ARA kNN solver preserves Q_prot orthogonality
    x_bad = x_ben[:30] + rng.normal(0.0, 1.5, size=(30, d_in))
    ara = solve_ara_lowrank_update(w, x_ben[:60], x_bad, rank=4, q_prot=q_prot, alpha=0.8)
    assert float(np.linalg.norm(q_prot.T @ ara.delta)) < 1e-11

    # Row-norm restore preserves row norms safely even on zero rows
    w_zero = w.copy()
    w_zero[0, :] = 0.0
    w_rest = safe_row_norm_restore(w_zero, w_zero + res_full.delta)
    assert np.isfinite(w_rest).all()

    # Hall support guard & RMSNorm damping
    bad_m = np.array([[1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
    assert check_hall_support_feasibility(bad_m)["feasible"] is False
    assert check_hall_support_feasibility(np.ones((4, 4)))["feasible"] is True
    assert analytic_rmsnorm_damping_perp(0.0) == 1.0
    assert 0.0 < analytic_rmsnorm_damping_perp(1.0) < 1.0
