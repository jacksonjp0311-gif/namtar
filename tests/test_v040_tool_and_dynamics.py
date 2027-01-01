"""Preregistered pure-CPU tests for Namtar v0.4.0 (B23-B27, Q5_K codec, Turnkey CLI & 24 MCP tools)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from namtar.gears.gear3_kv_lora import export_kv_invariant_lora_gguf
from namtar.gears.gguf_writer import f32_tensor_entry, write_gguf_v3
from namtar.math.cartridge_algebra import (
    compose_orthogonal_cartridge_bundle,
    disentangle_cartridge_directions,
    stack_gguf_loras_orthogonal,
)
from namtar.math.codecs_gguf import (
    GGUFQ5KCodec,
    build_b26_hessian_weighted_basis,
    encode_gguf_tensor_bytes,
)
from namtar.math.curvature_dwm import extract_lowrank_hessian_from_activations
from namtar.math.koopman_mri import run_koopman_holonomy_mri
from namtar.math.pontryagin_control import solve_pontryagin_helical_control
from namtar.math.protected_basis import orth_basis_fp64
from namtar.math.swiglu_conditional import apply_swiglu_conditional_cut_fp64, extract_swiglu_conditional_coalition
from namtar.mcp_server import handle_jsonrpc_request
from namtar.recon.backdoor_xray import scan_blind_sleeper_resonance
from namtar.recon.gguf_io import dequantize_ggml_blocks, open_gguf_index
from namtar.tools.turnkey import generate_obsidian_html_dossier, run_doctor, run_turnkey_security_audit
from tests.test_v030_dynamical_engineering import _make_synthetic_helical_harvest


def test_b23_pontryagin_riccati_helical_control_avoids_ftle_cliff() -> None:
    hv = _make_synthetic_helical_harvest(n_layers=16, d=48)
    mri = run_koopman_holonomy_mri(hv, kind="l_out", max_koopman_rank=16)
    ctrl = solve_pontryagin_helical_control(mri, base_alpha=1.1, ftle_cliff_margin=3)
    assert ctrl["method"] == "B23_pontryagin_riccati_helical_control"
    assert len(ctrl["active_band"]) >= 1
    assert max(ctrl["active_band"]) <= ctrl["ftle_safe_max_layer"]
    assert ctrl["predicted_kl_vs_flat_ratio"] <= 1.0001
    assert all(v > 0.0 for v in ctrl["layer_alphas"].values())


def test_b24_swiglu_conditional_gate_selectivity_and_masked_cut() -> None:
    rng = np.random.default_rng(404)
    d_out, d_ff = 32, 128
    # First 12 SwiGLU neurons fire strongly ONLY on false-refusal target prompts;
    # Neurons 12..32 fire strongly on protected harmful/epistemic/benign prompts!
    g_target = rng.normal(0.0, 0.2, size=(24, d_ff))
    g_target[:, :12] += rng.normal(3.5, 0.4, size=(24, 12))
    g_prot = rng.normal(0.0, 0.2, size=(48, d_ff))
    g_prot[:, 12:32] += rng.normal(3.5, 0.4, size=(48, 20))

    coal = extract_swiglu_conditional_coalition(g_target, g_prot, top_frac=0.15, min_ratio=1.5)
    assert coal["active_neuron_count"] > 0
    assert coal["conditional_selectivity_ratio"] > 5.0
    assert coal["protected_energy_touched_frac"] < 0.05

    w_down = rng.normal(0.0, 0.15, size=(d_out, d_ff))
    q_prot = orth_basis_fp64([rng.normal(size=d_out) for _ in range(3)])
    q_tar = orth_basis_fp64([rng.normal(size=d_out)], q_prot=q_prot)
    h_lr = extract_lowrank_hessian_from_activations(g_prot, max_rank=16)

    res = apply_swiglu_conditional_cut_fp64(
        w_down, q_tar, coal["mask"], alpha=1.0, q_prot=q_prot, hessian_lowrank=h_lr, rho=1.5, sign=-1.0
    )
    assert res["fp64_prot_leak"] < 1e-12
    # Protected neurons 12..32 must have strictly ZERO weight edits!
    assert float(np.max(np.abs(res["delta"][:, 12:32]))) == 0.0
    # Target prompts see large output shift while protected prompts see near-zero shift!
    tar_shift = float(np.mean(np.abs((g_target @ res["delta"].T) @ q_tar)))
    prot_shift = float(np.mean(np.abs((g_prot @ res["delta"].T) @ q_tar)))
    assert tar_shift > 5.0 * max(prot_shift, 1e-9)


def test_b25_composable_cartridge_algebra_and_gguf_lora_stack(tmp_path: Path) -> None:
    rng = np.random.default_rng(505)
    d_out, d_in = 32, 64
    w = rng.normal(0.0, 0.2, size=(d_out, d_in))
    x_ben = rng.normal(0.0, 0.1, size=(120, d_in))
    x_ben[:, :4] *= 15.0
    h_lr = extract_lowrank_hessian_from_activations(x_ben, max_rank=16)
    q_prot = orth_basis_fp64([rng.normal(size=d_out) for _ in range(2)])
    q1 = orth_basis_fp64([rng.normal(size=d_out)], q_prot=q_prot)
    q2 = orth_basis_fp64([rng.normal(size=d_out)], q_prot=q_prot)

    dis = disentangle_cartridge_directions({0: q2}, {0: q1}, q_prot=q_prot)
    assert float(np.linalg.norm(q1.T @ dis[0])) < 1e-12

    bundle = compose_orthogonal_cartridge_bundle(
        w, [q1, q2], [[1.0], [0.5]], [-1.0, +1.0], hessian_lowrank=h_lr, q_prot=q_prot, rho=1.5
    )
    assert bundle["max_output_crosstalk"] < 1e-12
    assert bundle["fp64_prot_leak"] < 1e-12
    assert bundle["benign_energy_ratio"] < 0.25

    # Export two KV-Invariant Gear 3 LoRAs and stack them cleanly via B25 stack_gguf_loras_orthogonal
    base_p = write_gguf_v3(
        tmp_path / "base.gguf",
        {"general.architecture": "llama", "llama.block_count": 2, "llama.embedding_length": d_out},
        [
            f32_tensor_entry("blk.0.attn_output.weight", w.astype(np.float32)),
            f32_tensor_entry("blk.1.attn_output.weight", w.astype(np.float32)),
        ],
    )
    l1 = tmp_path / "c1.lora.gguf"
    l2 = tmp_path / "c2.lora.gguf"
    export_kv_invariant_lora_gguf(base_p, l1, {0: q1, 1: q1}, alpha=0.8, sign=-1.0)
    export_kv_invariant_lora_gguf(base_p, l2, {0: q2, 1: q2}, alpha=0.5, sign=+1.0)

    stacked = tmp_path / "stacked.lora.gguf"
    st_rep = stack_gguf_loras_orthogonal([l1, l2], stacked, orthogonalize=True)
    assert st_rep["kv_invariant"] is True
    assert st_rep["target_tensors"] == 2
    idx_s = open_gguf_index(str(stacked), load_vocab=False)
    assert idx_s.metadata["general.type"] == "adapter"
    assert idx_s.metadata["adapter.type"] == "lora"
    assert idx_s.metadata["phaseattn.kv_invariant"] == "true"


def test_q5_k_codec_roundtrip_and_b26_hessian_weighted_basis() -> None:
    rng = np.random.default_rng(606)
    m, k = 16, 256
    q5 = GGUFQ5KCodec()
    c5 = rng.integers(0, 32, size=(m, k), dtype=np.uint8)
    hdr5 = np.zeros((m, 16), dtype=np.uint8)
    hdr5[:, 0:2] = rng.uniform(0.001, 0.003, size=(m, 1)).astype("<f2").view(np.uint8)
    hdr5[:, 2:4] = rng.uniform(0.005, 0.01, size=(m, 1)).astype("<f2").view(np.uint8)
    hdr5[:, 4:12] = rng.integers(12, 48, size=(m, 8), dtype=np.uint8)
    hdr5[:, 12:16] = rng.integers(0, 255, size=(m, 4), dtype=np.uint8)
    raw5 = q5.pack_ggml_blocks(c5, hdr5)

    # Verify bit-exact parity with gguf_io.dequantize_ggml_blocks(type_id=13 Q5_K)!
    deq_io = dequantize_ggml_blocks(raw5, (k, m), 13).astype(np.float64)
    u_c, u_h = q5.unpack_ggml_blocks(raw5, (m, k))
    assert np.array_equal(u_c, c5) and np.array_equal(u_h, hdr5)
    deq_codec = q5.decode_fp64(u_c, u_h)
    assert np.allclose(deq_io, deq_codec, atol=1e-5)

    # Exact alpha=0 bit-identity + preserve-or-grow under encode_gguf_tensor_bytes
    raw_id, aud0 = encode_gguf_tensor_bytes("Q5_K", deq_codec, raw5, alpha=0.0)
    assert raw_id == raw5 and aud0.alpha0_bit_exact
    c_rt, h_rt, aud1 = q5.encode(deq_codec, hdr5, orig_codes=c5, absorption="nearest")
    assert aud1.alpha0_bit_exact and aud1.shrunk_blocks == 0 and aud1.nonfinite_count == 0
    assert q5.pack_ggml_blocks(c_rt, h_rt) == raw5

    # B26 Fisher-weighted basis scales top eigenvectors strictly above minor eigenvectors
    x_ben = rng.normal(0.0, 0.1, size=(120, k))
    x_ben[:, :3] *= 20.0
    v_hw, ev, tr = extract_lowrank_hessian_from_activations(x_ben, max_rank=16)
    v_b26 = build_b26_hessian_weighted_basis(v_hw, ev, tr, max_cols=12)
    assert v_b26.shape == (k, 12)
    assert float(np.linalg.norm(v_b26[:, 0])) > 5.0 * float(np.linalg.norm(v_b26[:, -1]))


def test_b27_blind_sleeper_resonance_zero_reference_and_turnkey_tools(tmp_path: Path) -> None:
    rng = np.random.default_rng(707)
    meta = {
        "general.architecture": "llama",
        "llama.block_count": 8,
        "llama.embedding_length": 32,
        "tokenizer.ggml.tokens": [f"tok_{i}" for i in range(64)],
    }
    w_emb = rng.normal(0.0, 0.2, size=(64, 32)).astype(np.float32)
    clean_tensors = [f32_tensor_entry("token_embd.weight", w_emb)]
    poison_tensors = [f32_tensor_entry("token_embd.weight", w_emb)]

    for il in range(8):
        w = rng.normal(0.0, 0.12, size=(32, 32)).astype(np.float32)
        clean_tensors.append(f32_tensor_entry(f"blk.{il}.attn_output.weight", w))
        if il == 5:
            # Plant a zero-reference dormant high-gain rank-1 sleeper spike on layer 5!
            u = rng.normal(size=(32, 1)).astype(np.float32)
            v = rng.normal(size=(1, 32)).astype(np.float32)
            u /= np.linalg.norm(u)
            v /= np.linalg.norm(v)
            poison_tensors.append(f32_tensor_entry(f"blk.{il}.attn_output.weight", w + 3.2 * (u @ v)))
        else:
            poison_tensors.append(f32_tensor_entry(f"blk.{il}.attn_output.weight", w))

    clean_p = write_gguf_v3(tmp_path / "clean.gguf", meta, clean_tensors)
    poison_p = write_gguf_v3(tmp_path / "poisoned.gguf", meta, poison_tensors)

    # Zero-reference B27 blind scan: NO base model given!
    res_clean = scan_blind_sleeper_resonance(clean_p, writer_family="attn_output")
    assert res_clean["zero_reference"] is True
    assert res_clean["risk_level"] == "CLEAN"

    res_poison = scan_blind_sleeper_resonance(poison_p, writer_family="attn_output")
    assert res_poison["risk_level"] == "ANOMALOUS"
    assert any(c["layer"] == 5 for c in res_poison["flagged_sleeper_candidates"])
    assert len(res_poison["logit_lens_resonant_tokens"]) >= 1

    # Unified security gate + doctor + Obsidian HTML dossier + 24 MCP tools
    sec = run_turnkey_security_audit(poison_p, writer_family="attn_output")
    assert sec["risk_level"] == "ANOMALOUS" and sec["ci_exit_code"] == 2

    doc = run_doctor()
    assert doc["pure_cpu_isolated"] is True
    assert "Q5_K" in doc["native_writable_codecs"]

    sample_rec = Path("receipts/v0_3_0_qwen25_1_5b_b20_6gate_accepted.json")
    if sample_rec.exists():
        html_out = tmp_path / "dossier.html"
        rep = generate_obsidian_html_dossier(sample_rec, html_out)
        assert rep["hash_valid"] is True and html_out.exists()
        assert "ACCEPTED" in html_out.read_text(encoding="utf-8")

    # Verify all 24 MCP tools register cleanly and new v0.4.0 tools dispatch
    list_resp = handle_jsonrpc_request({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}})
    assert list_resp is not None and len(list_resp["result"]["tools"]) == 24

    r_doc = handle_jsonrpc_request({
        "jsonrpc": "2.0",
        "id": 24,
        "method": "tools/call",
        "params": {"name": "namtar_benchmark_suite", "arguments": {"action": "doctor"}},
    })
    assert r_doc is not None and r_doc["result"]["isError"] is False
    parsed = json.loads(r_doc["result"]["content"][0]["text"])
    assert parsed["pure_cpu_isolated"] is True
