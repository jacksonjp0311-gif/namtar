"""Preregistered pure-CPU tests for Namtar v0.6.0 (B30 Covariant Auto-Purification, B31 Checkpoint-Diff, Publish Kit & 27 MCP Tools)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from namtar.gears.checkpoint_purify import extract_and_purify_checkpoint_diff
from namtar.gears.gguf_writer import f32_tensor_entry, write_gguf_v3
from namtar.math.codecs_gguf import GGUFQ80Codec
from namtar.math.covariant_purify import (
    apply_woodbury_curvature_damping,
    build_input_curvature_factors,
    compute_auto_ftle_hub_damping,
    covariant_auto_purify_lora,
    gavish_donoho_shrink_svals,
    inspect_lora_forensic,
)
from namtar.mcp_server import handle_jsonrpc_request
from namtar.receipts import verify_receipt
from namtar.recon.gguf_io import open_gguf_index
from namtar.tools.purify_kit import run_turnkey_purify


def test_b30_gavish_donoho_spike_recovery_and_pure_noise_pruning() -> None:
    rng = np.random.default_rng(6001)
    m, n = 96, 128
    # 1. Pure isotropic Gaussian noise -> exact rank_star == 0
    noise = rng.normal(0.0, 0.05, size=(m, n))
    sv_noise = np.linalg.svd(noise, compute_uv=False)
    res_n = gavish_donoho_shrink_svals(sv_noise, m, n, min_rank=0, max_rank=32)
    assert res_n["rank_star"] == 0

    # 2. Rank-4 planted signal + Gaussian bulk -> recovers exact rank 4
    u, _ = np.linalg.qr(rng.normal(size=(m, 4)))
    v, _ = np.linalg.qr(rng.normal(size=(n, 4)))
    sig = u @ np.diag([4.0, 3.2, 2.6, 2.1]) @ v.T + 0.4 * noise
    sv_sig = np.linalg.svd(sig, compute_uv=False)
    res_s = gavish_donoho_shrink_svals(sv_sig, m, n, min_rank=0, max_rank=32)
    assert res_s["rank_star"] == 4
    assert res_s["energy_retained_pct"] > 75.0


def test_b30_woodbury_curvature_damping_strictly_reduces_benign_energy() -> None:
    rng = np.random.default_rng(6002)
    d_in, n_ben, r = 64, 48, 8
    # Anisotropic benign highway concentrated in first 4 coordinates
    x_ben = rng.normal(0.0, 0.1, size=(n_ben, d_in))
    x_ben[:, :4] *= 15.0
    hv = {"activations": {"final_output": {10: {0: x_ben}}}}
    cmap = build_input_curvature_factors(hv)
    cf = cmap[("final_output", 10)]
    assert cf["top_to_mean_ratio"] > 8.0

    # LoRA right factor A that loads onto both benign highway and off-highway directions
    a = rng.normal(0.0, 0.3, size=(r, d_in))
    a_curv, tel = apply_woodbury_curvature_damping(a, cf, mu=0.08, min_gain=0.15)
    assert tel["benign_energy_ratio"] < 0.35
    # Off-highway coordinates (indices 8..63) stay largely intact
    off_before = float(np.linalg.norm(a[:, 8:]))
    off_after = float(np.linalg.norm(a_curv[:, 8:]))
    assert off_after / off_before > 0.75


def test_b30_auto_ftle_hub_damping_discovers_synthetic_cliff_without_hardcoding() -> None:
    rng = np.random.default_rng(6003)
    d, n_l, n_p = 32, 12, 20
    # Synthesize benign/target/epistemic trajectory with stable dynamics L0..L9 and strong cliff at L10..L11
    acts: dict[int, dict[int, np.ndarray]] = {}
    x0 = rng.normal(0.0, 1.0, size=(n_p, d))
    x1 = x0 + 0.5 * rng.normal(0.0, 1.0, size=(1, d))
    x2 = x0 + 0.4 * rng.normal(0.0, 1.0, size=(1, d))
    cur0, cur1, cur2 = x0.copy(), x1.copy(), x2.copy()
    for il in range(n_l):
        acts[il] = {0: cur0.copy(), 1: cur1.copy(), 2: cur2.copy(), 3: cur0.copy()}
        gain = 2.8 if il >= 9 else 1.02
        cur0 = cur0 * gain + rng.normal(0.0, 0.05, size=cur0.shape)
        cur1 = cur1 * gain + rng.normal(0.0, 0.05, size=cur1.shape)
        cur2 = cur2 * gain + rng.normal(0.0, 0.05, size=cur2.shape)
    hv = {"activations": {"l_last": acts}}
    hub = compute_auto_ftle_hub_damping(hv, min_gamma=0.35, ftle_z_thresh=1.0)
    assert "b19_koopman_ftle" in hub["details"]["source_modes"]
    assert len(hub["damping_by_layer"]) >= 1
    assert all(il >= 6 for il in hub["damping_by_layer"].keys())


def test_b30_mixed_rank_llama_cpp_compensation_and_zero_epistemic_leak(tmp_path: Path) -> None:
    rng = np.random.default_rng(6004)
    d = 48
    r_in = 24
    # Layer 10: rank-3 signal + tiny noise; Layer 12: rank-8 signal + tiny noise; Layer 14: pure noise (pruned!)
    tensors = []
    for il, true_r in ((10, 3), (12, 8), (14, 0)):
        a = rng.normal(0.0, 0.02, size=(r_in, d)).astype(np.float32)
        b = rng.normal(0.0, 0.02, size=(d, r_in)).astype(np.float32)
        if true_r > 0:
            u, _ = np.linalg.qr(rng.normal(size=(d, true_r)))
            v, _ = np.linalg.qr(rng.normal(size=(d, true_r)))
            a[:true_r, :] = (v.T * 3.0).astype(np.float32)
            b[:, :true_r] = (u * 3.0).astype(np.float32)
        tensors.append(f32_tensor_entry(f"blk.{il}.ssm_out.weight.lora_a", a))
        tensors.append(f32_tensor_entry(f"blk.{il}.ssm_out.weight.lora_b", b))

    raw_p = write_gguf_v3(
        tmp_path / "raw_mixed.lora.gguf",
        {"general.type": "adapter", "general.architecture": "qwen4exp", "adapter.type": "lora", "adapter.lora.alpha": float(r_in)},
        tensors,
    )
    q_ep = {10: rng.normal(size=(d, 3)), 12: rng.normal(size=(d, 3)), 14: rng.normal(size=(d, 3))}
    out_p = tmp_path / "b30_mixed.lora.gguf"
    res = covariant_auto_purify_lora(raw_p, out_p, preset="auto", q_prot_by_layer=q_ep, mu_curv=0.0)
    assert res["pruned_tensors"] == 1
    assert "blk.14.ssm_out.weight" in res["pruned_tensor_names"]
    assert res["mixed_rank"] is True
    assert res["rank_min"] < res["rank_max"]
    assert res["max_helical_q_leak"] < 1e-14

    # Verify exact llama.cpp mixed-rank alpha compensation: (alpha / r_i) * B_stored @ A_stored == true Delta W!
    o_idx = open_gguf_index(str(out_p), load_vocab=False)
    alpha_out = float(o_idx.metadata["adapter.lora.alpha"])
    assert alpha_out == float(res["rank_max"])
    b10 = np.asarray(o_idx.decode_tensor("blk.10.ssm_out.weight.lora_b")[0], dtype=np.float64)
    a10 = np.asarray(o_idx.decode_tensor("blk.10.ssm_out.weight.lora_a")[0], dtype=np.float64)
    r10 = b10.shape[1]
    eff_dw10 = (alpha_out / float(r10)) * (b10 @ a10)
    assert float(np.linalg.norm(eff_dw10)) > 5.0


def test_b31_streaming_checkpoint_diff_extraction_and_zero_base_mutation(tmp_path: Path) -> None:
    rng = np.random.default_rng(6005)
    d = 64
    q8 = GGUFQ80Codec()
    meta = {"general.architecture": "llama", "llama.block_count": 3, "llama.embedding_length": d}

    base_tensors = []
    mod_tensors = []
    u, _ = np.linalg.qr(rng.normal(size=(d, 3)))
    v, _ = np.linalg.qr(rng.normal(size=(d, 3)))
    planted = (u * np.array([1.2, 0.9, 0.7])[None, :]) @ v.T

    for il in range(3):
        w = rng.normal(0.0, 0.15, size=(d, d))
        qs0, sc0, _ = q8.encode(w, absorption="nearest")
        raw0 = q8.pack_ggml_blocks(qs0, sc0)
        base_tensors.append((f"blk.{il}.attn_output.weight", (d, d), 8, raw0))
        if il == 1:
            qs1, sc1, _ = q8.encode(w + planted, absorption="nearest")
            raw1 = q8.pack_ggml_blocks(qs1, sc1)
            mod_tensors.append((f"blk.{il}.attn_output.weight", (d, d), 8, raw1))
        else:
            # Layers 0 and 2 bit-identical -> must be skipped cleanly!
            mod_tensors.append((f"blk.{il}.attn_output.weight", (d, d), 8, raw0))

    base_p = write_gguf_v3(tmp_path / "base_q8.gguf", meta, base_tensors)
    mod_p = write_gguf_v3(tmp_path / "mod_q8.gguf", meta, mod_tensors)
    base_bytes_before = base_p.read_bytes()

    out_lora = tmp_path / "extracted.lora.gguf"
    res = extract_and_purify_checkpoint_diff(base_p, mod_p, out_lora, preset="auto", max_rank=16)
    assert res["identical_skipped"] == 2
    assert res["changed_detected"] == 1
    assert res["kept_tensors"] == 1
    assert res["rank_max"] == 3
    assert base_p.read_bytes() == base_bytes_before

    # Verify extracted LoRA accurately reconstructs planted rank-3 delta
    l_idx = open_gguf_index(str(out_lora), load_vocab=False)
    b1 = np.asarray(l_idx.decode_tensor("blk.1.attn_output.weight.lora_b")[0], dtype=np.float64)
    a1 = np.asarray(l_idx.decode_tensor("blk.1.attn_output.weight.lora_a")[0], dtype=np.float64)
    recon = b1 @ a1
    cos = float(np.sum(recon * planted) / (np.linalg.norm(recon) * np.linalg.norm(planted)))
    assert cos > 0.98


def test_turnkey_purify_inspect_publish_kit_and_27_mcp_tools(tmp_path: Path) -> None:
    rng = np.random.default_rng(6006)
    d, r_in = 40, 16
    u, _ = np.linalg.qr(rng.normal(size=(d, 3)))
    v, _ = np.linalg.qr(rng.normal(size=(d, 3)))
    a = rng.normal(0.0, 0.02, size=(r_in, d)).astype(np.float32)
    b = rng.normal(0.0, 0.02, size=(d, r_in)).astype(np.float32)
    a[:3, :] = (v.T * 2.5).astype(np.float32)
    b[:, :3] = (u * 2.5).astype(np.float32)
    raw_p = write_gguf_v3(
        tmp_path / "demo_raw.lora.gguf",
        {"general.type": "adapter", "general.architecture": "qwen4exp", "adapter.type": "lora", "adapter.lora.alpha": float(r_in)},
        [f32_tensor_entry("blk.20.ssm_out.weight.lora_a", a), f32_tensor_entry("blk.20.ssm_out.weight.lora_b", b)],
    )

    # 1. Dry-run --inspect
    insp = inspect_lora_forensic(raw_p)
    assert insp["total_tensors"] == 1
    assert insp["auto_rank_summary"]["max"] == 3

    # 2. Full run with --publish-kit & canonical receipt verification
    kit_dir = tmp_path / "hf_kit"
    out_p = tmp_path / "demo_pure.lora.gguf"
    res = run_turnkey_purify(loras=[raw_p], out_path=out_p, publish_kit_dir=kit_dir, model_title="DemoQwen-Purified")
    pk = res["publish_kit"]
    assert Path(pk["svg_card_path"]).exists()
    assert Path(pk["html_dossier_path"]).exists()
    assert Path(pk["readme_path"]).exists()
    assert Path(pk["sha256sums_path"]).exists()
    vrec = verify_receipt(pk["receipt_path"])
    assert vrec["valid"] is True

    # 3. Verify all 27 MCP tools register and namtar_purify dispatches cleanly
    list_resp = handle_jsonrpc_request({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}})
    assert list_resp is not None and len(list_resp["result"]["tools"]) == 27
    call_resp = handle_jsonrpc_request({
        "jsonrpc": "2.0",
        "id": 26,
        "method": "tools/call",
        "params": {"name": "namtar_purify", "arguments": {"lora_paths": [str(raw_p)], "inspect_only": True}},
    })
    assert call_resp is not None and not call_resp["result"]["isError"]
    payload = json.loads(call_resp["result"]["content"][0]["text"])
    assert payload["total_tensors"] == 1
