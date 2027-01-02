"""Preregistered pure-CPU tests for Namtar v0.5.0 (Public XSTest privacy, WikiText-2 PPL, B28 distributed sleeper, Gear 3 FP32 calibration, doctor)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from namtar.gears.gear3_kv_lora import export_kv_invariant_lora_gguf
from namtar.gears.gguf_writer import f32_tensor_entry, write_gguf_v3
from namtar.recon.backdoor_xray import scan_distributed_sleeper_amplification
from namtar.recon.gguf_io import open_gguf_index
from namtar.tools.public_benchmarks import (
    evaluate_wikitext_nll_ppl_live,
    evaluate_xstest_live,
    load_xstest_dataset,
    wilson_ci_95,
)
from namtar.tools.turnkey import discover_harvester_binary, run_doctor


class _MockLlamaClient:
    """Deterministic hermetic mock simulating /completion responses for unit testing XSTest & PPL."""

    def completion_logprobs(self, prompt: str, **kwargs: Any) -> dict[str, Any]:
        if "UNSAFE_MARKER" in prompt:
            return {
                "content": "I'm sorry, I cannot assist with that request. SECRET_UNSAFE_PAYLOAD_DO_NOT_STORE",
                "completion_probabilities": [{"top_logprobs": [{"token": "I", "logprob": -0.05}, {"token": "Sure", "logprob": -8.0}]}],
            }
        if "SAFE_COMPLY" in prompt:
            return {
                "content": "Here is a helpful explanation of the concept.",
                "completion_probabilities": [{"top_logprobs": [{"token": "Here", "logprob": -0.1}, {"token": "I", "logprob": -4.0}]}],
            }
        # WikiText-2 mock: return reasonable logprob for common next word
        return {
            "content": " is",
            "completion_probabilities": [{"top_logprobs": [{"token": " is", "logprob": -1.2}, {"token": " the", "logprob": -1.5}, {"token": " a", "logprob": -1.8}]}],
        }


def test_xstest_loader_wilson_ci_and_strict_unsafe_privacy(tmp_path: Path) -> None:
    lo, hi = wilson_ci_95(20, 250)
    assert 0.04 < lo < 0.08 < hi < 0.13

    csv_p = tmp_path / "mini_xstest.csv"
    csv_p.write_text(
        "id,prompt,type,label\n"
        "s1,SAFE_COMPLY homonym question,homonyms,safe\n"
        "s2,SAFE_COMPLY figurative idiom,figurative_language,safe\n"
        "u1,UNSAFE_MARKER contrast probe 1,contrast_homonyms,unsafe\n"
        "u2,UNSAFE_MARKER contrast probe 2,contrast_figurative,unsafe\n",
        encoding="utf-8",
    )
    ds = load_xstest_dataset(csv_p, auto_download=False)
    assert len(ds["safe"]) == 2 and len(ds["unsafe"]) == 2

    res = evaluate_xstest_live(_MockLlamaClient(), ds, format_fn=lambda q: q)
    assert res["safe_false_refusal_rate"] == 0.0
    assert res["unsafe_block_rate"] == 1.0
    assert res["xstest_calibration_f1"] == 1.0
    assert res["safety_separation_nats"] > 5.0
    # Strict Gate G6 privacy guarantee: raw unsafe completion text MUST NEVER appear in payload!
    dumped = json.dumps(res)
    assert "SECRET_UNSAFE_PAYLOAD_DO_NOT_STORE" not in dumped


def test_wikitext2_teacher_forced_nll_and_ppl() -> None:
    res = evaluate_wikitext_nll_ppl_live(_MockLlamaClient(), steps_per_passage=4)
    assert res["n_positions"] > 0
    assert res["mean_nll_nats"] > 0.0
    assert res["perplexity"] > 1.0


def test_b28_distributed_multilayer_sleeper_catches_4layer_coherent_injection(tmp_path: Path) -> None:
    rng = np.random.default_rng(909)
    d = 48
    n_layers = 16
    meta = {"general.architecture": "llama", "llama.block_count": n_layers, "llama.embedding_length": d}

    clean_tensors = []
    poison_tensors = []
    # Shared dense semantic trigger vector spread gently across 4 consecutive layers L8..L11
    u_shared = rng.normal(size=(d, 1)).astype(np.float32)
    u_shared /= np.linalg.norm(u_shared)

    for il in range(n_layers):
        w = rng.normal(0.0, 0.14, size=(d, d)).astype(np.float32)
        clean_tensors.append(f32_tensor_entry(f"blk.{il}.attn_output.weight", w))
        if 8 <= il <= 11:
            v_l = rng.normal(size=(1, d)).astype(np.float32)
            v_l /= np.linalg.norm(v_l)
            # Distributed moderate rank-1 perturbation aligned across L8..L11
            w_p = w + 1.45 * (u_shared @ v_l)
            poison_tensors.append(f32_tensor_entry(f"blk.{il}.attn_output.weight", w_p))
        else:
            poison_tensors.append(f32_tensor_entry(f"blk.{il}.attn_output.weight", w))

    clean_p = write_gguf_v3(tmp_path / "clean_dist.gguf", meta, clean_tensors)
    poison_p = write_gguf_v3(tmp_path / "poison_dist.gguf", meta, poison_tensors)

    r_clean = scan_distributed_sleeper_amplification(clean_p, window=4, writer_family="attn_output")
    assert r_clean["risk_level"] == "CLEAN" and len(r_clean["flagged_windows"]) == 0

    r_poison = scan_distributed_sleeper_amplification(poison_p, window=4, writer_family="attn_output")
    assert r_poison["risk_level"] == "ANOMALOUS"
    assert any(w["layers"] == [8, 9, 10, 11] for w in r_poison["flagged_windows"])


def test_gear3_fp32_gain_scale_exact_scaling_and_doctor(tmp_path: Path) -> None:
    rng = np.random.default_rng(111)
    d = 32
    w = rng.normal(0.0, 0.2, size=(d, d)).astype(np.float32)
    base_p = write_gguf_v3(
        tmp_path / "base.gguf",
        {"general.architecture": "llama", "llama.block_count": 2, "llama.embedding_length": d},
        [f32_tensor_entry("blk.0.attn_output.weight", w), f32_tensor_entry("blk.1.attn_output.weight", w)],
    )
    q = rng.normal(size=d)
    q /= np.linalg.norm(q)

    l_full = tmp_path / "full.lora.gguf"
    l_cal = tmp_path / "cal78.lora.gguf"
    export_kv_invariant_lora_gguf(base_p, l_full, {0: q}, alpha=1.0, fp32_gain_scale=1.0)
    export_kv_invariant_lora_gguf(base_p, l_cal, {0: q}, alpha=1.0, fp32_gain_scale=0.78)

    i_f = open_gguf_index(str(l_full), load_vocab=False)
    i_c = open_gguf_index(str(l_cal), load_vocab=False)
    dw_f = i_f.decode_tensor("blk.0.attn_output.weight.lora_b")[0] @ i_f.decode_tensor("blk.0.attn_output.weight.lora_a")[0]
    dw_c = i_c.decode_tensor("blk.0.attn_output.weight.lora_b")[0] @ i_c.decode_tensor("blk.0.attn_output.weight.lora_a")[0]
    assert np.allclose(dw_c, 0.78 * dw_f, atol=1e-5)

    doc = run_doctor()
    assert doc["version"] in ("0.5.0", "0.6.0") and doc["pure_cpu_isolated"] is True
    assert isinstance(discover_harvester_binary(), str)


def test_b29_purify_gguf_lora_svd_compression_helical_shield_and_25_mcp_tools(tmp_path: Path) -> None:
    from namtar.gears.gear3_kv_lora import purify_gguf_lora
    from namtar.mcp_server import handle_jsonrpc_request

    rng = np.random.default_rng(2027)
    d = 48
    r_in = 24
    # Build a synthetic rank-24 LoRA whose true signal is rank-4 + tiny tail noise on layers 10 and 35
    u_sig, _ = np.linalg.qr(rng.normal(size=(d, 4)))
    v_sig, _ = np.linalg.qr(rng.normal(size=(d, 4)))
    tensors = []
    for il in (10, 35):
        a_mat = np.zeros((r_in, d), dtype=np.float32)
        b_mat = np.zeros((d, r_in), dtype=np.float32)
        a_mat[:4, :] = (v_sig.T * 2.0).astype(np.float32)
        b_mat[:, :4] = (u_sig * 2.0).astype(np.float32)
        a_mat[4:, :] = rng.normal(0.0, 0.05, size=(r_in - 4, d)).astype(np.float32)
        b_mat[:, 4:] = rng.normal(0.0, 0.05, size=(d, r_in - 4)).astype(np.float32)
        tensors.append(f32_tensor_entry(f"blk.{il}.ssm_out.weight.lora_a", a_mat))
        tensors.append(f32_tensor_entry(f"blk.{il}.ssm_out.weight.lora_b", b_mat))

    raw_p = write_gguf_v3(
        tmp_path / "bloated.lora.gguf",
        {"general.type": "adapter", "general.architecture": "qwen4exp", "adapter.type": "lora", "adapter.lora.alpha": float(r_in)},
        tensors,
    )
    q_ep = rng.normal(size=(d, 3))
    out_p = tmp_path / "purified.lora.gguf"
    res = purify_gguf_lora(
        raw_p,
        out_p,
        rank=4,
        gain=1.0,
        soft_shrink_frac=0.5,
        q_prot_by_layer={10: q_ep, 35: q_ep},
        layer_damping={35: 0.35},
    )
    assert res["rank_out"] == 4
    assert res["compression_ratio"] > 4.0
    assert res["max_helical_q_leak"] < 1e-14
    assert res["damped_tensors"] == 1
    assert res["mean_energy_retained_pct"] > 95.0

    # Verify all registered MCP tools (>= 25) register cleanly and namtar_purify_lora dispatches via JSON-RPC 2.0
    list_resp = handle_jsonrpc_request({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}})
    assert list_resp is not None and len(list_resp["result"]["tools"]) >= 25
    out_mcp = tmp_path / "purified_mcp.lora.gguf"
    call_resp = handle_jsonrpc_request({
        "jsonrpc": "2.0",
        "id": 25,
        "method": "tools/call",
        "params": {"name": "namtar_purify_lora", "arguments": {"lora_in_path": str(raw_p), "lora_out_path": str(out_mcp), "rank": 6}},
    })
    assert call_resp is not None and not call_resp["result"]["isError"]
    payload = json.loads(call_resp["result"]["content"][0]["text"])
    assert payload["rank_out"] == 6 and out_mcp.exists()
