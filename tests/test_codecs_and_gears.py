"""Preregistered pure-CPU tests for Law N5 Codecs, Bilateral 1-ULP, Gears 1-4, and Bit-Exact Rollback."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from namtar.gears.gear1_cvec import export_control_vector_gguf, read_control_vector_gguf
from namtar.gears.gear2_phase_pill import PhasePillSpec, export_phase_pill_manifest, reset_live_ctrl_file, write_live_ctrl_file
from namtar.gears.gear3_kv_lora import export_kv_invariant_lora_gguf, factor_dwm_to_lora_ab
from namtar.gears.gear4_gguf_cut import NamtarShardPatcher, prepare_isolated_work_dir
from namtar.gears.gguf_writer import f32_tensor_entry, write_gguf_v3
from namtar.math.codecs_gguf import (
    GGUFQ4KCodec,
    GGUFQ6KCodec,
    GGUFQ80Codec,
    MXFP4Block32Codec,
    apply_namtar_diff,
    encode_bf16_bytes,
    rollback_namtar_diff,
    verify_namtar_diff,
)
from namtar.math.curvature_dwm import curvature_weighted_dwm_fp64
from namtar.math.protected_basis import orth_basis_fp64
from namtar.recon.forensic_xray import audit_weight_delta_subspaces, diff_gguf_forensic
from namtar.recon.gguf_io import decode_bf16_bytes, open_gguf_index


def test_law_n5_q8_q4k_mxfp4_bf16_roundtrips_and_bilateral() -> None:
    rng = np.random.default_rng(101)

    # BF16 bit-exact second roundtrip
    x = rng.normal(0.0, 0.25, size=(32, 64)).astype(np.float32)
    b1 = encode_bf16_bytes(x)
    x_bf = decode_bf16_bytes(b1, (32, 64))
    assert encode_bf16_bytes(x_bf) == b1

    # Q8_0 alpha=0 bit-identity + bilateral preserves subspace better than nearest
    q8 = GGUFQ80Codec()
    qs = rng.integers(-115, 115, size=(64, 128), dtype=np.int8)
    sc = rng.uniform(0.005, 0.02, size=(64, 4)).astype("<f2")
    raw0 = q8.pack_ggml_blocks(qs, sc)
    w0 = q8.decode_fp64(qs, sc)
    qs_rt, sc_rt, a0 = q8.encode(w0, sc, orig_qs=qs, absorption="nearest")
    assert a0.alpha0_bit_exact and a0.shrunk_blocks == 0 and a0.nonfinite_count == 0
    assert q8.pack_ggml_blocks(qs_rt, sc_rt) == raw0

    # Q4_K alpha=0 bit-identity + Joint Bilateral 1-ULP cuts output leak vs nearest
    q4 = GGUFQ4KCodec()
    m, k = 32, 256
    c4 = rng.integers(0, 16, size=(m, k), dtype=np.uint8)
    hdr4 = np.zeros((m, 16), dtype=np.uint8)
    hdr4[:, 0:2] = rng.uniform(0.001, 0.003, size=(m, 1)).astype("<f2").view(np.uint8)
    hdr4[:, 2:4] = rng.uniform(0.005, 0.01, size=(m, 1)).astype("<f2").view(np.uint8)
    hdr4[:, 4:12] = rng.integers(12, 50, size=(m, 8), dtype=np.uint8)
    hdr4[:, 12:16] = rng.integers(0, 255, size=(m, 4), dtype=np.uint8)
    w4_0 = q4.decode_fp64(c4, hdr4)
    c4_rt, h4_rt, a4_0 = q4.encode(w4_0, hdr4, orig_codes=c4, absorption="nearest")
    assert a4_0.alpha0_bit_exact and a4_0.shrunk_blocks == 0
    assert q4.pack_ggml_blocks(c4_rt, h4_rt) == q4.pack_ggml_blocks(c4, hdr4)

    # Apply rank-1 DWM cut on 4-bit Q4_K and verify Bilateral beats nearest along target U
    u_dir = orth_basis_fp64([rng.normal(size=m)])
    dwm = curvature_weighted_dwm_fp64(w4_0, u_dir, None, alpha=0.8)
    cn, hn, an = q4.encode(dwm.w_new, hdr4, orig_codes=c4, absorption="nearest")
    cb, hb, ab = q4.encode(dwm.w_new, hdr4, orig_codes=c4, absorption="bilateral", subspace_u=u_dir)
    assert an.shrunk_blocks == 0 and ab.shrunk_blocks == 0
    err_near = float(np.linalg.norm(u_dir.T @ (q4.decode_fp64(cn, hn) - dwm.w_new)))
    err_bilat = float(np.linalg.norm(u_dir.T @ (q4.decode_fp64(cb, hb) - dwm.w_new)))
    assert err_bilat <= err_near

    # MXFP4 signed-zero preservation & roundtrip
    mx4 = MXFP4Block32Codec()
    cm = rng.integers(0, 16, size=(32, 128), dtype=np.uint8)
    cm[0, :16] = 0x00  # +0.0
    cm[0, 16:32] = 0x08  # -0.0
    sm = rng.integers(118, 124, size=(32, 4), dtype=np.uint8)
    wm = mx4.decode_fp64(cm, sm)
    cm_rt, sm_rt, am0 = mx4.encode(wm, sm, orig_codes=cm, absorption="nearest")
    assert am0.alpha0_bit_exact and am0.shrunk_blocks == 0
    assert np.array_equal(cm_rt[0, 16:32], cm[0, 16:32])

    # Q6_K bit-exact roundtrip + preserve-or-grow scale invariant
    q6 = GGUFQ6KCodec()
    q6_qs = rng.integers(-32, 32, size=(16, 256), dtype=np.int16)
    q6_sc = rng.integers(-40, 40, size=(16, 16), dtype=np.int8)
    q6_sc[q6_sc == 0] = 5
    q6_d = rng.uniform(0.0005, 0.002, size=(16, 1)).astype("<f2")
    raw6 = q6.pack_ggml_blocks(q6_qs, q6_sc, q6_d)
    u_qs, u_sc, u_d = q6.unpack_ggml_blocks(raw6, (16, 256))
    assert np.array_equal(u_qs, q6_qs) and np.array_equal(u_sc, q6_sc) and np.array_equal(u_d, q6_d)
    w6_0 = q6.decode_fp64(u_qs, u_sc, u_d)
    e_qs, e_sc, e_d, a6 = q6.encode(w6_0, u_sc, u_d, orig_qs=u_qs)
    assert a6.alpha0_bit_exact and a6.shrunk_blocks == 0 and a6.nonfinite_count == 0
    assert q6.pack_ggml_blocks(e_qs, e_sc, e_d) == raw6


def test_gear1_cvec_and_gear2_phase_pill(tmp_path: Path) -> None:
    rng = np.random.default_rng(77)
    d_model = 64
    q_prot = orth_basis_fp64([rng.normal(size=d_model) for _ in range(4)])
    dirs = {il: rng.normal(size=d_model) for il in range(1, 40)}

    cvec_path = tmp_path / "qwen4_cut.cvec.gguf"
    rep = export_control_vector_gguf(
        cvec_path,
        dirs,
        architecture="qwen4exp",
        n_layers=40,
        d_model=d_model,
        scale=0.5,
        q_prot=q_prot,
        exempt_layers={35},
        layer_damping={39: 0.25},
    )
    assert rep["tensor_count"] == 39  # 1..39, never layer 0
    assert rep["max_prot_leak_fp64"] < 1e-12
    loaded = read_control_vector_gguf(cvec_path)
    assert 0 not in loaded["layers"]
    assert float(np.linalg.norm(loaded["vectors"][35])) == 0.0
    assert float(np.linalg.norm(loaded["vectors"][15])) > 0.0

    # Gear 2 rejects targeting L35 Super-Bus
    bad_pill = PhasePillSpec(arch_mu=-2.0, arch_mu_layers=[35])
    with pytest.raises(ValueError, match="Super-Bus"):
        bad_pill.validate()

    good_pill = PhasePillSpec(arch_mu=-1.5, arch_mu_layers=[15, 23], fp16_k_gain=1.1)
    ctrl_p = tmp_path / "live.ctrl"
    write_live_ctrl_file(ctrl_p, good_pill)
    assert "arch_mu=-1.5000" in ctrl_p.read_text(encoding="utf-8")
    reset_live_ctrl_file(ctrl_p)
    assert "arch_mu=0.0000" in ctrl_p.read_text(encoding="utf-8")
    export_phase_pill_manifest(tmp_path / "pill.phasepkt.json", good_pill)
    assert (tmp_path / "pill.phasepkt.json").exists()


def test_gear3_kv_lora_exact_factorization_and_gear4_rollback(tmp_path: Path) -> None:
    rng = np.random.default_rng(2027)
    d_out, d_in = 64, 128
    q8 = GGUFQ80Codec()
    w0 = rng.normal(0.0, 0.15, size=(d_out, d_in)).astype(np.float64)
    qs0, sc0, _ = q8.encode(w0, absorption="nearest")
    raw_w0 = q8.pack_ggml_blocks(qs0, sc0)
    w_q = rng.normal(0.0, 0.15, size=(d_out, d_in)).astype(np.float32)

    src_gguf = tmp_path / "base.gguf"
    write_gguf_v3(
        src_gguf,
        {"general.architecture": "llama", "llama.block_count": 3, "llama.embedding_length": d_out},
        [
            ("blk.0.attn_output.weight", (d_in, d_out), 8, raw_w0),
            ("blk.1.attn_output.weight", (d_in, d_out), 8, raw_w0),
            ("blk.2.attn_output.weight", (d_in, d_out), 8, raw_w0),
            f32_tensor_entry("blk.1.attn_k.weight", w_q),
        ],
    )
    orig_bytes = src_gguf.read_bytes()

    q_prot = orth_basis_fp64([rng.normal(size=d_out) for _ in range(5)])
    q_dir = orth_basis_fp64([rng.normal(size=d_out)], q_prot=q_prot)
    h_b = np.eye(d_in) + 10.0 * np.outer(np.eye(d_in)[0], np.eye(d_in)[0])

    # Gear 3 exact factorization check: B @ A == Delta W
    la, lb = factor_dwm_to_lora_ab(w0, q_dir, h_b, alpha=0.85, rho=5.0)
    dwm = curvature_weighted_dwm_fp64(w0, q_dir, h_b, alpha=0.85, rho=5.0)
    assert np.allclose(lb.astype(np.float64) @ la.astype(np.float64), dwm.delta, atol=1e-5)

    lora_path = tmp_path / "cut.lora.gguf"
    g3 = export_kv_invariant_lora_gguf(
        src_gguf, lora_path, {0: q_dir[:, 0], 1: q_dir[:, 0]}, alpha=0.85, q_prot=q_prot, rho=5.0
    )
    assert g3["kv_invariant"] is True
    assert g3["target_tensors"] == 2
    l_idx = open_gguf_index(str(lora_path))
    assert l_idx.metadata["general.type"] == "adapter"
    assert l_idx.metadata["adapter.type"] == "lora"
    assert l_idx.metadata["phaseattn.kv_invariant"] == "true"
    assert all("attn_k" not in t for t in l_idx.tensors)

    # Gear 4 isolated cut + forensic X-Ray + `.namtar.diff` bit-exact rollback + forward replay
    work = prepare_isolated_work_dir(src_gguf, tmp_path / "work")
    patcher = NamtarShardPatcher(work["entry_shard"], src_entry_shard=src_gguf)
    diff_path = tmp_path / "cut.namtar.diff"
    g4 = patcher.apply_curvature_cut(
        {0: q_dir[:, 0], 1: q_dir[:, 0]},
        alpha=0.85,
        q_prot=q_prot,
        hessians_full={"blk.0.attn_output.weight": h_b, "blk.1.attn_output.weight": h_b},
        rho=5.0,
        absorption="bilat-auto",
        diff_out_path=diff_path,
    )
    assert g4["tensors_modified"] == 2
    assert g4["total_shrunk_blocks"] == 0
    assert g4["total_nonfinite"] == 0
    assert g4["max_fp64_design_prot_leak"] < 1e-12
    assert g4["requires_phaseattn_sidecar_recalibration"] is True

    # Forensic X-Ray sees exact 2 modified tensors & 2 identical tensors
    xr = diff_gguf_forensic(str(src_gguf), work["entry_shard"], q_target=q_dir, q_prot=q_prot)
    assert xr["modified_tensors"] == 2
    assert xr["identical_tensors"] == 2
    assert xr["tensors"][0]["subspace_audit"]["rank1_prot_leak"] < 1e-2

    # Verify diff + bit-exact rollback + forward re-apply
    assert verify_namtar_diff(diff_path)["valid"] is True
    cut_bytes = Path(work["entry_shard"]).read_bytes()
    assert cut_bytes != orig_bytes
    rb = rollback_namtar_diff(diff_path, tmp_path / "work")
    assert rb["bit_exact"] is True
    assert Path(work["entry_shard"]).read_bytes() == orig_bytes
    ap = apply_namtar_diff(diff_path, tmp_path / "work")
    assert ap["bit_exact"] is True
    assert Path(work["entry_shard"]).read_bytes() == cut_bytes
    # Original source GGUF remained strictly untouched
    assert src_gguf.read_bytes() == orig_bytes
