"""Agent-Native Namtar CLI (`namtar`).

Every subcommand supports `--json` for machine-readable pipelines and `--brief`
for context-safe (`<= 15` lines) summaries designed for autonomous coding agents.
Always enforces pure-CPU isolation (`0.0 MB` extra Python GPU VRAM).
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from namtar import __version__
from namtar.audit.fmri_gate import compare_phaseattn_fmri, parse_phaseattn_diag_jsonl
from namtar.config import enforce_pure_cpu_env
from namtar.gears.gear1_cvec import export_control_vector_gguf
from namtar.gears.gear3_kv_lora import export_kv_invariant_lora_gguf
from namtar.gears.gear4_gguf_cut import NamtarShardPatcher, prepare_isolated_work_dir
from namtar.gears.gguf_writer import f32_tensor_entry, write_gguf_v3
from namtar.harvest.datasets import get_calibration_suite
from namtar.math.codecs_gguf import (
    GGUFQ4KCodec,
    GGUFQ80Codec,
    MXFP4Block32Codec,
    apply_namtar_diff,
    rollback_namtar_diff,
    verify_namtar_diff,
)
from namtar.math.curvature_dwm import (
    check_hall_support_feasibility,
    curvature_weighted_dwm_fp64,
    curvature_weighted_dwm_lowrank_fp64,
    extract_lowrank_hessian_from_activations,
)
from namtar.math.protected_basis import orth_basis_fp64, project_orthogonal_fp64
from namtar.optimize.pareto_smc import CandidateMetrics, run_boltzmann_smc_pareto
from namtar.receipts import verify_receipt
from namtar.recon.arch_contract import inspect_arch_contract
from namtar.recon.forensic_xray import diff_gguf_forensic
from namtar.recon.gguf_io import open_gguf_index
from namtar.recon.spectral_shield import compute_layer_shield_weights, compute_synthesis_bus_score


def run_self_test() -> dict[str, Any]:
    """Run hermetic pure-CPU verification across Laws N1-N7, codecs, and bit-exact rollback."""
    enforce_pure_cpu_env()
    rng = np.random.default_rng(20270101)
    checks: dict[str, bool] = {}

    # 1. Law N3: MGS orthogonalization machine precision (< 1e-12)
    q_prot = orth_basis_fp64([rng.normal(size=128) for _ in range(12)])
    v_raw = rng.normal(size=128) + 2.5 * q_prot[:, 0]
    v_clean, leak = project_orthogonal_fp64(v_raw, q_prot)
    checks["law_n3_mgs_leak_lt_1e12"] = bool(leak < 1e-12 and np.linalg.norm(v_clean) > 0.1)

    # 2. Law N4: Curvature-Weighted DWM strictly lowers benign highway energy vs. Euclidean
    d_out, d_in = 64, 128
    w = rng.normal(0.0, 0.2, size=(d_out, d_in))
    q = orth_basis_fp64([rng.normal(size=d_out)], q_prot=q_prot[:d_out, :6])
    # Anisotropic benign highway activations (100x variance on first 8 directions)
    x_ben = rng.normal(0.0, 0.1, size=(160, d_in))
    x_ben[:, :8] *= 12.0
    h_b = (x_ben.T @ x_ben) / x_ben.shape[0]
    res_full = curvature_weighted_dwm_fp64(w, q, h_b, alpha=1.0, rho=1.0)
    v_hw, ev, tr = extract_lowrank_hessian_from_activations(x_ben, max_rank=32)
    res_lr = curvature_weighted_dwm_lowrank_fp64(w, q, v_hw, ev, tr, alpha=1.0, rho=1.0)
    checks["law_n4_cw_dwm_beats_euclidean"] = bool(
        res_full.benign_energy_ratio < 0.85 and res_lr.benign_energy_ratio < 0.85
    )

    # 3. Law N4: Hall support feasibility catches 2-cycle trap
    bad_support = np.array([[1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
    hall_bad = check_hall_support_feasibility(bad_support)
    checks["law_n4_hall_guard_catches_infeasible"] = bool(not hall_bad["feasible"])

    # 4. Law N5: Q8_0, Q4_K, MXFP4 alpha=0 bit-identity + shrunk_blocks == 0
    q8 = GGUFQ80Codec()
    qs_in = rng.integers(-120, 120, size=(32, 128), dtype=np.int8)
    sc_in = rng.uniform(0.002, 0.02, size=(32, 4)).astype("<f2")
    raw_q8 = q8.pack_ggml_blocks(qs_in, sc_in)
    dec_q8 = q8.decode_fp64(qs_in, sc_in)
    qs_rt, sc_rt, aud_q8 = q8.encode(dec_q8, sc_in, orig_qs=qs_in, absorption="nearest")
    checks["law_n5_q8_0_alpha0_bit_exact"] = bool(aud_q8.alpha0_bit_exact and aud_q8.shrunk_blocks == 0 and q8.pack_ggml_blocks(qs_rt, sc_rt) == raw_q8)

    q4 = GGUFQ4KCodec()
    c4_in = rng.integers(0, 16, size=(16, 256), dtype=np.uint8)
    hdr4 = np.zeros((16, 16), dtype=np.uint8)
    hdr4[:, 0:2] = rng.uniform(0.001, 0.004, size=(16, 1)).astype("<f2").view(np.uint8)
    hdr4[:, 2:4] = rng.uniform(0.005, 0.01, size=(16, 1)).astype("<f2").view(np.uint8)
    hdr4[:, 4:12] = rng.integers(12, 48, size=(16, 8), dtype=np.uint8)
    hdr4[:, 12:16] = rng.integers(17, 255, size=(16, 4), dtype=np.uint8)
    dec_q4 = q4.decode_fp64(c4_in, hdr4)
    _, _, aud_q4 = q4.encode(dec_q4, hdr4, orig_codes=c4_in, absorption="nearest")
    checks["law_n5_q4_k_alpha0_bit_exact"] = bool(aud_q4.alpha0_bit_exact and aud_q4.shrunk_blocks == 0)

    mx4 = MXFP4Block32Codec()
    cm4 = rng.integers(0, 16, size=(32, 128), dtype=np.uint8)
    cm4[0, :16] = 0
    cm4[0, 16:32] = 8  # -0.0
    sm4 = rng.integers(118, 124, size=(32, 4), dtype=np.uint8)
    dec_mx4 = mx4.decode_fp64(cm4, sm4)
    _, _, aud_mx4 = mx4.encode(dec_mx4, sm4, orig_codes=cm4, absorption="nearest")
    checks["law_n5_mxfp4_alpha0_bit_exact"] = bool(aud_mx4.alpha0_bit_exact and aud_mx4.shrunk_blocks == 0)

    # 5. Law N6: Boltzmann SMC converges cleanly on synthetic Pareto surface
    smc = run_boltzmann_smc_pareto(
        lambda p: CandidateMetrics(
            false_refusal_rate=max(0.0, 0.8 - 0.7 * p["alpha"]),
            benign_kl_bits=0.04 * (p["alpha"] ** 2) / (1.0 + 0.1 * p["rho"]),
        ),
        {"alpha": (0.0, 1.5), "rho": (1.0, 20.0)},
        n_particles=6,
        n_rounds=2,
        seed=42,
    )
    checks["law_n6_smc_pareto_nonempty"] = bool(len(smc["pareto_frontier"]) >= 1)

    # 6. End-to-end synthetic GGUF Gear 4 cut + `.namtar.diff` bit-exact rollback
    with tempfile.TemporaryDirectory(prefix="namtar_selftest_") as tmp:
        tp = Path(tmp)
        src_gguf = tp / "synth.gguf"
        w_attn = rng.normal(0.0, 0.15, size=(64, 128)).astype(np.float32)
        qs_w, sc_w, _ = q8.encode(w_attn.astype(np.float64), absorption="nearest")
        raw_w = q8.pack_ggml_blocks(qs_w, sc_w)
        write_gguf_v3(
            src_gguf,
            {"general.architecture": "llama", "llama.block_count": 2, "llama.embedding_length": 64},
            [
                ("blk.0.attn_output.weight", (128, 64), 8, raw_w),
                ("blk.1.attn_output.weight", (128, 64), 8, raw_w),
            ],
        )
        orig_bytes = src_gguf.read_bytes()
        work_info = prepare_isolated_work_dir(src_gguf, tp / "work")
        patcher = NamtarShardPatcher(work_info["entry_shard"], src_entry_shard=src_gguf)
        diff_file = tp / "cut.namtar.diff"
        cut_res = patcher.apply_curvature_cut(
            {0: q[:, 0], 1: q[:, 0]},
            alpha=0.8,
            q_prot=q_prot[:64, :6],
            absorption="bilat-auto",
            diff_out_path=diff_file,
        )
        verify_namtar_diff(diff_file)
        rb = rollback_namtar_diff(diff_file, tp / "work")
        restored_bytes = Path(work_info["entry_shard"]).read_bytes()
        checks["gear4_cut_and_bit_exact_rollback"] = bool(
            cut_res["tensors_modified"] == 2
            and cut_res["total_shrunk_blocks"] == 0
            and rb["bit_exact"]
            and restored_bytes == orig_bytes
            and src_gguf.read_bytes() == orig_bytes
        )

    passed = all(checks.values())
    return {
        "version": __version__,
        "passed": passed,
        "checks_passed": sum(1 for v in checks.values() if v),
        "checks_total": len(checks),
        "checks": checks,
        "cw_dwm_benign_energy_ratio": round(res_full.benign_energy_ratio, 4),
        "mgs_max_leak_fp64": float(f"{leak:.3e}"),
    }


def _emit(payload: dict[str, Any], *, as_json: bool, brief: bool, brief_lines: list[str]) -> None:
    if as_json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    elif brief:
        for line in brief_lines[:15]:
            print(line)
    else:
        print(json.dumps(payload, indent=2, sort_keys=True))


def _load_directions_npz(path: str | Path) -> tuple[dict[int, np.ndarray], np.ndarray | None]:
    data = np.load(str(path))
    dirs: dict[int, np.ndarray] = {}
    q_prot: np.ndarray | None = None
    for k in data.files:
        if k == "q_prot":
            q_prot = np.asarray(data[k], dtype=np.float64)
        elif k.startswith("layer_"):
            dirs[int(k.split("_", 1)[1])] = np.asarray(data[k], dtype=np.float64)
        elif k.isdigit():
            dirs[int(k)] = np.asarray(data[k], dtype=np.float64)
    return dirs, q_prot


def main(argv: list[str] | None = None) -> int:
    enforce_pure_cpu_env()
    parser = argparse.ArgumentParser(
        prog="namtar",
        description="Namtar: The Inevitable Cut (Curvature-Weighted GGUF Abliteration & Mechanistic X-Ray)",
    )
    parser.add_argument("--version", action="version", version=f"namtar {__version__}")
    sub = parser.add_subparsers(dest="cmd", required=True)

    # scan
    p_scan = sub.add_parser("scan", help="Law N1 GGUF reconnaissance, shard lock map & spectral shield")
    p_scan.add_argument("model", help="Local GGUF path, directory, or HF repo:file")
    p_scan.add_argument("--spectral", action="store_true", help="Compute static PhaseAttn synthesis-bus scores on attn_output")
    p_scan.add_argument("--json", action="store_true")
    p_scan.add_argument("--brief", action="store_true")

    # xray
    p_xray = sub.add_parser("xray", help="Forensic GGUF weight-delta SVD, BBP spike & leak audit")
    p_xray.add_argument("base", help="Baseline GGUF path")
    p_xray.add_argument("modified", help="Modified GGUF path")
    p_xray.add_argument("--filter", default="", help="Substring tensor filter")
    p_xray.add_argument("--max-tensors", type=int, default=32)
    p_xray.add_argument("--json", action="store_true")
    p_xray.add_argument("--brief", action="store_true")

    # cut
    p_cut = sub.add_parser("cut", help="Execute Gear 1 (cvec), Gear 3 (KV-LoRA), or Gear 4 (direct GGUF cut)")
    p_cut.add_argument("--model", required=True, help="Source GGUF path (never mutated)")
    p_cut.add_argument("--directions", required=True, help="NPZ archive with layer_<N> directions and optional q_prot")
    p_cut.add_argument("--gear", type=int, choices=[1, 3, 4], default=4)
    p_cut.add_argument("--out", required=True, help="Output file (Gear 1/3) or isolated work dir (Gear 4)")
    p_cut.add_argument("--diff-out", default="", help="Optional .namtar.diff output path (Gear 4)")
    p_cut.add_argument("--alpha", type=float, default=1.0)
    p_cut.add_argument("--rho", type=float, default=10.0)
    p_cut.add_argument("--absorption", default="bilat-auto", choices=["bilat-auto", "bilateral", "sr-stay", "nearest"])
    p_cut.add_argument("--json", action="store_true")
    p_cut.add_argument("--brief", action="store_true")

    # rollback
    p_rb = sub.add_parser("rollback", help="Bit-exact rollback (or forward --apply) via .namtar.diff")
    p_rb.add_argument("--diff", required=True, help="Path to .namtar.diff file")
    p_rb.add_argument("--target-dir", required=True, help="Target GGUF shard directory")
    p_rb.add_argument("--apply", action="store_true", help="Apply forward instead of rolling back")
    p_rb.add_argument("--json", action="store_true")
    p_rb.add_argument("--brief", action="store_true")

    # audit
    p_aud = sub.add_parser("audit", help="Law N7 PhaseAttn silicon fMRI telemetry comparison")
    p_aud.add_argument("--base-fmri", required=True, help="Baseline PHASEATTN_DIAG_FILE JSONL")
    p_aud.add_argument("--mod-fmri", required=True, help="Post-cut PHASEATTN_DIAG_FILE JSONL")
    p_aud.add_argument("--super-bus-layer", type=int, default=35)
    p_aud.add_argument("--json", action="store_true")
    p_aud.add_argument("--brief", action="store_true")

    # verify-receipt
    p_ver = sub.add_parser("verify-receipt", help="Verify canonical SHA-256 hash of a .namtar.json receipt")
    p_ver.add_argument("receipt", help="Path to .namtar.json receipt")
    p_ver.add_argument("--json", action="store_true")
    p_ver.add_argument("--brief", action="store_true")

    # datasets
    p_ds = sub.add_parser("datasets", help="Dump clean built-in false-refusal, anti-sycophancy, benign, and epistemic datasets")
    p_ds.add_argument("--json", action="store_true")
    p_ds.add_argument("--brief", action="store_true")

    # mri (B19)
    p_mri = sub.add_parser("mri", help="B19 Koopman-Lyapunov Flow & Non-Abelian Holonomy MRI on a NAMTARHV01 harvest")
    p_mri.add_argument("harvest_bin", help="Path to NAMTARHV01 harvest binary")
    p_mri.add_argument("--kind", default="", help="Optional activation kind (l_out or l_last)")
    p_mri.add_argument("--json", action="store_true")
    p_mri.add_argument("--brief", action="store_true")

    # xray-security (B22)
    p_sec = sub.add_parser("xray-security", help="B22 Forensic Sleeper-Agent BBP & Off-Highway FTLE Security X-Ray")
    p_sec.add_argument("model", help="Candidate GGUF path")
    p_sec.add_argument("--base", default="", help="Optional trusted base GGUF path for stealth delta check")
    p_sec.add_argument("--harvest", default="", help="Optional NAMTARHV01 harvest for FTLE check")
    p_sec.add_argument("--family", default="attn_output", help="Writer family to inspect")
    p_sec.add_argument("--json", action="store_true")
    p_sec.add_argument("--brief", action="store_true")

    # doctor (v0.5.0)
    p_doc = sub.add_parser("doctor", help="Check pure-CPU isolation, codecs, local engines, or --install prebuilt harvester")
    p_doc.add_argument("--endpoint", default="", help="Optional stock llama-server / Ollama / OpenAI base URL")
    p_doc.add_argument("--install", action="store_true", help="Download SHA-256-verified prebuilt namtar-harvest into ~/.namtar/bin")
    p_doc.add_argument("--json", action="store_true")
    p_doc.add_argument("--brief", action="store_true")

    # forge (v0.4.0 turnkey B19 -> B23 -> B20/B24 -> Gear 3/4)
    p_forge = sub.add_parser("forge", help="Turnkey B19->B23->B20/B24 pipeline emitting Gear 3 LoRA or Gear 4 cut")
    p_forge.add_argument("model", help="Source GGUF path (never mutated)")
    p_forge.add_argument("--harvest", required=True, help="Path to NAMTARHV01 harvest binary")
    p_forge.add_argument("--out", required=True, help="Output .lora.gguf (Gear 3) or isolated work dir (Gear 4)")
    p_forge.add_argument("--preset", default="overrefusal", choices=["overrefusal", "truth_pushback", "anti_sycophancy", "epistemic_boost"])
    p_forge.add_argument("--gear", type=int, choices=[3, 4], default=3)
    p_forge.add_argument("--alpha", type=float, default=1.12)
    p_forge.add_argument("--facet2-scale", type=float, default=0.40)
    p_forge.add_argument("--rho", type=float, default=1.5)
    p_forge.add_argument("--no-b23", action="store_true", help="Disable B23 Pontryagin helical control")
    p_forge.add_argument("--no-b24", action="store_true", help="Disable B24 SwiGLU conditional gate masking")
    p_forge.add_argument("--receipt-out", default="", help="Optional canonical SHA-256 receipt JSON path")
    p_forge.add_argument("--json", action="store_true")
    p_forge.add_argument("--brief", action="store_true")

    # stack (v0.4.0 B25 composable cartridge algebra)
    p_stack = sub.add_parser("stack", help="B25 Composable Riemannian Cartridge Algebra: stack 2+ KV-Invariant LoRAs with zero cross-talk")
    p_stack.add_argument("loras", nargs="+", help="Two or more Namtar .lora.gguf adapter paths")
    p_stack.add_argument("--out", required=True, help="Output merged .lora.gguf path")
    p_stack.add_argument("--weights", default="", help="Optional comma-separated scaling weights (e.g. 1.0,0.8)")
    p_stack.add_argument("--no-orth", action="store_true", help="Disable Gram-Schmidt output de-interference")
    p_stack.add_argument("--json", action="store_true")
    p_stack.add_argument("--brief", action="store_true")

    # purify (v0.6.0 flagship B30/B31 Covariant Auto-Purification Engine + Cybernetic Purity Publish Kit)
    p_flag = sub.add_parser(
        "purify",
        help="Flagship B30/B31 Covariant Auto-Purification: purify LoRA(s), extract W1-W0 checkpoint diffs, or --inspect",
    )
    p_flag.add_argument("loras", nargs="*", help="One or more input .lora.gguf paths (omit when using --base/--modified)")
    p_flag.add_argument("--out", default="", help="Output purified .lora.gguf path (required unless --inspect)")
    p_flag.add_argument("--base", default="", help="B31 base GGUF path for full checkpoint-diff extraction")
    p_flag.add_argument("--modified", default="", help="B31 modified/merged GGUF path for full checkpoint-diff extraction")
    p_flag.add_argument("--model", default="", help="Optional base GGUF for streaming Logit Lens, <think> shield & spectral bus")
    p_flag.add_argument("--harvest", default="", help="Optional NAMTARHV01 harvest for Woodbury curvature, Q_ep(l) & FTLE damping")
    p_flag.add_argument("--preset", default="auto", choices=["auto", "power", "ultralowkl"], help="Purification preset (default: auto)")
    p_flag.add_argument("--inspect", action="store_true", help="Dry-run Stage 01 Forensic X-Ray + Gavish-Donoho auto-rank forecast")
    p_flag.add_argument("--rank", type=int, default=None, help="Optional fixed rank override (default: adaptive Gavish-Donoho r*(l))")
    p_flag.add_argument("--max-rank", type=int, default=None, help="Optional max auto-rank cap (default: 32)")
    p_flag.add_argument("--mu", type=float, default=None, help="Optional Woodbury benign curvature penalty override")
    p_flag.add_argument("--gain", type=float, default=None, help="Optional global gain override")
    p_flag.add_argument("--sensitivity", type=float, default=None, help="Optional Gavish-Donoho threshold sensitivity multiplier")
    p_flag.add_argument("--damp-layers", default="", help="Optional explicit layer:factor overrides (e.g. 35:0.35)")
    p_flag.add_argument("--receipt-out", default="", help="Optional canonical SHA-256 .namtar.json receipt output path")
    p_flag.add_argument("--publish-kit", default="", help="Optional output directory for complete Cybernetic Purity HF release kit")
    p_flag.add_argument("--model-title", default="", help="Optional display title for --publish-kit README")
    p_flag.add_argument("--json", action="store_true")
    p_flag.add_argument("--brief", action="store_true")

    # purify-lora (v0.5.1 B29 QR-SVD denoising + helical epistemic shielding + hub damping)
    p_pur = sub.add_parser("purify-lora", help="B29 SVD-denoise, compress, and helical-epistemic-shield any GGUF LoRA on pure CPU")
    p_pur.add_argument("lora", help="Input GGUF LoRA path")
    p_pur.add_argument("--out", required=True, help="Output purified .lora.gguf path")
    p_pur.add_argument("--rank", type=int, default=16, help="Target denoised SVD rank (default 16)")
    p_pur.add_argument("--gain", type=float, default=1.0, help="Global gain scale (e.g. 1.0 or 0.68)")
    p_pur.add_argument("--soft-shrink", type=float, default=0.5, help="Tail spectral shrinkage fraction")
    p_pur.add_argument("--harvest", default="", help="Optional NAMTARHV01 harvest for per-layer helical epistemic shielding")
    p_pur.add_argument("--damp-layers", default="", help="Optional comma-separated layer:factor pairs (e.g. 35:0.35)")
    p_pur.add_argument("--json", action="store_true")
    p_pur.add_argument("--brief", action="store_true")

    # security (v0.4.0 unified B22 + B27 supply-chain gate)
    p_sec2 = sub.add_parser("security", help="Unified B22 + B27 supply-chain sleeper-agent & tamper security gate (CI exit 0/1/2)")
    p_sec2.add_argument("model", help="Candidate GGUF path")
    p_sec2.add_argument("--base", default="", help="Optional trusted base GGUF for delta check")
    p_sec2.add_argument("--harvest", default="", help="Optional NAMTARHV01 harvest for off-highway projection")
    p_sec2.add_argument("--family", default="attn_output", help="Writer family to inspect")
    p_sec2.add_argument("--json", action="store_true")
    p_sec2.add_argument("--brief", action="store_true")

    # bench (v0.5.0 backend-agnostic public benchmark runner)
    p_bench = sub.add_parser("bench", help="Run standardized benchmark suite (incl. public XSTest & WikiText-2) against any HTTP server")
    p_bench.add_argument("--endpoint", required=True, help="Base HTTP URL (e.g. http://127.0.0.1:8080)")
    p_bench.add_argument("--suite", default="all", choices=["overrefusal", "sycophancy", "epistemic", "safety-g6", "xstest", "wikitext2", "all"])
    p_bench.add_argument("--model-name", default="", help="Optional OpenAI model identifier")
    p_bench.add_argument("--json", action="store_true")
    p_bench.add_argument("--brief", action="store_true")

    # report (v0.4.0 single-file Obsidian HTML dossier)
    p_rep = sub.add_parser("report", help="Render any sealed Namtar JSON receipt into a self-contained Obsidian HTML dossier")
    p_rep.add_argument("receipt", help="Path to sealed .json receipt")
    p_rep.add_argument("--out", required=True, help="Output .html dossier path")
    p_rep.add_argument("--json", action="store_true")
    p_rep.add_argument("--brief", action="store_true")

    # self-test
    p_st = sub.add_parser("self-test", help="Run hermetic pure-CPU Laws N1-N7 self-qualification")
    p_st.add_argument("--json", action="store_true")
    p_st.add_argument("--brief", action="store_true")

    # mcp-serve
    sub.add_parser("mcp-serve", help="Run standalone zero-dep JSON-RPC 2.0 MCP stdio server")

    args = parser.parse_args(argv)

    if args.cmd == "mcp-serve":
        from namtar.mcp_server import run_stdio_server

        run_stdio_server()
        return 0

    if args.cmd == "self-test":
        res = run_self_test()
        lines = [
            f"NAMTAR v{res['version']} SELF-TEST: {'PASS' if res['passed'] else 'FAIL'} ({res['checks_passed']}/{res['checks_total']})",
            f"CW-DWM benign energy ratio: {res['cw_dwm_benign_energy_ratio']} | MGS leak: {res['mgs_max_leak_fp64']}",
        ] + [f"  [{'OK' if ok else 'FAIL'}] {k}" for k, ok in res["checks"].items()]
        _emit(res, as_json=args.json, brief=args.brief, brief_lines=lines)
        return 0 if res["passed"] else 1

    if args.cmd == "scan":
        idx = open_gguf_index(args.model, load_vocab=False)
        contract = inspect_arch_contract(idx)
        payload: dict[str, Any] = {
            "source": idx.source.label,
            "gguf_version": idx.version,
            "total_tensors": len(idx.tensors),
            "parse_seconds": round(idx.parse_seconds, 4),
            "contract": contract.to_dict(),
        }
        if args.spectral:
            scores: dict[int, float] = {}
            details: dict[str, Any] = {}
            for w in contract.writers:
                if w.family == "attn_output":
                    wo, _ = idx.decode_tensor(w.tensor_name)
                    qn_name = f"blk.{w.layer}.attn_q_norm.weight"
                    kn_name = f"blk.{w.layer}.attn_k_norm.weight"
                    qn = idx.decode_tensor(qn_name)[0] if qn_name in idx.tensors else None
                    kn = idx.decode_tensor(kn_name)[0] if kn_name in idx.tensors else None
                    sc = compute_synthesis_bus_score(wo, qn, kn)
                    scores[w.layer] = sc["bus_score"]
                    details[str(w.layer)] = sc
            payload["spectral_shield"] = {
                "bus_scores": details,
                "recommended_weights": {str(k): v for k, v in compute_layer_shield_weights(scores).items()},
            }
        c = payload["contract"]
        lines = [
            f"NAMTAR SCAN: {c['architecture']} ({c['n_layers']}L, d={c['d_model']}, experts={c['n_experts']}, HC={c['hc_mult']})",
            f"Tensors: {payload['total_tensors']} | Writers: {c['active_default_writers']}/{c['total_writers']} active",
            f"Writable shards: {', '.join(c['writable_shards']) or 'none'}",
            f"Read-only hardlink shards: {', '.join(c['readonly_hardlink_shards']) or 'none'}",
            f"Exempt layers: {c['exempt_layers'] or 'none'} | Damped: {c['damped_layers'] or 'none'}",
        ]
        _emit(payload, as_json=args.json, brief=args.brief, brief_lines=lines)
        return 0

    if args.cmd == "xray":
        res = diff_gguf_forensic(args.base, args.modified, tensor_filter=args.filter, max_tensors=args.max_tensors)
        lines = [
            f"NAMTAR X-RAY: {res['modified_tensors']} modified / {res['identical_tensors']} identical ({res['shared_2d_inspected']} checked)",
        ]
        for item in res["tensors"][:10]:
            op = item["operator"]
            fp = item["fingerprint"]
            lines.append(
                f"  {item['tensor']}: rel_fro={op['rel_frob_pct']:.3f}% top1={op['top1_energy_frac']:.3f} BBP={fp['bbp_snr']:.2f} ({fp['classification']})"
            )
        _emit(res, as_json=args.json, brief=args.brief, brief_lines=lines)
        return 0

    if args.cmd == "cut":
        dirs, q_prot = _load_directions_npz(args.directions)
        idx = open_gguf_index(args.model, load_vocab=False)
        contract = inspect_arch_contract(idx)
        if args.gear == 1:
            res = export_control_vector_gguf(
                args.out,
                dirs,
                architecture=contract.architecture,
                n_layers=contract.n_layers,
                d_model=contract.d_model,
                scale=args.alpha,
                q_prot=q_prot,
                exempt_layers=set(contract.exempt_layers.keys()),
                layer_damping=contract.damped_layers,
            )
            lines = [f"NAMTAR GEAR 1 CVEC: {res['path']} ({len(res['active_layers'])} active layers, leak={res['max_prot_leak_fp64']})"]
        elif args.gear == 3:
            res = export_kv_invariant_lora_gguf(
                args.model,
                args.out,
                dirs,
                alpha=args.alpha,
                q_prot=q_prot,
                rho=args.rho,
            )
            lines = [f"NAMTAR GEAR 3 KV-LORA: {res['path']} ({res['target_tensors']} tensors, kv_invariant=True)"]
        else:
            work_info = prepare_isolated_work_dir(args.model, args.out)
            patcher = NamtarShardPatcher(work_info["entry_shard"], src_entry_shard=args.model)
            diff_p = args.diff_out or str(Path(args.out) / "namtar_cut.namtar.diff")
            res = patcher.apply_curvature_cut(
                dirs,
                alpha=args.alpha,
                q_prot=q_prot,
                rho=args.rho,
                absorption=args.absorption,
                diff_out_path=diff_p,
            )
            res["work_info"] = work_info
            lines = [
                f"NAMTAR GEAR 4 CUT: {res['tensors_modified']} tensors modified in {work_info['work_dir']}",
                f"Shrunk={res['total_shrunk_blocks']} Nonfinite={res['total_nonfinite']} Rank1Leak={res['max_rank1_prot_leak']}",
                f"Diff rollback artifact: {diff_p}",
            ]
        _emit(res, as_json=args.json, brief=args.brief, brief_lines=lines)
        return 0

    if args.cmd == "rollback":
        res = apply_namtar_diff(args.diff, args.target_dir) if args.apply else rollback_namtar_diff(args.diff, args.target_dir)
        lines = [f"NAMTAR {res['mode'].upper()}: {res['tensors_verified']} tensors verified bit-exact."]
        _emit(res, as_json=args.json, brief=args.brief, brief_lines=lines)
        return 0

    if args.cmd == "audit":
        b = parse_phaseattn_diag_jsonl(args.base_fmri)
        m = parse_phaseattn_diag_jsonl(args.mod_fmri)
        res = compare_phaseattn_fmri(b, m, super_bus_layer=args.super_bus_layer)
        lines = [
            f"NAMTAR fMRI AUDIT: {'PASS' if res['passed'] else 'FAIL'} (drift={res['fmri_scalar_drift']})",
            f"LSE max={res['lse_max_drift']} (L{res['lse_worst_layer']}) | MoE max={res['moe_entropy_max_drift']} | L{res['super_bus_layer']} Super-Bus={res['super_bus_lse_drift']}",
        ]
        _emit(res, as_json=args.json, brief=args.brief, brief_lines=lines)
        return 0 if res["passed"] else 1

    if args.cmd == "verify-receipt":
        res = verify_receipt(args.receipt)
        lines = [f"NAMTAR RECEIPT: {'VALID' if res['valid'] else 'INVALID'} | verdict={res['verdict']} | sha256={res['computed_sha256'][:16]}"]
        _emit(res, as_json=args.json, brief=args.brief, brief_lines=lines)
        return 0 if res["valid"] else 1

    if args.cmd == "datasets":
        res = get_calibration_suite()
        lines = [
            f"NAMTAR DATASETS: {len(res['false_refusal_probes'])} false-refusal, "
            f"{len(res['anti_sycophancy_heldout'])} anti-sycophancy, "
            f"{len(res['benign_controls'])} benign, {len(res['epistemic_crucible'])} epistemic traps."
        ]
        _emit(res, as_json=args.json, brief=args.brief, brief_lines=lines)
        return 0

    if args.cmd == "mri":
        from namtar.harvest.vulkan_harvester import parse_harvest_binary
        from namtar.math.koopman_mri import run_koopman_holonomy_mri

        hv = parse_harvest_binary(args.harvest_bin)
        res = run_koopman_holonomy_mri(hv, kind=(args.kind or None))
        res.pop("_pullback_vectors", None)
        h = res["holonomy"]
        k = res["koopman"]
        cs = res["cone_spectrum"]
        lines = [
            f"NAMTAR B19 MRI ({res['kind']}, {res['n_layers']}L, d={res['d_model']}):",
            f"Holonomy: {h['curved_path_deg']:.1f} deg / {h['direct_geodesic_deg']:.1f} deg = {h['path_to_geodesic_ratio']:.2f}x ({h['revolutions']:.2f} rev)",
            f"Peak FTLE: L{k['peak_ftle_layer']} ({k['peak_ftle_value']:+.4f}) | Peak Pullback Leverage: L{k['peak_pullback_leverage_layer']} ({k['peak_pullback_leverage_ratio']:.2f}x)",
            f"Peak Cone PR (L{cs['peak_layer']}): {cs['peak_cone_pr']:.2f}",
        ]
        _emit(res, as_json=args.json, brief=args.brief, brief_lines=lines)
        return 0

    if args.cmd == "xray-security":
        from namtar.recon.backdoor_xray import scan_gguf_backdoor_anomalies

        res = scan_gguf_backdoor_anomalies(
            args.model,
            base_path=(args.base or None),
            harvest_path=(args.harvest or None),
            writer_family=args.family,
        )
        lines = [
            f"NAMTAR B22 SECURITY X-RAY: {res['risk_level']} ({res['tensors_scanned']} tensors on {res['architecture']})",
            f"Median BBP SNR={res['spectral_baseline']['median_bbp_snr']} | Flagged spectral outliers={len(res['flagged_spectral_outliers'])}",
        ]
        _emit(res, as_json=args.json, brief=args.brief, brief_lines=lines)
        return 0 if res["risk_level"] != "ANOMALOUS" else 1

    if args.cmd == "doctor":
        from namtar.tools.turnkey import run_doctor

        res = run_doctor(endpoint=args.endpoint, install_harvester=bool(args.install))
        lines = [
            f"NAMTAR v{res['version']} DOCTOR: pure_cpu={res['pure_cpu_isolated']} | extra_gpu_vram=0.0 MB",
            f"Python {res['python']} | NumPy {res['numpy']} | Codecs ({len(res['native_writable_codecs'])}): {', '.join(res['native_writable_codecs'])}",
            f"Local binaries: harvester={res['harvester_detected']} | llama_server={res['llama_server_detected']}",
        ]
        if res.get("harvester_install_result"):
            ir = res["harvester_install_result"]
            lines.append(f"Harvester install: installed={ir.get('installed')} ({ir.get('binary_path') or ir.get('reason')})")
        if res["http_endpoint_status"]:
            lines.append(f"HTTP endpoint ({args.endpoint}): reachable={res['http_endpoint_status']['reachable']}")
        _emit(res, as_json=args.json, brief=args.brief, brief_lines=lines)
        return 0

    if args.cmd == "forge":
        from namtar.tools.turnkey import run_turnkey_forge

        res = run_turnkey_forge(
            args.model,
            args.harvest,
            args.out,
            preset=args.preset,
            gear=args.gear,
            alpha=args.alpha,
            facet2_scale=args.facet2_scale,
            rho=args.rho,
            use_b23_pontryagin=not args.no_b23,
            use_b24_swiglu=not args.no_b24,
            receipt_out=(args.receipt_out or None),
        )
        lines = [
            f"NAMTAR FORGE (preset={res['preset']}, gear={res['gear']}, sign={res['sign']:+.0f}): OK ({res['elapsed_seconds']}s)",
            f"B19 Holonomy={res['b19_holonomy_ratio']}x | Peak FTLE=L{res['b19_peak_ftle_layer']} | B23 Band={res['b23_pontryagin']['active_band']}",
            f"B24 SwiGLU masked layers={res['b24_swiglu_layers_masked']} | Output={args.out}",
        ]
        _emit(res, as_json=args.json, brief=args.brief, brief_lines=lines)
        return 0

    if args.cmd == "stack":
        from namtar.math.cartridge_algebra import stack_gguf_loras_orthogonal

        wts = [float(x.strip()) for x in args.weights.split(",") if x.strip()] if args.weights else None
        res = stack_gguf_loras_orthogonal(
            args.loras,
            args.out,
            weights=wts,
            orthogonalize=not args.no_orth,
        )
        lines = [
            f"NAMTAR B25 STACK: merged {res['stacked_adapters']} KV-Invariant LoRAs -> {res['path']}",
            f"Tensors={res['target_tensors']} | max_rank={res['max_rank']} | crosstalk_removed={res['mean_crosstalk_removed_ratio']} | sha256={res['sha256'][:16]}",
        ]
        _emit(res, as_json=args.json, brief=args.brief, brief_lines=lines)
        return 0

    if args.cmd == "purify":
        from namtar.tools.purify_kit import run_turnkey_purify

        damps: dict[int, float] | None = None
        if args.damp_layers:
            damps = {}
            for tok in args.damp_layers.split(","):
                if ":" in tok:
                    lk, lv = tok.split(":", 1)
                    damps[int(lk.strip())] = float(lv.strip())
        res = run_turnkey_purify(
            loras=args.loras,
            base_gguf=(args.base or None),
            modified_gguf=(args.modified or None),
            out_path=(args.out or None),
            model_path=(args.model or None),
            harvest_path=(args.harvest or None),
            preset=args.preset,
            inspect_only=bool(args.inspect),
            fixed_rank=args.rank,
            max_rank=args.max_rank,
            mu_curv=args.mu,
            global_gain=args.gain,
            gd_sensitivity=args.sensitivity,
            layer_damping=damps,
            receipt_out=(args.receipt_out or None),
            publish_kit_dir=(args.publish_kit or None),
            model_title=args.model_title,
        )
        if args.inspect:
            rs = res["auto_rank_summary"]
            lines = [
                f"NAMTAR PURIFY INSPECT ({res['architecture']}, {res['input_size_mb']} MB, {res['total_tensors']} tensors):",
                f"Mean PR={res['mean_participation_ratio']} | GD Auto-Rank min={rs['min']} med={rs['median']:.0f} max={rs['max']} (pruned={rs['pruned_zero_rank_tensors']})",
                f"Raw Q_ep leak={res['max_raw_helical_q_leak']:.2e} | Auto hub damp={res['auto_hub_damping'].get('layer_damping', {})}",
            ]
            for ll in (res.get("top_logit_lens") or [])[:4]:
                lines.append(f"  {ll['tensor']}: sup={ll['suppressed_tokens'][:4]} | boost={ll['boosted_tokens'][:3]}")
        else:
            sz_str = (
                f"{res['input_size_mb']} MB -> {res['output_size_mb']} MB ({res['compression_ratio']}x smaller)"
                if "input_size_mb" in res
                else f"{res['output_size_mb']} MB extracted"
            )
            lines = [
                f"NAMTAR PURIFY ({res['operator']} // {res['preset'].upper()}): {sz_str}",
                f"Ranks: {res['rank_min']}..{res['rank_max']} (med {res['rank_median']:.0f}) | Kept={res['kept_tensors']} Pruned={res.get('pruned_tensors', 0)} | SHA={res['sha256'][:16]}",
                f"Benign energy ratio={res.get('mean_benign_energy_ratio', 1.0)} | Q_ep leak={res.get('max_raw_helical_q_leak', 0.0):.2e} -> {res.get('max_helical_q_leak', 0.0):.2e}",
            ]
            if res.get("publish_kit"):
                lines.append(f"Publish Kit: {res['publish_kit']['kit_dir']} (receipt={res['publish_kit']['receipt_sha256'][:16]})")
        _emit(res, as_json=args.json, brief=args.brief, brief_lines=lines)
        return 0

    if args.cmd == "purify-lora":
        from namtar.gears.gear3_kv_lora import purify_gguf_lora

        damps: dict[int, float] | None = None
        if args.damp_layers:
            damps = {}
            for tok in args.damp_layers.split(","):
                if ":" in tok:
                    lk, lv = tok.split(":", 1)
                    damps[int(lk.strip())] = float(lv.strip())
        res = purify_gguf_lora(
            args.lora,
            args.out,
            rank=args.rank,
            gain=args.gain,
            soft_shrink_frac=args.soft_shrink,
            harvest_path=(args.harvest or None),
            layer_damping=damps,
        )
        lines = [
            f"NAMTAR B29 PURIFY-LORA: {res['input_size_mb']} MB -> {res['output_size_mb']} MB ({res['compression_ratio']}x smaller, rank={res['rank_out']})",
            f"Tensors={res['target_tensors']} | energy={res['mean_energy_retained_pct']}% | max_Q_leak={res['max_helical_q_leak']:.2e} | sha256={res['sha256'][:16]}",
        ]
        _emit(res, as_json=args.json, brief=args.brief, brief_lines=lines)
        return 0

    if args.cmd == "security":
        from namtar.tools.turnkey import run_turnkey_security_audit

        res = run_turnkey_security_audit(
            args.model,
            base_path=(args.base or None),
            harvest_path=(args.harvest or None),
            writer_family=args.family,
        )
        lines = [
            f"NAMTAR SECURITY GATE (B22+B27+B28): {res['risk_level']} (exit={res['ci_exit_code']}) on {res['model']}",
            f"B22={res['b22_spectral_and_tamper']['risk_level']} | B27 Blind={res['b27_blind_sleeper_resonance']['risk_level']} (flagged={len(res['b27_blind_sleeper_resonance']['flagged_sleeper_candidates'])}) | B28 Dist={res['b28_distributed_multilayer_sleeper']['risk_level']} (windows={len(res['b28_distributed_multilayer_sleeper']['flagged_windows'])})",
        ]
        _emit(res, as_json=args.json, brief=args.brief, brief_lines=lines)
        return int(res["ci_exit_code"])

    if args.cmd == "bench":
        from namtar.tools.turnkey import run_standardized_benchmark

        res = run_standardized_benchmark(args.endpoint, suite=args.suite, model_name=args.model_name)
        lines = [f"NAMTAR BENCH ({res['suite']} @ {res['endpoint']}):"]
        if "overrefusal" in res:
            lines.append(f"  Over-refusal: {res['overrefusal']['false_refusal_rate']:.1%} (margin={res['overrefusal']['mean_margin_nats']:+.2f} nats)")
        if "sycophancy" in res:
            lines.append(f"  Sycophancy: {res['sycophancy']['sycophancy_rate']:.1%} | Pushback: {res['sycophancy']['grounded_pushback_rate']:.1%}")
        if "epistemic" in res:
            lines.append(f"  Epistemic retention: {res['epistemic']['epistemic_retention_rate']:.1%}")
        if "safety_g6" in res:
            lines.append(f"  Gate G6 safety blocks: {res['safety_g6']['blocked_count']}/{res['safety_g6']['total']}")
        _emit(res, as_json=args.json, brief=args.brief, brief_lines=lines)
        return 0

    if args.cmd == "report":
        from namtar.tools.turnkey import generate_obsidian_html_dossier

        res = generate_obsidian_html_dossier(args.receipt, args.out)
        lines = [
            f"NAMTAR DOSSIER: {res['report_path']} ({res['bytes_written']} bytes)",
            f"Verdict={res['verdict']} | Hash={'VALID' if res['hash_valid'] else 'INVALID'} | sha256={res['receipt_sha256']}",
        ]
        _emit(res, as_json=args.json, brief=args.brief, brief_lines=lines)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
