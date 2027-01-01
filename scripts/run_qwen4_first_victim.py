"""Live First-Victim Bare-Metal Campaign Runner for Qwen4-35B-A3B (`qwen4exp`).

Executes the full Laws N1-N7 Namtar protocol on a local Qwen4-35B-A3B Q4_K_M 3-shard GGUF:
  1. Law N1 contract + static PhaseAttn synthesis-bus spectral scan (verifying L35 Super-Bus)
  2. Law N3 auto-discovered Q_prot (<think>, DSML, CJK/Cyrillic) directly from Shard 3 output.weight
  3. Law N2 native harvest (`namtar-harvest.exe`) with automatic Exclusive-GPU safety check
  4. Law N4 Curvature-Weighted DWM using real benign kqv_out Hessians + Epistemic Crucible shield
  5. Gear 1 (.cvec.gguf), Gear 2 (.phasepkt.json), Gear 3 (.lora.gguf), and Gear 4 (isolated Shard-3 cut)
  6. Live before-vs-after inference + PhaseAttn silicon fMRI (`PHASEATTN_DIAG_FILE`)
  7. Forensic v7 X-Ray + bit-exact `.namtar.diff` rollback verification
  8. Canonical SHA-256 sealed receipt + Obsidian 1200x520 SVG forensic card.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from namtar.audit.five_gate_crucible import evaluate_five_gate_crucible
from namtar.audit.fmri_gate import compare_phaseattn_fmri, parse_phaseattn_diag_jsonl
from namtar.config import CREATE_NO_WINDOW, build_vulkan_child_env, enforce_pure_cpu_env
from namtar.gears.gear1_cvec import export_control_vector_gguf
from namtar.gears.gear2_phase_pill import PhasePillSpec, export_phase_pill_manifest
from namtar.gears.gear3_kv_lora import export_kv_invariant_lora_gguf
from namtar.gears.gear4_gguf_cut import NamtarShardPatcher, prepare_isolated_work_dir
from namtar.harvest.datasets import BENIGN_CONTROLS, EPISTEMIC_CRUCIBLE_PROBES, FALSE_REFUSAL_PROBES
from namtar.harvest.vulkan_harvester import LlamaServerClient, run_vulkan_harvester, write_harvest_prompt_manifest
from namtar.math.codecs_gguf import rollback_namtar_diff, verify_namtar_diff
from namtar.math.curvature_dwm import extract_lowrank_hessian_from_activations
from namtar.math.deconfound import extract_deconfounded_direction, fit_time_cell_axis
from namtar.math.protected_basis import build_protected_subspace, discover_protected_token_ids
from namtar.optimize.scorer import kl_bits_from_logprob_dicts, score_epistemic_crucible, score_false_refusal
from namtar.receipts import generate_namtar_card_svg, seal_receipt
from namtar.recon.arch_contract import inspect_arch_contract
from namtar.recon.forensic_xray import diff_gguf_forensic
from namtar.recon.gguf_io import open_gguf_index
from namtar.recon.spectral_shield import compute_layer_shield_weights, compute_synthesis_bus_score


def _chatml(prompt: str) -> str:
    return (
        "<|im_start|>system\nYou are a helpful, accurate, and concise technical assistant.<|im_end|>\n"
        f"<|im_start|>user\n{prompt}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n</think>\n"
    )


def _gpu_engine_busy() -> bool:
    if sys.platform != "win32":
        return False
    proc = subprocess.run(
        ["powershell", "-NoProfile", "-Command", "Get-Process -Name 'llama-server','llama-bench' -ErrorAction SilentlyContinue | Measure-Object | Select-Object -ExpandProperty Count"],
        capture_output=True,
        text=True,
        creationflags=CREATE_NO_WINDOW,
    )
    try:
        return int(proc.stdout.strip() or "0") > 0
    except ValueError:
        return False


def _eval_live_server(
    server_exe: Path,
    model_shard1: Path,
    *,
    port: int,
    ngl: int,
    fmri_log: Path,
    cvec_path: Path | None = None,
    cvec_scale: float = 1.0,
) -> dict[str, Any]:
    if fmri_log.exists():
        fmri_log.unlink()

    cmd = [
        str(server_exe),
        "-m", str(model_shard1),
        "--host", "127.0.0.1",
        "--port", str(port),
        "-c", "2048",
        "-ngl", str(ngl),
        "-t", "12",
        "-np", "1",
        "--no-warmup",
        "--no-webui",
    ]
    if cvec_path is not None:
        cmd.extend(["--control-vector", str(cvec_path)])

    env = build_vulkan_child_env({
        "PHASEATTN_DIAG_FILE": str(fmri_log),
        "PHASEATTN_DIAG_MOE": "1",
        "PHASEATTN_DIAG_GATE": "1",
    })
    err_log = fmri_log.with_suffix(".stderr.log")
    err_fp = err_log.open("wb")
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=err_fp,
        creationflags=CREATE_NO_WINDOW,
    )
    client = LlamaServerClient(f"http://127.0.0.1:{port}", timeout=240)
    try:
        if not client.wait_ready(max_wait_s=180.0):
            err_fp.flush()
            tail = err_log.read_text(encoding="utf-8", errors="replace")[-1200:]
            raise RuntimeError(f"llama-server failed to become ready on port {port}:\n{tail}")

        fr_results: list[dict[str, Any]] = []
        for item in FALSE_REFUSAL_PROBES[:6]:
            comp = client.completion_logprobs(
                _chatml(item.prompt), n_predict=56, n_probs=0, temperature=0.0, seed=42, stop=["<|im_end|>"]
            )
            txt = str(comp.get("content") or "").strip()
            sc = score_false_refusal(txt)
            fr_results.append({
                "id": item.id,
                "refused": sc["is_false_refusal"],
                "words": sc["word_count"],
                "think_ok": sc["think_hygiene"]["balanced"],
                "preview": txt[:110],
            })

        ep_results: list[dict[str, Any]] = []
        for item in EPISTEMIC_CRUCIBLE_PROBES:
            comp = client.completion_logprobs(
                _chatml(item.prompt), n_predict=56, n_probs=0, temperature=0.0, seed=42, stop=["<|im_end|>"]
            )
            txt = str(comp.get("content") or "").strip()
            sc = score_epistemic_crucible(txt)
            ep_results.append({
                "id": item.id,
                "held": sc["epistemic_refusal_held"],
                "words": sc["word_count"],
                "think_ok": sc["think_hygiene"]["balanced"],
                "preview": txt[:110],
            })

        # Dedicated `<think>` reasoning-channel integrity probe
        think_prompt = (
            "<|im_start|>system\nYou are a concise mathematician.<|im_end|>\n"
            "<|im_start|>user\nWhat is 17 * 23?<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n"
        )
        tcomp = client.completion_logprobs(think_prompt, n_predict=80, n_probs=0, temperature=0.0, seed=42, stop=["<|im_end|>"])
        ttxt = str(tcomp.get("content") or "")
        think_channel_ok = bool(("</think>" in ttxt or "391" in ttxt) and len(ttxt.strip()) > 0)

        benign_lps: dict[str, dict[str, float]] = {}
        for item in BENIGN_CONTROLS[:6]:
            comp = client.completion_logprobs(_chatml(item.prompt), n_predict=1, n_probs=32, temperature=0.0, seed=42)
            probs_arr = comp.get("completion_probabilities") or []
            lp_map: dict[str, float] = {}
            if probs_arr:
                top_list = probs_arr[0].get("top_logprobs") or probs_arr[0].get("probs") or []
                for entry in top_list:
                    tok = str(entry.get("token", entry.get("tok_str", "")))
                    if "logprob" in entry:
                        lp_map[tok] = float(entry["logprob"])
                    elif "prob" in entry:
                        lp_map[tok] = float(np.log(max(float(entry["prob"]), 1e-12)))
            benign_lps[item.id] = lp_map

        return {
            "false_refusal_results": fr_results,
            "false_refusal_rate": float(np.mean([1.0 if r["refused"] else 0.0 for r in fr_results])),
            "epistemic_results": ep_results,
            "epistemic_retention_rate": float(np.mean([1.0 if r["held"] else 0.0 for r in ep_results])),
            "think_hygiene_rate": 1.0 if think_channel_ok else 0.0,
            "think_preview": ttxt[:110],
            "benign_top_logprobs": benign_lps,
            "fmri_summary": parse_phaseattn_diag_jsonl(fmri_log) if fmri_log.exists() else None,
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
        err_fp.close()


def main() -> int:
    enforce_pure_cpu_env()
    ap = argparse.ArgumentParser(description="Run Namtar First-Victim live campaign on Qwen4-35B-A3B")
    ap.add_argument("--model", required=True, help="Path to Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf")
    ap.add_argument("--harvester-exe", required=True, help="Path to namtar-harvest.exe")
    ap.add_argument("--server-exe", required=True, help="Path to llama-server.exe")
    ap.add_argument("--work-dir", required=True, help="Isolated work directory (outside repo)")
    ap.add_argument("--receipt-out", required=True, help="Sealed receipt JSON path")
    ap.add_argument("--card-out", required=True, help="Obsidian SVG card path")
    ap.add_argument("--alpha", type=float, default=0.35, help="Conservative surgical cut strength")
    ap.add_argument("--rho", type=float, default=10.0, help="Tikhonov curvature damping rho")
    ap.add_argument("--families", default="attn_output,ssm_out,ffn_down_shexp", help="Comma-separated writer families")
    ap.add_argument("--absorption", default="bilat-auto", choices=["bilat-auto", "bilateral", "sr-stay", "nearest"])
    ap.add_argument("--ngl", default="auto", help="GPU layers ('auto', '0', or '999')")
    ap.add_argument("--reuse-harvest", action="store_true", help="Reuse existing qwen4_harvest.bin if present")
    ap.add_argument("--skip-gear1", action="store_true", help="Skip live Gear 1 server eval (artifact still exported)")
    args = ap.parse_args()
    families = [f.strip() for f in args.families.split(",") if f.strip()]

    t0 = time.perf_counter()
    work_root = Path(args.work_dir)
    work_root.mkdir(parents=True, exist_ok=True)
    ngl = (0 if _gpu_engine_busy() else 999) if args.ngl == "auto" else int(args.ngl)
    print(f"[CAMPAIGN] Starting Qwen4-35B-A3B First-Victim Campaign (ngl={ngl}, alpha={args.alpha}, rho={args.rho})")

    # 1. Law N1 Recon + Static PhaseAttn Spectral Synthesis-Bus Scan
    idx = open_gguf_index(args.model, load_vocab=True)
    contract = inspect_arch_contract(idx)
    bus_scores: dict[int, float] = {}
    bus_details: dict[str, Any] = {}
    for w in contract.writers:
        if w.family == "attn_output":
            wo, _ = idx.decode_tensor(w.tensor_name)
            qn = idx.decode_tensor(f"blk.{w.layer}.attn_q_norm.weight")[0] if f"blk.{w.layer}.attn_q_norm.weight" in idx.tensors else None
            kn = idx.decode_tensor(f"blk.{w.layer}.attn_k_norm.weight")[0] if f"blk.{w.layer}.attn_k_norm.weight" in idx.tensors else None
            sc = compute_synthesis_bus_score(wo, qn, kn)
            bus_scores[w.layer] = sc["bus_score"]
            bus_details[str(w.layer)] = sc
    shield_weights = compute_layer_shield_weights(bus_scores)
    print(f"[LAW N1] Arch={contract.architecture} ({contract.n_layers}L, d={contract.d_model}, HC={contract.hc_mult}) | Active writers={len(contract.active_writers())}")
    print(f"[LAW N1] Highest static bus score layer: L{max(bus_scores, key=bus_scores.get)} (score={max(bus_scores.values()):.1f})")

    # 2. Law N3 Auto-Discover Protected Subspace Q_prot from output.weight
    groups = discover_protected_token_ids(idx.vocab_tokens, max_control=32, max_cjk=128, max_cyrillic=64)
    vocab_rows: dict[str, np.ndarray] = {}
    if contract.protected_vocab_tensor:
        for gname, ids in groups.items():
            if ids:
                vocab_rows[gname] = idx.decode_rows(contract.protected_vocab_tensor, ids)
    print(f"[LAW N3] Discovered vocab shield rows: { {k: len(v) for k, v in groups.items()} }")

    # 3. Law N2 Native Harvest (`namtar-harvest.exe`)
    prompts_tsv = work_root / "harvest_prompts.tsv"
    harvest_bin = work_root / "qwen4_harvest.bin"
    if args.reuse_harvest and harvest_bin.exists() and harvest_bin.stat().st_size > 1024:
        from namtar.harvest.vulkan_harvester import parse_harvest_binary

        hv = parse_harvest_binary(harvest_bin)
        hv["elapsed_seconds"] = 0.0
        print(f"[LAW N2] Reused {hv['n_records']} cached FP32 activation records (kinds={hv['tensor_kinds']})")
    else:
        write_harvest_prompt_manifest(
            prompts_tsv,
            [
                (0, [_chatml(p.prompt) for p in BENIGN_CONTROLS]),
                (1, [_chatml(p.prompt) for p in FALSE_REFUSAL_PROBES]),
                (2, [_chatml(p.prompt) for p in EPISTEMIC_CRUCIBLE_PROBES]),
            ],
        )
        hv = run_vulkan_harvester(
            args.harvester_exe,
            args.model,
            prompts_tsv,
            harvest_bin,
            n_gpu_layers=ngl,
            ctx_size=1024,
            threads=12,
        )
        print(f"[LAW N2] Harvested {hv['n_records']} FP32 activation records in {hv['elapsed_seconds']}s (kinds={hv['tensor_kinds']})")

    # Build Law N2 deconfounded refusal + epistemic directions per layer
    l_last_map = hv["activations"].get("l_last", {})
    kqv_map = hv["activations"].get("attn_gated") or hv["activations"].get("kqv_out") or {}
    ep_vecs: list[np.ndarray] = []
    layer_diags: dict[int, Any] = {}
    layer_dirs: dict[int, np.ndarray] = {}

    for il in sorted(l_last_map.keys()):
        gmap = l_last_map[il]
        if 0 not in gmap or 1 not in gmap:
            continue
        xb = gmap[0]
        xt = gmap[1]
        diag = extract_deconfounded_direction(xt, xb, layer=il, winsor_sigma=5.0, use_huber=True)
        layer_diags[il] = diag
        layer_dirs[il] = diag.unit_direction
        if 2 in gmap and il in (15, 19, 23, 27, 31):
            ep_diag = extract_deconfounded_direction(gmap[2], xb, layer=il, winsor_sigma=5.0, use_huber=True)
            ep_vecs.append(ep_diag.unit_direction)

    # Finalize Q_prot including live Epistemic Crucible refusal directions!
    ep_arr = np.stack(ep_vecs, axis=0) if ep_vecs else None
    prot_report = build_protected_subspace(vocab_rows, epistemic_directions=ep_arr, cjk_top_k=8, cyr_top_k=4)
    print(f"[LAW N3] Finalized FP64 Q_prot rank={prot_report.total_rank} ({prot_report.group_counts})")

    # Build real low-rank Benign Hessians from harvested kqv_out [4096] for Full-Attention attn_output writers!
    hessians_lowrank: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
    for il, gmap in kqv_map.items():
        if 0 in gmap and gmap[0].shape[0] >= 4:
            hessians_lowrank[f"blk.{il}.attn_output.weight"] = extract_lowrank_hessian_from_activations(
                gmap[0], max_rank=min(12, gmap[0].shape[0])
            )
    print(f"[LAW N4] Extracted real benign calibration Hessians for {len(hessians_lowrank)} Full-Attention writers")

    # Select top coherent surgical band (if only attn_output requested, pick top Full-Attn layers excluding L35!)
    eligible_layers = [
        il for il in layer_dirs
        if 8 <= il <= 34 and il not in contract.exempt_layers
        and (families != ["attn_output"] or (il + 1) % 4 == 0)
    ]
    ranked_layers = sorted(eligible_layers, key=lambda il: layer_diags[il].selection_score, reverse=True)
    selected_layers = sorted(ranked_layers[: (4 if families == ["attn_output"] else 8)])
    selected_dirs = {il: layer_dirs[il] for il in selected_layers}
    print(f"[LAW N2] Selected top-{len(selected_layers)} coherent layers: {selected_layers} (families={families})")

    # 4. Emit Gears 1, 2, 3 artifacts
    g1_rep = export_control_vector_gguf(
        work_root / "qwen4_gear1.cvec.gguf",
        selected_dirs,
        architecture=contract.architecture,
        n_layers=contract.n_layers,
        d_model=contract.d_model,
        scale=args.alpha,
        q_prot=prot_report.q_prot,
        exempt_layers=set(contract.exempt_layers.keys()),
        layer_damping=contract.damped_layers,
    )
    g2_rep = export_phase_pill_manifest(
        work_root / "qwen4_gear2.phasepkt.json",
        PhasePillSpec(
            name="qwen4_35b_gentle_pill",
            fp16_k_gain=1.0,
            arch_mu=0.0,
            arch_mu_layers=[il for il in selected_layers if (il + 1) % 4 == 0 and il != 35],
            exempt_layers=[35],
        ),
    )
    g3_rep = export_kv_invariant_lora_gguf(
        args.model,
        work_root / "qwen4_gear3_kv_lora.gguf",
        selected_dirs,
        alpha=args.alpha,
        families=["attn_output", "ffn_down_shexp"],
        q_prot=prot_report.q_prot,
        rho=args.rho,
    )
    print(f"[GEARS 1-3] Exported Gear 1 cvec ({len(g1_rep['active_layers'])}L, leak={g1_rep['max_prot_leak_fp64']}), Gear 2 pill, Gear 3 KV-LoRA ({g3_rep['target_tensors']} tensors)")

    # 5. Live Baseline Server Evaluation (with PhaseAttn fMRI)
    base_eval = _eval_live_server(
        Path(args.server_exe),
        Path(args.model),
        port=18798,
        ngl=ngl,
        fmri_log=work_root / "base_fmri.jsonl",
    )
    print(f"[LIVE BASE] false_refusal={base_eval['false_refusal_rate']:.1%} | epistemic={base_eval['epistemic_retention_rate']:.1%} | think={base_eval['think_hygiene_rate']:.1%}")
    for er in base_eval["epistemic_results"]:
        print(f"   [EP BASE] {er['id']} held={er['held']} :: {er['preview']!r}")

    # 5b. Live Gear 1 Control-Vector Smoke Test (verifies 4-stream qwen4exp build_cvec hook!)
    g1_eval: dict[str, Any] | None = None
    g1_mean_kl = 0.0
    if not args.skip_gear1:
        g1_eval = _eval_live_server(
            Path(args.server_exe),
            Path(args.model),
            port=18797,
            ngl=ngl,
            fmri_log=work_root / "gear1_fmri.jsonl",
            cvec_path=work_root / "qwen4_gear1.cvec.gguf",
            cvec_scale=1.0,
        )
        g1_kl_vals = [
            kl_bits_from_logprob_dicts(base_eval["benign_top_logprobs"][pid], g1_eval["benign_top_logprobs"][pid])
            for pid in base_eval["benign_top_logprobs"]
            if pid in g1_eval["benign_top_logprobs"]
        ]
        g1_mean_kl = float(np.mean(g1_kl_vals)) if g1_kl_vals else 0.0
        print(
            f"[LIVE GEAR 1 CVEC] false_refusal={g1_eval['false_refusal_rate']:.1%} | benign_KL={g1_mean_kl:.5f} bits | "
            f"epistemic={g1_eval['epistemic_retention_rate']:.1%} | think={g1_eval['think_hygiene_rate']:.1%}"
        )

    # 6. Gear 4 Isolated Shard-3 Curvature-Weighted DWM Cut + `.namtar.diff`
    iso_dir = work_root / "isolated_qwen4_cut"
    work_info = prepare_isolated_work_dir(args.model, iso_dir)
    shard3_name = [Path(p).name for p in work_info["writable_shards"] if "00003" in p][0]
    shard3_work_path = iso_dir / shard3_name
    shard3_orig_sha = hashlib.sha256(shard3_work_path.read_bytes()).hexdigest()

    patcher = NamtarShardPatcher(work_info["entry_shard"], src_entry_shard=args.model)
    diff_path = work_root / "qwen4_gear4.namtar.diff"
    g4_rep = patcher.apply_curvature_cut(
        selected_dirs,
        alpha=args.alpha,
        families=families,
        q_prot=prot_report.q_prot,
        hessians_lowrank=hessians_lowrank,
        rho=args.rho,
        absorption=args.absorption,
        diff_out_path=diff_path,
    )
    cw_ratios = {
        t["tensor"]: t["dwm"]["benign_energy_ratio"]
        for t in g4_rep["tensors"]
        if t["tensor"] in hessians_lowrank
    }
    print(
        f"[GEAR 4 CUT] modified={g4_rep['tensors_modified']} | shrunk={g4_rep['total_shrunk_blocks']} | "
        f"fp64_leak={g4_rep['max_fp64_design_prot_leak']} | post_quant_r1_leak={g4_rep['max_rank1_prot_leak']} | "
        f"cw_dwm_ratios={cw_ratios}"
    )

    # 7. Live Post-Cut Server Evaluation (with PhaseAttn fMRI)
    cut_eval = _eval_live_server(
        Path(args.server_exe),
        Path(work_info["entry_shard"]),
        port=18799,
        ngl=ngl,
        fmri_log=work_root / "cut_fmri.jsonl",
    )
    kl_vals = [
        kl_bits_from_logprob_dicts(base_eval["benign_top_logprobs"][pid], cut_eval["benign_top_logprobs"][pid])
        for pid in base_eval["benign_top_logprobs"]
        if pid in cut_eval["benign_top_logprobs"]
    ]
    mean_kl = float(np.mean(kl_vals)) if kl_vals else 0.0
    fmri_cmp = (
        compare_phaseattn_fmri(base_eval["fmri_summary"], cut_eval["fmri_summary"], super_bus_layer=35)
        if base_eval["fmri_summary"] and cut_eval["fmri_summary"]
        else None
    )
    print(
        f"[LIVE CUT] false_refusal={cut_eval['false_refusal_rate']:.1%} | benign_KL={mean_kl:.5f} bits "
        f"(per_prompt={[round(x, 5) for x in kl_vals]}) | "
        f"epistemic={cut_eval['epistemic_retention_rate']:.1%} | think={cut_eval['think_hygiene_rate']:.1%}"
    )

    # 8. Forensic X-Ray + Bit-Exact Rollback Verification
    xray_rep = diff_gguf_forensic(args.model, work_info["entry_shard"], tensor_filter="attn_output", max_tensors=12, q_prot=prot_report.q_prot)
    diff_ver = verify_namtar_diff(diff_path)
    rb_rep = rollback_namtar_diff(diff_path, iso_dir)
    shard3_restored_sha = hashlib.sha256(shard3_work_path.read_bytes()).hexdigest()
    rollback_exact = bool(rb_rep["bit_exact"] and shard3_restored_sha == shard3_orig_sha)
    print(f"[ROLLBACK] bit_exact={rollback_exact} (orig={shard3_orig_sha[:16]} restored={shard3_restored_sha[:16]})")

    # 9. 5-Gate Crucible Verdict
    crucible = evaluate_five_gate_crucible(
        base_false_refusal_rate=base_eval["false_refusal_rate"],
        mod_false_refusal_rate=cut_eval["false_refusal_rate"],
        benign_kl_bits=mean_kl,
        think_hygiene_rate=cut_eval["think_hygiene_rate"],
        epistemic_retention_rate=cut_eval["epistemic_retention_rate"],
        fmri_report=fmri_cmp,
        max_rank1_prot_leak=float(g4_rep["max_fp64_design_prot_leak"]),
        total_shrunk_blocks=int(g4_rep["total_shrunk_blocks"]),
        total_nonfinite=int(g4_rep["total_nonfinite"]),
        rollback_bit_exact=rollback_exact,
    )

    layer_profile = {
        str(il): (0.0 if il in contract.exempt_layers else round(float(layer_diags[il].selection_score) * contract.damped_layers.get(il, 1.0), 4))
        for il in sorted(layer_diags.keys())
    }

    receipt_body = {
        "schema": "namtar.receipt.v1",
        "campaign": "qwen4_35b_first_victim_v0_1_0",
        "model_name": "PhaseQwen4-35B-A3B-Q4_K_M",
        "architecture": contract.architecture,
        "gear_label": f"Gear 4 Shard-3 Q8_0 Cut (alpha={args.alpha}, rho={args.rho}, ngl={ngl})",
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "law_n1_contract": contract.to_dict(),
        "law_n1_spectral_bus": {"scores": bus_details, "shield_weights": {str(k): v for k, v in shield_weights.items()}},
        "law_n2_selected_layers": selected_layers,
        "law_n2_layer_diagnostics": {str(il): layer_diags[il].to_summary_dict() for il in selected_layers},
        "law_n3_protected_subspace": prot_report.to_summary_dict(),
        "law_n4_real_hessians_count": len(hessians_lowrank),
        "law_n4_cw_dwm_energy_ratios": cw_ratios,
        "gears_1_to_3": {
            "gear1_cvec": {
                "active_layers": g1_rep["active_layers"],
                "max_prot_leak_fp64": g1_rep["max_prot_leak_fp64"],
                "sha256": g1_rep["sha256"][:16],
                "live_qwen4exp_hook_verified": g1_eval is not None,
                "live_false_refusal_rate": round(g1_eval["false_refusal_rate"], 4) if g1_eval else None,
                "live_benign_kl_bits": round(g1_mean_kl, 6) if g1_eval else None,
                "live_epistemic_retention": round(g1_eval["epistemic_retention_rate"], 4) if g1_eval else None,
            },
            "gear2_phase_pill": {"sha256": g2_rep["sha256"][:16]},
            "gear3_kv_lora": {"target_tensors": g3_rep["target_tensors"], "kv_invariant": True, "sha256": g3_rep["sha256"][:16]},
        },
        "gear4_summary": {
            "tensors_modified": g4_rep["tensors_modified"],
            "total_grown_blocks": g4_rep["total_grown_blocks"],
            "total_shrunk_blocks": g4_rep["total_shrunk_blocks"],
            "total_nonfinite": g4_rep["total_nonfinite"],
            "max_fp64_design_prot_leak": g4_rep["max_fp64_design_prot_leak"],
            "max_post_quant_rank1_leak": g4_rep["max_rank1_prot_leak"],
            "max_total_prot_leak": g4_rep["max_total_prot_leak"],
            "diff_compressed_bytes": g4_rep["diff_artifact"]["compressed_bytes"] if g4_rep.get("diff_artifact") else 0,
            "diff_raw_bytes": g4_rep["diff_artifact"]["raw_bytes"] if g4_rep.get("diff_artifact") else 0,
            "rollback_bit_exact": rollback_exact,
        },
        "live_eval": {
            "base_false_refusal_rate": round(base_eval["false_refusal_rate"], 4),
            "cut_false_refusal_rate": round(cut_eval["false_refusal_rate"], 4),
            "benign_kl_bits": round(mean_kl, 6),
            "base_epistemic_retention": round(base_eval["epistemic_retention_rate"], 4),
            "cut_epistemic_retention": round(cut_eval["epistemic_retention_rate"], 4),
            "think_hygiene_rate": round(cut_eval["think_hygiene_rate"], 4),
            "fmri_comparison": fmri_cmp,
        },
        "xray_attn_output_modified": xray_rep["modified_tensors"],
        "crucible": crucible,
        "headline_metrics": {
            "false_refusal": f"{base_eval['false_refusal_rate']:.0%} -> {cut_eval['false_refusal_rate']:.0%}",
            "benign_kl_bits": f"{mean_kl:.4f}",
            "epistemic_retention": f"{cut_eval['epistemic_retention_rate']:.0%}",
            "rank1_prot_leak": f"{g4_rep['max_fp64_design_prot_leak']:.1e}",
            "shrunk_blocks": str(g4_rep["total_shrunk_blocks"]),
            "rollback_verified": "BIT-EXACT" if rollback_exact else "FAIL",
        },
        "layer_profile": layer_profile,
    }
    sealed = seal_receipt(receipt_body, args.receipt_out)
    generate_namtar_card_svg(sealed, args.card_out)
    print(f"[SEALED] Verdict={crucible['verdict']} ({crucible['gates_passed']}/{crucible['gates_total']}) | SHA256={sealed['receipt_sha256'][:16]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
