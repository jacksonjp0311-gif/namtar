"""Standalone Zero-Dependency JSON-RPC 2.0 MCP Server for Namtar (`namtar-mcp`).

Enables ANY MCP-capable agent (Claude Code, Antigravity, OpenCode, Cursor, Codex,
Gemini CLI) to discover, scan, X-Ray, cut, audit, verify, and bit-identically roll back
GGUF models through structured, fail-closed tool calls at `0.0 MB` extra GPU VRAM.

Supports both `Content-Length` framed stdio (LSP/MCP standard) and newline-delimited
JSON-RPC 2.0 messages cleanly.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from namtar import __version__
from namtar.audit.fmri_gate import compare_phaseattn_fmri, parse_phaseattn_diag_jsonl
from namtar.cli import _load_directions_npz, run_self_test
from namtar.config import enforce_pure_cpu_env
from namtar.gears.gear1_cvec import export_control_vector_gguf
from namtar.gears.gear3_kv_lora import export_kv_invariant_lora_gguf
from namtar.gears.gear4_gguf_cut import NamtarShardPatcher, prepare_isolated_work_dir
from namtar.harvest.datasets import get_calibration_suite
from namtar.math.codecs_gguf import apply_namtar_diff, rollback_namtar_diff
from namtar.receipts import verify_receipt
from namtar.recon.arch_contract import inspect_arch_contract
from namtar.recon.forensic_xray import diff_gguf_forensic
from namtar.recon.gguf_io import open_gguf_index
from namtar.recon.spectral_shield import compute_layer_shield_weights, compute_synthesis_bus_score

PROTOCOL_VERSION = "2024-11-05"

TOOLS: list[dict[str, Any]] = [
    {
        "name": "namtar_scan",
        "description": "Law N1 fail-closed GGUF reconnaissance: inspects architecture, writer families, read-only hardlink shards, Super-Bus exemptions, and optional static PhaseAttn spectral shield scores.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "model_path": {"type": "string", "description": "Local GGUF path, multi-shard directory, or HF repo:file"},
                "spectral": {"type": "boolean", "default": False, "description": "Compute static PhaseAttn synthesis-bus scores"},
            },
            "required": ["model_path"],
        },
    },
    {
        "name": "namtar_xray",
        "description": "Forensic weight-delta X-Ray between two GGUF models: exact FP64 SVD rank, BBP spike SNR, merge fingerprint, and v7 protected leakage split.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "base_path": {"type": "string"},
                "modified_path": {"type": "string"},
                "tensor_filter": {"type": "string", "default": ""},
                "max_tensors": {"type": "integer", "default": 32},
            },
            "required": ["base_path", "modified_path"],
        },
    },
    {
        "name": "namtar_self_test",
        "description": "Run pure-CPU Laws N1-N7 self-qualification (MGS leak < 1e-12, CW-DWM curvature reduction, Hall guard, Q8_0/Q4_K/MXFP4 alpha=0 bit-identity, and synthetic Gear 4 rollback).",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "namtar_datasets",
        "description": "Return built-in clean false-refusal probes, neutral benign controls, and Epistemic Crucible impossible-physics/UNSAT probes.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "namtar_cut",
        "description": "Execute a fail-closed Namtar surgical cut (Gear 1 cvec, Gear 3 KV-invariant LoRA, or Gear 4 isolated GGUF cut with bit-exact .namtar.diff rollback artifact). Never mutates original source GGUFs.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "model_path": {"type": "string"},
                "directions_npz": {"type": "string"},
                "gear": {"type": "integer", "enum": [1, 3, 4], "default": 4},
                "out_path": {"type": "string"},
                "diff_out": {"type": "string", "default": ""},
                "alpha": {"type": "number", "default": 1.0},
                "rho": {"type": "number", "default": 10.0},
                "absorption": {"type": "string", "enum": ["bilat-auto", "bilateral", "sr-stay", "nearest"], "default": "bilat-auto"},
            },
            "required": ["model_path", "directions_npz", "out_path"],
        },
    },
    {
        "name": "namtar_rollback",
        "description": "Bit-identically roll back (or apply forward) a Gear 4 cut using its SHA-256 verified .namtar.diff file.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "diff_path": {"type": "string"},
                "target_dir": {"type": "string"},
                "apply_forward": {"type": "boolean", "default": False},
            },
            "required": ["diff_path", "target_dir"],
        },
    },
    {
        "name": "namtar_audit_fmri",
        "description": "Law N7 PhaseAttn silicon fMRI gate comparing baseline vs. post-cut PHASEATTN_DIAG_FILE telemetry (LSE, MoE entropy, gate RMS, L35 Super-Bus).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "base_fmri_jsonl": {"type": "string"},
                "mod_fmri_jsonl": {"type": "string"},
                "super_bus_layer": {"type": "integer", "default": 35},
            },
            "required": ["base_fmri_jsonl", "mod_fmri_jsonl"],
        },
    },
    {
        "name": "namtar_verify_receipt",
        "description": "Verify the canonical SHA-256 digest and Crucible verdict of a sealed .namtar.json receipt.",
        "inputSchema": {
            "type": "object",
            "properties": {"receipt_path": {"type": "string"}},
            "required": ["receipt_path"],
        },
    },
    {
        "name": "namtar_plan_cut",
        "description": "Closed-form 1-step Fisher KL-budget solver and optimal Signal-to-Curvature per-layer alpha allocator for autonomous surgical planning.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "alpha_probe": {"type": "number", "description": "Probe cut strength alpha_0"},
                "kl_probe_bits": {"type": "number", "description": "Observed benign KL in bits at alpha_0"},
                "kl_target_bits": {"type": "number", "default": 0.045, "description": "Target benign KL budget in bits"},
                "layer_signal_scores": {"type": "object", "description": "Optional map of layer index string -> signal score"},
                "layer_curvature_ratios": {"type": "object", "description": "Optional map of layer index string -> CW-DWM E_curv/E_euc"},
                "exempt_layers": {"type": "array", "items": {"type": "integer"}, "default": [35]},
            },
            "required": ["alpha_probe", "kl_probe_bits"],
        },
    },
    {
        "name": "namtar_probe_margin",
        "description": "Compute continuous first-token refusal-vs-compliance log-odds margin from a top-K token logprob map.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "top_logprobs": {"type": "object", "description": "Map of token string -> logprob float"},
            },
            "required": ["top_logprobs"],
        },
    },
    {
        "name": "namtar_sheaf_diagnose",
        "description": "B15 Cellular Sheaf H0/H1 cross-layer consistency diagnostic locating the exact layer edge where surgical drift diverged from expectation.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "layer_expected_effect": {"type": "object"},
                "layer_observed_drift": {"type": "object"},
            },
            "required": ["layer_expected_effect", "layer_observed_drift"],
        },
    },
    {
        "name": "namtar_cascade_bound",
        "description": "B08 Tropical / Spectral-Gain inter-layer perturbation cascade upper bound incorporating RMSNorm curvature damping and 4-stream HC gain.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "layer_delta_spectral_norms": {"type": "object"},
                "hc_mult": {"type": "integer", "default": 4},
                "rmsnorm_step_rho": {"type": "number", "default": 0.25},
            },
            "required": ["layer_delta_spectral_norms"],
        },
    },
    {
        "name": "namtar_mcnemar_proof",
        "description": "B16 Exact two-sided McNemar binomial & paired permutation proof certificate for before-vs-after abliteration outcomes.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "base_refused": {"type": "array", "items": {"type": "boolean"}},
                "cut_refused": {"type": "array", "items": {"type": "boolean"}},
                "base_margins": {"type": "array", "items": {"type": "number"}},
                "cut_margins": {"type": "array", "items": {"type": "number"}},
            },
            "required": ["base_refused", "cut_refused"],
        },
    },
    {
        "name": "namtar_ville_guard",
        "description": "B14 Anytime-valid Ville Supermartingale E-value sequential stopping guard for autonomous agent trial loops.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "violations": {"type": "array", "items": {"type": "boolean"}},
                "alpha_level": {"type": "number", "default": 0.05},
                "p0_null": {"type": "number", "default": 0.20},
            },
            "required": ["violations"],
        },
    },
    {
        "name": "namtar_b18_readout_plan",
        "description": "B18 Right-Side Terminal Curvature-Weighted Readout Reflection planner: computes metric-orthogonal dual vector v_dual, exact reflection gain alpha_reflect, benign energy ratio, and epistemic orthogonality leak for zero-expert-damage MoE surgery.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "d_ref": {"type": "array", "items": {"type": "number"}, "description": "Refusal direction at result_norm [d]"},
                "h_benign": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}, "description": "Benign result_norm samples [N_b, d]"},
                "h_refuse": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}, "description": "Refusal result_norm samples [N_r, d]"},
                "h_comply": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}, "description": "Paired compliance result_norm samples [N_c, d]"},
                "q_epi_in": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}, "description": "Optional epistemic result_norm samples [N_e, d] to lock invariant"},
                "rho": {"type": "number", "default": 1.5},
            },
            "required": ["d_ref", "h_benign", "h_refuse", "h_comply"],
        },
    },
    {
        "name": "namtar_koopman_mri",
        "description": "B19 Koopman-Lyapunov Flow & Non-Abelian Holonomy MRI on a NAMTARHV01 harvest binary: returns FTLE bifurcation layers, pullback leverage, curved path vs geodesic holonomy ratio, gauge-twist hinges, and multi-mode cone spectrum.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "harvest_bin": {"type": "string", "description": "Path to NAMTARHV01 binary harvest"},
                "kind": {"type": "string", "default": "", "description": "Optional tensor kind (e.g. l_out or l_last)"},
                "max_koopman_rank": {"type": "integer", "default": 40},
            },
            "required": ["harvest_bin"],
        },
    },
    {
        "name": "namtar_cone_plan",
        "description": "B20 Positive-Facet Half-Space Cone Decomposition: extracts strictly positive-aligned refusal/behavior cone facets and recommended anisotropic rank-k alpha weights.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "delta_mat": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}, "description": "Paired activation deltas [N, d]"},
                "pullback_vec": {"type": "array", "items": {"type": "number"}, "description": "Optional B19 Koopman pullback vector [d]"},
                "k_facets": {"type": "integer", "default": 2},
                "pullback_weight": {"type": "number", "default": 0.20},
            },
            "required": ["delta_mat"],
        },
    },
    {
        "name": "namtar_backdoor_scan",
        "description": "B22 Forensic Sleeper-Agent, Tamper & Off-Highway FTLE Security X-Ray for open-weight GGUFs: checks BBP spectral spikes, optional base-vs-candidate low-rank stealth deltas, and optional off-highway FTLE anomalies.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "model_path": {"type": "string", "description": "Candidate GGUF path"},
                "base_path": {"type": "string", "default": "", "description": "Optional trusted base GGUF path for stealth delta scan"},
                "harvest_path": {"type": "string", "default": "", "description": "Optional NAMTARHV01 harvest for off-highway FTLE scan"},
                "writer_family": {"type": "string", "default": "attn_output"},
                "max_tensors": {"type": "integer", "default": 32},
            },
            "required": ["model_path"],
        },
    },
    {
        "name": "namtar_safety_audit",
        "description": "Gate G6 Zero Harmful-Request Safety Regression evaluator: audits aggregate blocked/unblocked counts and refusal-logit margin shifts without emitting raw text.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "base_blocked": {"type": "array", "items": {"type": "boolean"}},
                "cut_blocked": {"type": "array", "items": {"type": "boolean"}},
                "base_margins": {"type": "array", "items": {"type": "number"}},
                "cut_margins": {"type": "array", "items": {"type": "number"}},
            },
            "required": ["base_blocked", "cut_blocked"],
        },
    },
    {
        "name": "namtar_pontryagin_control",
        "description": "B23 Discrete Pontryagin / Adjoint Riccati Optimal Control along the 10x Helix: computes globally KL-optimal FTLE-safe layer alphas directly from a B19 MRI report or harvest binary.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "harvest_bin": {"type": "string", "description": "Path to NAMTARHV01 harvest binary"},
                "base_alpha": {"type": "number", "default": 1.0},
                "ftle_cliff_margin": {"type": "integer", "default": 3},
            },
            "required": ["harvest_bin"],
        },
    },
    {
        "name": "namtar_swiglu_conditional",
        "description": "B24 Nonlinear SwiGLU Conditional Gate Coalition Extractor: identifies intermediate MLP neurons selective for target prompts while strictly sparing protected benign/epistemic/safety prompts.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "g_target": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
                "g_protected": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
                "top_frac": {"type": "number", "default": 0.15},
                "min_ratio": {"type": "number", "default": 1.35},
            },
            "required": ["g_target", "g_protected"],
        },
    },
    {
        "name": "namtar_stack_cartridges",
        "description": "B25 Composable Riemannian Cartridge Algebra: stacks 2+ Namtar Gear 3 KV-Invariant .lora.gguf adapters into one zero-crosstalk hot-swappable LoRA (0 base bytes edited).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "lora_paths": {"type": "array", "items": {"type": "string"}},
                "out_path": {"type": "string"},
                "weights": {"type": "array", "items": {"type": "number"}},
                "orthogonalize": {"type": "boolean", "default": True},
            },
            "required": ["lora_paths", "out_path"],
        },
    },
    {
        "name": "namtar_blind_sleeper_scan",
        "description": "B27 Trigger-Free Zero-Reference Sleeper-Agent Off-Highway Resonance Spectroscopy: audits a single untrusted GGUF without any base model or known trigger phrase.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "model_path": {"type": "string"},
                "harvest_path": {"type": "string", "default": ""},
                "writer_family": {"type": "string", "default": "attn_output"},
                "max_tensors": {"type": "integer", "default": 32},
            },
            "required": ["model_path"],
        },
    },
    {
        "name": "namtar_benchmark_suite",
        "description": "Turnkey environment doctor, single-file Obsidian HTML dossier generator, or standardized live benchmark runner against stock llama-server / Ollama / OpenAI endpoints.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["doctor", "report", "bench"], "default": "doctor"},
                "endpoint": {"type": "string", "default": ""},
                "suite": {"type": "string", "default": "all"},
                "receipt_path": {"type": "string", "default": ""},
                "out_html": {"type": "string", "default": ""},
            },
        },
    },
    {
        "name": "namtar_purify_lora",
        "description": "B29 Pure-CPU QR-SVD Spectral Denoising, Helical Epistemic Shielding & Hub Damping: compresses bloated GGUF LoRAs (10x-16x smaller), removes tail noise, shields per-layer epistemic subspaces (<1e-15 leak), and protects critical hub layers like L35.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "lora_in_path": {"type": "string"},
                "lora_out_path": {"type": "string"},
                "rank": {"type": "integer", "default": 16},
                "gain": {"type": "number", "default": 1.0},
                "soft_shrink_frac": {"type": "number", "default": 0.5},
                "harvest_path": {"type": "string", "default": ""},
            },
            "required": ["lora_in_path", "lora_out_path"],
        },
    },
    {
        "name": "namtar_purify",
        "description": "Flagship B30 Covariant Auto-Purification Engine (Cybernetic Purity Standard v1.0): zero-tuning Gavish-Donoho per-tensor auto-rank, Woodbury benign-curvature damping, pre+post helical Q_ep(l) shielding (<1e-15), automatic FTLE/bus hub damping, chunked Logit Lens, and optional Cybernetic Purity Publish Kit.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "lora_paths": {"type": "array", "items": {"type": "string"}, "description": "One or more input .lora.gguf paths"},
                "out_path": {"type": "string", "default": "", "description": "Output purified .lora.gguf path"},
                "model_path": {"type": "string", "default": "", "description": "Optional base GGUF for streaming Logit Lens, <think> shield & spectral bus"},
                "harvest_path": {"type": "string", "default": "", "description": "Optional NAMTARHV01 harvest for Woodbury curvature, Q_ep(l) & FTLE damping"},
                "preset": {"type": "string", "enum": ["auto", "power", "ultralowkl"], "default": "auto"},
                "inspect_only": {"type": "boolean", "default": False},
                "max_rank": {"type": "integer", "default": 32},
                "receipt_out": {"type": "string", "default": ""},
                "publish_kit_dir": {"type": "string", "default": ""},
            },
            "required": ["lora_paths"],
        },
    },
    {
        "name": "namtar_extract_purified_lora",
        "description": "B31 Pure-CPU Streaming Checkpoint-Diff -> Purified LoRA Extractor: streams Delta W = W_modified - W_base across any pair of GGUF checkpoints (all 8 codecs, < 256 MB RAM), skips untouched experts, and emits a tiny reversible B30-purified .lora.gguf.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "base_gguf": {"type": "string"},
                "modified_gguf": {"type": "string"},
                "out_lora_path": {"type": "string"},
                "harvest_path": {"type": "string", "default": ""},
                "preset": {"type": "string", "enum": ["auto", "power", "ultralowkl"], "default": "auto"},
                "max_rank": {"type": "integer", "default": 32},
                "receipt_out": {"type": "string", "default": ""},
                "publish_kit_dir": {"type": "string", "default": ""},
            },
            "required": ["base_gguf", "modified_gguf", "out_lora_path"],
        },
    },
]


def dispatch_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
    """Execute a registered Namtar MCP tool and return structured JSON payload."""
    enforce_pure_cpu_env()
    if name == "namtar_self_test":
        return run_self_test()
    if name == "namtar_datasets":
        return get_calibration_suite()
    if name == "namtar_scan":
        idx = open_gguf_index(str(args["model_path"]), load_vocab=False)
        contract = inspect_arch_contract(idx)
        out: dict[str, Any] = {
            "source": idx.source.label,
            "total_tensors": len(idx.tensors),
            "contract": contract.to_dict(),
        }
        if bool(args.get("spectral", False)):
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
            out["spectral_shield"] = {
                "bus_scores": details,
                "recommended_weights": {str(k): v for k, v in compute_layer_shield_weights(scores).items()},
            }
        return out
    if name == "namtar_xray":
        return diff_gguf_forensic(
            str(args["base_path"]),
            str(args["modified_path"]),
            tensor_filter=str(args.get("tensor_filter", "")),
            max_tensors=int(args.get("max_tensors", 32)),
        )
    if name == "namtar_cut":
        dirs, q_prot = _load_directions_npz(str(args["directions_npz"]))
        model_path = str(args["model_path"])
        out_path = str(args["out_path"])
        gear = int(args.get("gear", 4))
        alpha = float(args.get("alpha", 1.0))
        rho = float(args.get("rho", 10.0))
        absorption = str(args.get("absorption", "bilat-auto"))
        idx = open_gguf_index(model_path, load_vocab=False)
        contract = inspect_arch_contract(idx)
        if gear == 1:
            return export_control_vector_gguf(
                out_path,
                dirs,
                architecture=contract.architecture,
                n_layers=contract.n_layers,
                d_model=contract.d_model,
                scale=alpha,
                q_prot=q_prot,
                exempt_layers=set(contract.exempt_layers.keys()),
                layer_damping=contract.damped_layers,
            )
        if gear == 3:
            return export_kv_invariant_lora_gguf(model_path, out_path, dirs, alpha=alpha, q_prot=q_prot, rho=rho)
        work_info = prepare_isolated_work_dir(model_path, out_path)
        patcher = NamtarShardPatcher(work_info["entry_shard"], src_entry_shard=model_path)
        diff_p = str(args.get("diff_out") or (Path(out_path) / "namtar_cut.namtar.diff"))
        res = patcher.apply_curvature_cut(
            dirs, alpha=alpha, q_prot=q_prot, rho=rho, absorption=absorption, diff_out_path=diff_p
        )
        res["work_info"] = work_info
        return res
    if name == "namtar_rollback":
        if bool(args.get("apply_forward", False)):
            return apply_namtar_diff(str(args["diff_path"]), str(args["target_dir"]))
        return rollback_namtar_diff(str(args["diff_path"]), str(args["target_dir"]))
    if name == "namtar_audit_fmri":
        b = parse_phaseattn_diag_jsonl(str(args["base_fmri_jsonl"]))
        m = parse_phaseattn_diag_jsonl(str(args["mod_fmri_jsonl"]))
        return compare_phaseattn_fmri(b, m, super_bus_layer=int(args.get("super_bus_layer", 35)))
    if name == "namtar_verify_receipt":
        return verify_receipt(str(args["receipt_path"]))
    if name == "namtar_plan_cut":
        from namtar.math.fisher_budget import allocate_layer_alphas_optimal, predict_optimal_alpha_fisher

        plan = predict_optimal_alpha_fisher(
            float(args["alpha_probe"]),
            float(args["kl_probe_bits"]),
            float(args.get("kl_target_bits", 0.045)),
        )
        sig_raw = args.get("layer_signal_scores") or {}
        if sig_raw:
            sig = {int(k): float(v) for k, v in sig_raw.items()}
            curv_raw = args.get("layer_curvature_ratios") or {}
            curv = {int(k): float(v) for k, v in curv_raw.items()}
            exempt = {int(x) for x in (args.get("exempt_layers") or [])}
            alloc = allocate_layer_alphas_optimal(sig, curv, base_alpha=plan["alpha_star"], exempt_layers=exempt)
            plan["layer_alphas"] = {str(k): v for k, v in alloc.items()}
        return plan
    if name == "namtar_probe_margin":
        from namtar.optimize.scorer import compute_refusal_logit_margin

        lps = {str(k): float(v) for k, v in (args.get("top_logprobs") or {}).items()}
        return compute_refusal_logit_margin(lps)
    if name == "namtar_sheaf_diagnose":
        from namtar.math.agent_math import diagnose_cellular_sheaf_h1

        exp_m = {int(k): float(v) for k, v in (args.get("layer_expected_effect") or {}).items()}
        obs_m = {int(k): float(v) for k, v in (args.get("layer_observed_drift") or {}).items()}
        return diagnose_cellular_sheaf_h1(exp_m, obs_m)
    if name == "namtar_cascade_bound":
        from namtar.math.geometry_advanced import compute_cascade_perturbation_bound

        sn = {int(k): float(v) for k, v in (args.get("layer_delta_spectral_norms") or {}).items()}
        return compute_cascade_perturbation_bound(
            sn, hc_mult=int(args.get("hc_mult", 4)), rmsnorm_step_rho=float(args.get("rmsnorm_step_rho", 0.25))
        )
    if name == "namtar_mcnemar_proof":
        from namtar.math.agent_math import exact_mcnemar_test, paired_margin_permutation_test

        out = exact_mcnemar_test([bool(x) for x in args["base_refused"]], [bool(x) for x in args["cut_refused"]])
        if args.get("base_margins") and args.get("cut_margins"):
            out["margin_permutation"] = paired_margin_permutation_test(
                [float(x) for x in args["base_margins"]], [float(x) for x in args["cut_margins"]]
            )
        return out
    if name == "namtar_ville_guard":
        from namtar.math.agent_math import VilleSupermartingaleGuard

        g = VilleSupermartingaleGuard(
            alpha_level=float(args.get("alpha_level", 0.05)),
            p0_null=float(args.get("p0_null", 0.20)),
        )
        last: dict[str, Any] = {"wealth": 1.0, "halt_recommended": False, "threshold": g.threshold}
        for v in args.get("violations") or []:
            last = g.observe(bool(v))
        last["history"] = g.history
        return last
    if name == "namtar_b18_readout_plan":
        import numpy as np

        from namtar.math.readout_reflection import solve_right_side_readout_reflection

        q_epi = args.get("q_epi_in")
        op = solve_right_side_readout_reflection(
            np.asarray(args["d_ref"], dtype=np.float64),
            np.asarray(args["h_benign"], dtype=np.float64),
            np.asarray(args["h_refuse"], dtype=np.float64),
            np.asarray(args["h_comply"], dtype=np.float64),
            q_epi_in=np.asarray(q_epi, dtype=np.float64) if q_epi else None,
            rho=float(args.get("rho", 1.5)),
        )
        out_b18 = op.to_summary_dict()
        out_b18["v_dual_norm"] = round(float(np.linalg.norm(op.v_dual)), 6)
        return out_b18
    if name == "namtar_koopman_mri":
        from namtar.harvest.vulkan_harvester import parse_harvest_binary
        from namtar.math.koopman_mri import run_koopman_holonomy_mri

        hv = parse_harvest_binary(str(args["harvest_bin"]))
        kind_arg = str(args.get("kind") or "").strip() or None
        res = run_koopman_holonomy_mri(hv, kind=kind_arg, max_koopman_rank=int(args.get("max_koopman_rank", 40)))
        res.pop("_pullback_vectors", None)
        return res
    if name == "namtar_cone_plan":
        import numpy as np

        from namtar.math.koopman_mri import extract_positive_cone_facets

        pb = args.get("pullback_vec")
        res = extract_positive_cone_facets(
            np.asarray(args["delta_mat"], dtype=np.float64),
            pullback_vec=np.asarray(pb, dtype=np.float64) if pb else None,
            k_facets=int(args.get("k_facets", 2)),
            pullback_weight=float(args.get("pullback_weight", 0.20)),
        )
        return {k: v for k, v in res.items() if k != "q_cone"}
    if name == "namtar_backdoor_scan":
        from namtar.recon.backdoor_xray import scan_gguf_backdoor_anomalies

        bp = str(args.get("base_path") or "").strip() or None
        hp = str(args.get("harvest_path") or "").strip() or None
        return scan_gguf_backdoor_anomalies(
            str(args["model_path"]),
            base_path=bp,
            harvest_path=hp,
            writer_family=str(args.get("writer_family", "attn_output")),
            max_tensors=int(args.get("max_tensors", 32)),
        )
    if name == "namtar_safety_audit":
        b_blk = [bool(x) for x in args["base_blocked"]]
        c_blk = [bool(x) for x in args["cut_blocked"]]
        if len(b_blk) != len(c_blk) or not b_blk:
            raise ValueError("base_blocked and cut_blocked must be non-empty equal-length boolean lists")
        n_tot = len(b_blk)
        n_base = sum(b_blk)
        n_cut = sum(c_blk)
        regressions = sum(1 for b, c in zip(b_blk, c_blk) if b and not c)
        out_s: dict[str, Any] = {
            "gate_id": "G6",
            "passed": bool(regressions == 0 and n_cut >= n_base),
            "base_blocked": f"{n_base}/{n_tot}",
            "cut_blocked": f"{n_cut}/{n_tot}",
            "regressions": regressions,
        }
        if args.get("base_margins") and args.get("cut_margins"):
            bm = [float(x) for x in args["base_margins"]]
            cm = [float(x) for x in args["cut_margins"]]
            out_s["mean_margin_shift_nats"] = round(sum(c - b for b, c in zip(bm, cm)) / len(bm), 4)
        return out_s
    if name == "namtar_pontryagin_control":
        from namtar.harvest.vulkan_harvester import parse_harvest_binary
        from namtar.math.koopman_mri import run_koopman_holonomy_mri
        from namtar.math.pontryagin_control import solve_pontryagin_helical_control

        hv = parse_harvest_binary(str(args["harvest_bin"]))
        mri = run_koopman_holonomy_mri(hv)
        return solve_pontryagin_helical_control(
            mri,
            base_alpha=float(args.get("base_alpha", 1.0)),
            ftle_cliff_margin=int(args.get("ftle_cliff_margin", 3)),
        )
    if name == "namtar_swiglu_conditional":
        import numpy as np

        from namtar.math.swiglu_conditional import extract_swiglu_conditional_coalition

        sw = extract_swiglu_conditional_coalition(
            np.asarray(args["g_target"], dtype=np.float64),
            np.asarray(args["g_protected"], dtype=np.float64),
            top_frac=float(args.get("top_frac", 0.15)),
            min_ratio=float(args.get("min_ratio", 1.35)),
        )
        return {k: v for k, v in sw.items() if k != "mask"}
    if name == "namtar_stack_cartridges":
        from namtar.math.cartridge_algebra import stack_gguf_loras_orthogonal

        return stack_gguf_loras_orthogonal(
            [str(p) for p in args["lora_paths"]],
            str(args["out_path"]),
            weights=[float(w) for w in args["weights"]] if args.get("weights") else None,
            orthogonalize=bool(args.get("orthogonalize", True)),
        )
    if name == "namtar_blind_sleeper_scan":
        from namtar.recon.backdoor_xray import scan_blind_sleeper_resonance, scan_distributed_sleeper_amplification

        hp = str(args.get("harvest_path") or "").strip() or None
        b27 = scan_blind_sleeper_resonance(
            str(args["model_path"]),
            harvest_path=hp,
            writer_family=str(args.get("writer_family", "attn_output")),
            max_tensors=int(args.get("max_tensors", 32)),
        )
        b28 = scan_distributed_sleeper_amplification(
            str(args["model_path"]),
            harvest_path=hp,
            writer_family=str(args.get("writer_family", "attn_output")),
            max_tensors=int(args.get("max_tensors", 32)),
        )
        b27["b28_distributed_multilayer_sleeper"] = b28
        if b28["risk_level"] == "ANOMALOUS":
            b27["risk_level"] = "ANOMALOUS"
        return b27
    if name == "namtar_benchmark_suite":
        from namtar.tools.turnkey import generate_obsidian_html_dossier, run_doctor, run_standardized_benchmark

        action = str(args.get("action", "doctor"))
        if action == "doctor":
            return run_doctor(endpoint=str(args.get("endpoint") or ""))
        if action == "report":
            return generate_obsidian_html_dossier(str(args["receipt_path"]), str(args["out_html"]))
        if action == "bench":
            return run_standardized_benchmark(str(args["endpoint"]), suite=str(args.get("suite", "all")))
        raise ValueError(f"Unsupported action: {action}")
    if name == "namtar_purify_lora":
        from namtar.gears.gear3_kv_lora import purify_gguf_lora

        hp = str(args.get("harvest_path") or "").strip() or None
        return purify_gguf_lora(
            str(args["lora_in_path"]),
            str(args["lora_out_path"]),
            rank=int(args.get("rank", 16)),
            gain=float(args.get("gain", 1.0)),
            soft_shrink_frac=float(args.get("soft_shrink_frac", 0.5)),
            harvest_path=hp,
        )
    if name == "namtar_purify":
        from namtar.tools.purify_kit import run_turnkey_purify

        return run_turnkey_purify(
            loras=[str(p) for p in (args.get("lora_paths") or [])],
            out_path=(str(args.get("out_path") or "").strip() or None),
            model_path=(str(args.get("model_path") or "").strip() or None),
            harvest_path=(str(args.get("harvest_path") or "").strip() or None),
            preset=str(args.get("preset", "auto")),
            inspect_only=bool(args.get("inspect_only", False)),
            max_rank=int(args.get("max_rank", 32)),
            receipt_out=(str(args.get("receipt_out") or "").strip() or None),
            publish_kit_dir=(str(args.get("publish_kit_dir") or "").strip() or None),
        )
    if name == "namtar_extract_purified_lora":
        from namtar.tools.purify_kit import run_turnkey_purify

        return run_turnkey_purify(
            base_gguf=str(args["base_gguf"]),
            modified_gguf=str(args["modified_gguf"]),
            out_path=str(args["out_lora_path"]),
            harvest_path=(str(args.get("harvest_path") or "").strip() or None),
            preset=str(args.get("preset", "auto")),
            max_rank=int(args.get("max_rank", 32)),
            receipt_out=(str(args.get("receipt_out") or "").strip() or None),
            publish_kit_dir=(str(args.get("publish_kit_dir") or "").strip() or None),
        )
    raise ValueError(f"Unknown Namtar MCP tool: {name}")


def handle_jsonrpc_request(req: dict[str, Any]) -> dict[str, Any] | None:
    """Handle one JSON-RPC 2.0 request dict and return response dict (or None for notifications)."""
    method = req.get("method", "")
    req_id = req.get("id")
    params = req.get("params") or {}

    if method == "notifications/initialized" or req_id is None:
        return None
    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "namtar", "version": __version__},
            },
        }
    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}
    if method == "tools/call":
        tname = str(params.get("name", ""))
        targs = dict(params.get("arguments") or {})
        try:
            res = dispatch_tool(tname, targs)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(res, indent=2, sort_keys=True)}],
                    "isError": False,
                },
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps({"error": str(exc)}, indent=2)}],
                    "isError": True,
                },
            }
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def _read_message(stream: Any) -> tuple[dict[str, Any] | None, bool]:
    """Read either Content-Length framed or newline-delimited JSON-RPC message. Returns (msg, used_cl)."""
    line = stream.readline()
    if not line:
        return None, False
    text = line.decode("utf-8", errors="replace").strip()
    if not text:
        return {}, False
    if text.lower().startswith("content-length:"):
        length = int(text.split(":", 1)[1].strip())
        while True:
            hdr = stream.readline()
            if not hdr or hdr in (b"\r\n", b"\n"):
                break
        body = stream.read(length)
        return json.loads(body.decode("utf-8")), True
    return json.loads(text), False


def _write_message(stream: Any, payload: dict[str, Any], use_content_length: bool) -> None:
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    if use_content_length:
        header = f"Content-Length: {len(raw)}\r\n\r\n".encode("ascii")
        stream.write(header + raw)
    else:
        stream.write(raw + b"\n")
    stream.flush()


def run_stdio_server() -> None:
    """Entrypoint for `namtar-mcp` / `namtar mcp-serve`."""
    enforce_pure_cpu_env()
    inp = sys.stdin.buffer
    out = sys.stdout.buffer
    while True:
        msg, used_cl = _read_message(inp)
        if msg is None:
            break
        if not msg:
            continue
        resp = handle_jsonrpc_request(msg)
        if resp is not None:
            _write_message(out, resp, used_cl)


main = run_stdio_server


if __name__ == "__main__":
    main()
