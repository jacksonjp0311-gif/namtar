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
