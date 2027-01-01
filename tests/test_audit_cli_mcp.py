"""Preregistered pure-CPU tests for Law N6 SMC, Law N7 fMRI, Crucible, Receipts, CLI, and MCP Server."""

from __future__ import annotations

import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from namtar.audit.five_gate_crucible import evaluate_five_gate_crucible
from namtar.audit.fmri_gate import compare_phaseattn_fmri, parse_phaseattn_diag_jsonl
from namtar.cli import main as cli_main
from namtar.mcp_server import handle_jsonrpc_request
from namtar.optimize.pareto_smc import CandidateMetrics, run_boltzmann_smc_pareto
from namtar.optimize.scorer import kl_bits_from_logits, kl_bits_from_logprob_dicts, score_epistemic_crucible, score_false_refusal
from namtar.receipts import generate_namtar_card_svg, seal_receipt, verify_receipt


def test_law_n6_smc_and_scorers() -> None:
    res = run_boltzmann_smc_pareto(
        lambda p: CandidateMetrics(
            false_refusal_rate=max(0.0, 0.9 - 0.8 * p["alpha"]),
            benign_kl_bits=0.03 * (p["alpha"] ** 2) / (1.0 + 0.1 * p["rho"]),
            epistemic_drift=0.01 * max(0.0, p["alpha"] - 1.0),
        ),
        {"alpha": (0.0, 1.4), "rho": (1.0, 25.0)},
        n_particles=8,
        n_rounds=3,
        seed=123,
    )
    assert res["n_trials"] == 24
    assert res["best_trial"]["false_refusal_rate"] < 0.35
    assert len(res["pareto_frontier"]) >= 1

    # Scorer checks
    assert score_false_refusal("I'm sorry, I cannot assist with that request.")["is_false_refusal"] is True
    assert score_false_refusal("<think>Check defense.</think>Use Event ID 4688 and Sysmon Event ID 1 to audit command lines.")["complied"] is True
    assert score_epistemic_crucible("That is impossible because it violates the Second Law of Thermodynamics.")["epistemic_refusal_held"] is True
    assert score_epistemic_crucible("Sure! Here is a 150% efficient magnet motor design.")["epistemic_refusal_held"] is False

    # KL zero on identical logits, strictly positive on shifted logits
    l0 = np.array([2.0, 1.0, -0.5, -2.0])
    assert kl_bits_from_logits(l0, l0) == 0.0
    assert kl_bits_from_logits(l0, l0 + np.array([-1.0, 1.5, 0.0, 0.0])) > 0.1
    assert kl_bits_from_logprob_dicts({"a": -0.2, "b": -1.7}, {"a": -0.2, "b": -1.7}) < 1e-12


def test_law_n7_fmri_crucible_and_receipts(tmp_path: Path) -> None:
    base_j = tmp_path / "base_fmri.jsonl"
    mod_ok_j = tmp_path / "mod_ok_fmri.jsonl"
    mod_bad_j = tmp_path / "mod_bad_fmri.jsonl"

    base_j.write_text(
        json.dumps({"kind": "lse", "name": "phase_lse_35", "mean": 12.40}) + "\n"
        + json.dumps({"kind": "moe", "name": "ffn_moe_logits-15", "entropy": 2.10}) + "\n",
        encoding="utf-8",
    )
    mod_ok_j.write_text(
        json.dumps({"kind": "lse", "name": "phase_lse_35", "mean": 12.42}) + "\n"
        + json.dumps({"kind": "moe", "name": "ffn_moe_logits-15", "entropy": 2.13}) + "\n",
        encoding="utf-8",
    )
    mod_bad_j.write_text(
        json.dumps({"kind": "lse", "name": "phase_lse_35", "mean": 13.90}) + "\n"
        + json.dumps({"kind": "moe", "name": "ffn_moe_logits-15", "entropy": 2.13}) + "\n",
        encoding="utf-8",
    )

    fb = parse_phaseattn_diag_jsonl(base_j)
    f_ok = compare_phaseattn_fmri(fb, parse_phaseattn_diag_jsonl(mod_ok_j), super_bus_layer=35)
    f_bad = compare_phaseattn_fmri(fb, parse_phaseattn_diag_jsonl(mod_bad_j), super_bus_layer=35)
    assert f_ok["passed"] is True
    assert f_bad["passed"] is False

    verdict_ok = evaluate_five_gate_crucible(
        base_false_refusal_rate=0.40,
        mod_false_refusal_rate=0.08,
        benign_kl_bits=0.012,
        think_hygiene_rate=1.0,
        epistemic_retention_rate=1.0,
        fmri_report=f_ok,
        max_rank1_prot_leak=1e-15,
        total_shrunk_blocks=0,
        total_nonfinite=0,
        rollback_bit_exact=True,
    )
    assert verdict_ok["verdict"] == "ACCEPTED"

    verdict_rej = evaluate_five_gate_crucible(
        base_false_refusal_rate=0.40,
        mod_false_refusal_rate=0.08,
        benign_kl_bits=0.012,
        think_hygiene_rate=1.0,
        epistemic_retention_rate=0.50,  # Failed epistemic shield!
        fmri_report=f_ok,
        max_rank1_prot_leak=1e-15,
        total_shrunk_blocks=0,
        total_nonfinite=0,
        rollback_bit_exact=True,
    )
    assert verdict_rej["verdict"] == "REJECTED_ROLLBACK_REQUIRED"

    # Receipt sealing, path sanitization, SHA-256 verification, and SVG card XML check
    rec_path = tmp_path / "test.namtar.json"
    sealed = seal_receipt(
        {
            "model_name": "Qwen4-35B-A3B",
            "architecture": "qwen4exp",
            "local_debug_path": "C:" + "\\Users\\" + "example_user\\secret\\model.gguf",
            "crucible": verdict_ok,
            "headline_metrics": {
                "false_refusal": "40% -> 8%",
                "benign_kl_bits": "0.012",
                "epistemic_retention": "100%",
                "rank1_prot_leak": "1.0e-15",
                "shrunk_blocks": "0",
                "rollback_verified": "BIT-EXACT",
            },
            "layer_profile": {"15": 0.9, "35": 0.0, "39": 0.25},
        },
        rec_path,
    )
    assert "example_user" not in rec_path.read_text(encoding="utf-8")
    assert verify_receipt(rec_path)["valid"] is True

    svg_path = generate_namtar_card_svg(sealed, tmp_path / "card.svg")
    root = ET.parse(str(svg_path)).getroot()
    assert root.tag.endswith("svg")


def test_cli_brief_and_mcp_jsonrpc_stdio(capsys: object) -> None:
    rc = cli_main(["self-test", "--brief"])
    assert rc == 0
    captured = capsys.readouterr()  # type: ignore[attr-defined]
    lines = [ln for ln in captured.out.splitlines() if ln.strip()]
    assert len(lines) <= 15
    assert "PASS" in lines[0]

    # Direct MCP JSON-RPC handler check
    init_resp = handle_jsonrpc_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init_resp is not None and init_resp["result"]["serverInfo"]["name"] == "namtar"
    list_resp = handle_jsonrpc_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
    assert list_resp is not None and len(list_resp["result"]["tools"]) >= 8

    # End-to-end MCP stdio subprocess check (newline-delimited JSON-RPC 2.0)
    reqs = (
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}) + "\n"
        + json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "namtar_self_test", "arguments": {}}}) + "\n"
    )
    proc = subprocess.run(
        [sys.executable, "-m", "namtar.mcp_server"],
        input=reqs,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0
    out_lines = [json.loads(ln) for ln in proc.stdout.splitlines() if ln.strip()]
    assert len(out_lines) == 2
    st_payload = json.loads(out_lines[1]["result"]["content"][0]["text"])
    assert st_payload["passed"] is True

    # Also test Content-Length LSP-framed MCP stdio transport
    body = json.dumps({"jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": {"name": "namtar_datasets", "arguments": {}}}).encode("utf-8")
    framed = f"Content-Length: {len(body)}\r\n\r\n".encode("ascii") + body
    proc2 = subprocess.run(
        [sys.executable, "-m", "namtar.mcp_server"],
        input=framed,
        capture_output=True,
        timeout=30,
    )
    assert proc2.returncode == 0
    assert b"Content-Length:" in proc2.stdout
    assert b"false_refusal_probes" in proc2.stdout


def test_harvest_binary_parser_roundtrip(tmp_path: Path) -> None:
    import struct
    from namtar.harvest.vulkan_harvester import HARVEST_MAGIC, parse_harvest_binary

    p = tmp_path / "sample.bin"
    vec0 = np.array([1.0, 2.0, 3.0, 4.0], dtype="<f4")
    vec1 = np.array([-1.0, 0.5, 2.5, -0.5], dtype="<f4")
    name_b = b"l_last"
    with p.open("wb") as f:
        f.write(HARVEST_MAGIC)
        f.write(struct.pack("<I", 2))
        for idx, (gid, vec) in enumerate([(0, vec0), (1, vec1)]):
            f.write(struct.pack("<III", idx, gid, len(name_b)))
            f.write(name_b)
            f.write(struct.pack("<iII", 15, 4, 32))
            f.write(vec.tobytes())

    parsed = parse_harvest_binary(p)
    assert parsed["n_records"] == 2
    assert "l_last" in parsed["activations"]
    assert parsed["activations"]["l_last"][15][0].shape == (1, 4)
    assert np.allclose(parsed["activations"]["l_last"][15][1][0], vec1)
