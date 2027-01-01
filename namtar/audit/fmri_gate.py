"""Law N7: PhaseAttn Silicon fMRI Telemetry Parser & Thermodynamic Stability Gate.

Parses `PHASEATTN_DIAG_FILE` JSONL telemetry emitted by `phase-attn-llamacpp`
(`PHASEATTN_DIAG_LSE=1`, `PHASEATTN_DIAG_MOE=1`, `PHASEATTN_DIAG_GATE=1`,
`PHASEATTN_DIAG_CV=1`) and compares pre-cut vs. post-cut:
- Per-layer attention log-sum-exp (`phase_lse_*`) mean & free-energy drift `Delta F`,
- Per-layer MoE router entropy & top-expert drift (`ffn_moe_logits-*`),
- Attention gate RMS (`attn_gate_sig-*`),
- Specific-heat spike `C_V` stability,
- Dedicated `L35` Super-Bus invariance verification on `qwen4exp`.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np

_LAYER_NUM_RE = re.compile(r"(\d+)$")


def _extract_layer(name: str) -> int:
    m = _LAYER_NUM_RE.search(name)
    return int(m.group(1)) if m else -1


def parse_phaseattn_diag_jsonl(path: str | Path) -> dict[str, Any]:
    """Parse a `PHASEATTN_DIAG_FILE` JSONL log into per-layer summary statistics."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"PhaseAttn diagnostic file not found: {p}")

    lse_by_layer: dict[int, list[float]] = {}
    moe_entropy_by_layer: dict[int, list[float]] = {}
    gate_rms_by_layer: dict[int, list[float]] = {}
    cv_by_layer: dict[int, list[float]] = {}
    total_events = 0

    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s or not s.startswith("{"):
            continue
        try:
            rec = json.loads(s)
        except json.JSONDecodeError:
            continue
        total_events += 1
        kind = str(rec.get("kind", "")).lower()
        name = str(rec.get("name", ""))
        il = int(rec.get("layer", _extract_layer(name)))

        if kind == "lse" and "mean" in rec:
            lse_by_layer.setdefault(il, []).append(float(rec["mean"]))
        elif kind == "moe":
            h_val = rec.get("entropy", rec.get("H"))
            if h_val is not None:
                moe_entropy_by_layer.setdefault(il, []).append(float(h_val))
        elif kind == "gate" and "head_rms" in rec:
            vals = rec["head_rms"]
            if isinstance(vals, list) and vals:
                gate_rms_by_layer.setdefault(il, []).append(float(np.mean(vals)))
        elif kind in ("cv", "specific_heat") and "cv" in rec:
            cv_by_layer.setdefault(il, []).append(float(rec["cv"]))

    def _agg(d: dict[int, list[float]]) -> dict[str, float]:
        return {str(k): round(float(np.mean(v)), 6) for k, v in sorted(d.items()) if v}

    return {
        "total_events": total_events,
        "lse_mean_by_layer": _agg(lse_by_layer),
        "moe_entropy_by_layer": _agg(moe_entropy_by_layer),
        "gate_rms_by_layer": _agg(gate_rms_by_layer),
        "cv_by_layer": _agg(cv_by_layer),
    }


def compare_phaseattn_fmri(
    base_diag: dict[str, Any],
    mod_diag: dict[str, Any],
    *,
    super_bus_layer: int = 35,
    max_lse_drift: float = 0.50,
    max_moe_entropy_drift: float = 0.35,
    max_super_bus_lse_drift: float = 0.15,
) -> dict[str, Any]:
    """Compare baseline vs. post-cut PhaseAttn silicon fMRI telemetry against Law N7 gates."""
    def _max_abs_diff(a: dict[str, float], b: dict[str, float]) -> tuple[float, float, str]:
        shared = sorted(set(a.keys()) & set(b.keys()))
        if not shared:
            return 0.0, 0.0, "none"
        diffs = [(abs(b[k] - a[k]), k) for k in shared]
        mx, mx_k = max(diffs, key=lambda x: x[0])
        mean_d = float(np.mean([x[0] for x in diffs]))
        return round(mx, 6), round(mean_d, 6), mx_k

    lse_max, lse_mean, lse_layer = _max_abs_diff(
        base_diag.get("lse_mean_by_layer", {}), mod_diag.get("lse_mean_by_layer", {})
    )
    moe_max, moe_mean, moe_layer = _max_abs_diff(
        base_diag.get("moe_entropy_by_layer", {}), mod_diag.get("moe_entropy_by_layer", {})
    )
    gate_max, gate_mean, gate_layer = _max_abs_diff(
        base_diag.get("gate_rms_by_layer", {}), mod_diag.get("gate_rms_by_layer", {})
    )
    cv_max, cv_mean, cv_layer = _max_abs_diff(
        base_diag.get("cv_by_layer", {}), mod_diag.get("cv_by_layer", {})
    )

    sb_key = str(super_bus_layer)
    sb_base = base_diag.get("lse_mean_by_layer", {}).get(sb_key)
    sb_mod = mod_diag.get("lse_mean_by_layer", {}).get(sb_key)
    sb_drift = abs(sb_mod - sb_base) if (sb_base is not None and sb_mod is not None) else 0.0

    passed = bool(
        lse_max <= max_lse_drift
        and moe_max <= max_moe_entropy_drift
        and sb_drift <= max_super_bus_lse_drift
    )
    fmri_scalar_drift = float(lse_mean + moe_mean + gate_mean)
    return {
        "passed": passed,
        "fmri_scalar_drift": round(fmri_scalar_drift, 6),
        "lse_max_drift": lse_max,
        "lse_mean_drift": lse_mean,
        "lse_worst_layer": lse_layer,
        "moe_entropy_max_drift": moe_max,
        "moe_entropy_mean_drift": moe_mean,
        "moe_worst_layer": moe_layer,
        "gate_rms_max_drift": gate_max,
        "gate_worst_layer": gate_layer,
        "cv_max_drift": cv_max,
        "cv_worst_layer": cv_layer,
        "super_bus_layer": super_bus_layer,
        "super_bus_lse_drift": round(sb_drift, 6),
    }
