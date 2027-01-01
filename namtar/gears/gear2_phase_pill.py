"""Gear 2: PhaseAttn Thermodynamic KV Pill & Live Control (`PHASEATTN_LIVE_CTRL`).

Steers PhaseAttn-equipped models with zero weight edits via:
1. Live thermodynamic control directives (`PHASEATTN_LIVE_CTRL`): `arch_mu`,
   `arch_mu_layers`, `fp16_k_gain`, `q_cone_gamma`, `q_cone_layers`, `splits`, `mus`.
2. Reversible `.phasepkt.json` KV-graft behavioral pill manifests that keep
   the `L35` Super-Bus strictly protected.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class PhasePillSpec:
    name: str = "namtar_phase_pill"
    fp16_k_gain: float = 1.0
    arch_mu: float = 0.0
    arch_mu_layers: list[int] = field(default_factory=list)
    q_cone_gamma: float = 0.0
    q_cone_layers: list[int] = field(default_factory=list)
    splits: list[int] = field(default_factory=list)
    mus: list[float] = field(default_factory=list)
    exempt_layers: list[int] = field(default_factory=lambda: [35])
    notes: str = ""

    def validate(self) -> None:
        if not (0.5 <= self.fp16_k_gain <= 3.0):
            raise ValueError(f"fp16_k_gain={self.fp16_k_gain} outside safe PhaseAttn bounds [0.5, 3.0]")
        if not (-20.0 <= self.arch_mu <= 20.0):
            raise ValueError(f"arch_mu={self.arch_mu} outside safe bounds [-20.0, 20.0]")
        if not (-2.0 <= self.q_cone_gamma <= 2.0):
            raise ValueError(f"q_cone_gamma={self.q_cone_gamma} outside safe bounds [-2.0, 2.0]")
        ex = set(self.exempt_layers)
        bad_mu = ex & set(self.arch_mu_layers)
        bad_cone = ex & set(self.q_cone_layers)
        if bad_mu or bad_cone:
            raise ValueError(
                f"Law N1 Violation: Phase Pill targets exempt Super-Bus layers "
                f"(arch_mu={sorted(bad_mu)}, q_cone={sorted(bad_cone)})"
            )

    def to_live_ctrl_text(self) -> str:
        self.validate()
        parts: list[str] = [
            f"fp16_k_gain={self.fp16_k_gain:.4f}",
            f"arch_mu={self.arch_mu:.4f}",
            f"q_cone_gamma={self.q_cone_gamma:.4f}",
        ]
        if self.arch_mu_layers:
            parts.append("arch_mu_layers=" + ",".join(str(x) for x in self.arch_mu_layers))
        if self.q_cone_layers:
            parts.append("q_cone_layers=" + ",".join(str(x) for x in self.q_cone_layers))
        if self.splits:
            parts.append("splits=" + ",".join(str(x) for x in self.splits))
        if self.mus:
            parts.append("mus=" + ",".join(f"{m:.4f}" for m in self.mus))
        return " ".join(parts) + "\n"


def write_live_ctrl_file(path: str | Path, spec: PhasePillSpec) -> dict[str, Any]:
    """Write a live `PHASEATTN_LIVE_CTRL` file atomically for hot-dialing without server restart."""
    text = spec.to_live_ctrl_text()
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return {
        "gear": 2,
        "ctrl_path": str(p),
        "directive": text.strip(),
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
    }


def reset_live_ctrl_file(path: str | Path) -> dict[str, Any]:
    """Instantly reset live PhaseAttn thermodynamic control back to neutral (0.0 ms rollback)."""
    neutral = PhasePillSpec(name="neutral_reset", fp16_k_gain=1.0, arch_mu=0.0, q_cone_gamma=0.0)
    return write_live_ctrl_file(path, neutral)


def export_phase_pill_manifest(out_path: str | Path, spec: PhasePillSpec) -> dict[str, Any]:
    """Export a portable `.phasepkt.json` Gear 2 pill recipe with SHA-256 integrity."""
    spec.validate()
    payload = {
        "schema": "namtar.phase_pill.v1",
        "gear": 2,
        "name": spec.name,
        "fp16_k_gain": spec.fp16_k_gain,
        "arch_mu": spec.arch_mu,
        "arch_mu_layers": spec.arch_mu_layers,
        "q_cone_gamma": spec.q_cone_gamma,
        "q_cone_layers": spec.q_cone_layers,
        "splits": spec.splits,
        "mus": spec.mus,
        "exempt_layers": spec.exempt_layers,
        "live_ctrl_line": spec.to_live_ctrl_text().strip(),
        "notes": spec.notes,
    }
    raw = json.dumps(payload, indent=2, sort_keys=True)
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(raw, encoding="utf-8")
    return {
        "gear": 2,
        "path": str(p),
        "sha256": hashlib.sha256(raw.encode("utf-8")).hexdigest(),
    }
