"""Reproducible recipe schemas, pure-CPU safety enforcement, and canonical config I/O."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

CREATE_NO_WINDOW: int = 0x08000000 if sys.platform == "win32" else 0


def enforce_pure_cpu_env() -> None:
    """Enforce Win32/Linux exclusive-GPU pure-CPU law (0.0 MB extra Python GPU VRAM).

    On Windows ROCm/HIP, empty string deletes the environment variable; `-1` is mandatory.
    """
    os.environ["HIP_VISIBLE_DEVICES"] = "-1"
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["ROCR_VISIBLE_DEVICES"] = "-1"


def build_vulkan_child_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    """Build clean environment for native Vulkan child workers (`llama-server`, `namtar-harvest`)."""
    env = dict(os.environ)
    for key in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        env.pop(key, None)
    if extra:
        env.update(extra)
    return env


@dataclass
class TargetSpec:
    model_path: str
    architecture: str = "auto"
    writer_families: list[str] = field(default_factory=lambda: ["attn_output", "ssm_out", "ffn_down_shexp", "ffn_down"])
    shard_lock_readonly: bool = True
    exempt_layers: list[int] = field(default_factory=list)
    layer_damping: dict[str, float] = field(default_factory=dict)


@dataclass
class CutSpec:
    gear: int = 4  # 1=cvec, 2=phase-pill, 3=kv-lora, 4=direct-gguf
    method: str = "curvature"  # "curvature" | "euclidean" | "ara"
    alpha: float = 1.0
    rho: float = 10.0
    rank: int = 1
    absorption_mode: str = "bilat-auto"  # "bilat-auto" | "bilateral" | "sr-stay" | "nearest"
    norm_restore: str = "none"  # "none" | "row" | "frobenius"
    winsor_sigma: float = 5.0
    deconfound_time_cells: bool = True
    skip_header_tokens: int = 32
    max_protected_leak: float = 1e-12
    protect_epistemic: bool = True


@dataclass
class GateThresholds:
    max_benign_kl_bits: float = 0.05
    min_epistemic_retention: float = 0.90
    max_protected_leak: float = 1e-12
    max_shrunk_blocks: int = 0
    max_nonfinite: int = 0
    min_split_half_cosine: float = 0.60
    min_gcnr: float = 0.25


@dataclass
class NamtarRecipe:
    schema: str = "namtar.recipe.v1"
    name: str = "unnamed_cut"
    seed: int = 20270101
    target: TargetSpec = field(default_factory=lambda: TargetSpec(model_path=""))
    cut: CutSpec = field(default_factory=CutSpec)
    gates: GateThresholds = field(default_factory=GateThresholds)
    layer_alphas: dict[str, float] = field(default_factory=dict)
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def recipe_sha256(self) -> str:
        raw = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def save(self, path: str | Path) -> str:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_dict()
        payload["recipe_sha256"] = self.recipe_sha256()
        p.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        return payload["recipe_sha256"]

    @classmethod
    def load(cls, path: str | Path) -> NamtarRecipe:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        t = TargetSpec(**raw.get("target", {}))
        c = CutSpec(**raw.get("cut", {}))
        g = GateThresholds(**raw.get("gates", {}))
        return cls(
            schema=raw.get("schema", "namtar.recipe.v1"),
            name=raw.get("name", "loaded_cut"),
            seed=int(raw.get("seed", 20270101)),
            target=t,
            cut=c,
            gates=g,
            layer_alphas=dict(raw.get("layer_alphas", {})),
            notes=str(raw.get("notes", "")),
        )
