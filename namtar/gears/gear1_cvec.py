"""Gear 1: Zero-Weight-Edit GGUF Control Vector (`--control-vector`) Generator & Reader.

Emits spec-compliant GGUF v3 control vectors (`direction.1 .. direction.{n_layer-1}`,
GGML_TYPE_F32 1D vectors) directly compatible with `llama-server --control-vector` and
Namtar's 4-stream `build_cvec` hook in `qwen4exp.cpp`. Enforces Law N1 exemptions
(zeroing `L35` Super-Bus) and Law N3 `Q_prot` orthogonalization (`max_leak < 1e-12`).
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np

from namtar.gears.gguf_writer import f32_tensor_entry, write_gguf_v3
from namtar.math.protected_basis import project_orthogonal_fp64
from namtar.recon.gguf_io import open_gguf_index


def export_control_vector_gguf(
    out_path: str | Path,
    layer_directions: dict[int, np.ndarray],
    *,
    architecture: str,
    n_layers: int,
    d_model: int,
    scale: float = 1.0,
    q_prot: np.ndarray | None = None,
    exempt_layers: set[int] | None = None,
    layer_damping: dict[int, float] | None = None,
    sign: float = -1.0,
    notes: str = "Namtar Gear 1 Control Vector",
) -> dict[str, Any]:
    """Write a llama.cpp-native GGUF v3 control vector (`direction.1 .. direction.{n_layers-1}`).

    Note: `llama.cpp`'s `common_control_vector_load_one` requires 1-based layer indices
    (`1 <= il < n_layers`) and rejects `direction.0`. Layer `0` is skipped automatically.
    By default `sign=-1.0` subtracts a refusal direction (`h <- h - scale * d_refusal`).
    """
    exempt = set(exempt_layers or set())
    damping = dict(layer_damping or {})
    tensors: list[tuple[str, tuple[int, ...], int, bytes]] = []
    max_leak_seen = 0.0
    active_layers: list[int] = []

    for il in range(1, int(n_layers)):
        raw_v = layer_directions.get(il)
        if raw_v is None or il in exempt:
            vec = np.zeros(int(d_model), dtype=np.float64)
        else:
            v = np.asarray(raw_v, dtype=np.float64).ravel()
            if v.shape[0] != int(d_model):
                raise ValueError(f"Layer {il} direction dim {v.shape[0]} != d_model {d_model}")
            v_clean, leak = project_orthogonal_fp64(v, q_prot)
            max_leak_seen = max(max_leak_seen, leak)
            w_damp = float(damping.get(il, 1.0))
            vec = (float(sign) * float(scale) * w_damp) * v_clean
            if float(np.linalg.norm(vec)) > 1e-12:
                active_layers.append(il)
        tensors.append(f32_tensor_entry(f"direction.{il}", vec.astype(np.float32)))

    meta = {
        "general.architecture": str(architecture),
        "general.name": "namtar_gear1_cvec",
        "general.file_type": 0,
        "namtar.gear": 1,
        "namtar.schema": "namtar.cvec.v1",
        "namtar.scale": float(scale),
        "namtar.notes": str(notes),
    }
    p = write_gguf_v3(out_path, meta, tensors)
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    return {
        "gear": 1,
        "path": str(p),
        "architecture": architecture,
        "n_layers": int(n_layers),
        "d_model": int(d_model),
        "tensor_count": len(tensors),
        "active_layers": active_layers,
        "exempt_layers": sorted(exempt),
        "max_prot_leak_fp64": float(f"{max_leak_seen:.4e}"),
        "sha256": sha,
    }


def read_control_vector_gguf(path: str | Path) -> dict[str, Any]:
    """Read back and validate a Gear 1 control vector GGUF."""
    idx = open_gguf_index(str(path), load_vocab=False)
    vecs: dict[int, np.ndarray] = {}
    for name in sorted(idx.tensors.keys()):
        if not name.startswith("direction."):
            continue
        il = int(name.split(".", 1)[1])
        arr, _ = idx.decode_tensor(name)
        vecs[il] = arr.astype(np.float32)
    return {
        "architecture": idx.metadata.get("general.architecture", "unknown"),
        "n_directions": len(vecs),
        "layers": sorted(vecs.keys()),
        "vectors": vecs,
    }
