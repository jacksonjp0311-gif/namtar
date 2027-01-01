"""Minimal spec-compliant pure-Python GGUF v3 binary writer.

Used by Gear 1 (`--control-vector` `.gguf`), Gear 3 (`--lora` `.gguf`), and
hermetic CPU tests for end-to-end GGUF round-trip verification.
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any

import numpy as np

from namtar.recon.gguf_io import GGUF_DEFAULT_ALIGNMENT, GGUF_MAGIC

GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9


def _pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _pack_kv(key: str, val: Any) -> bytes:
    out = bytearray(_pack_str(key))
    if isinstance(val, bool):
        out += struct.pack("<I", GGUF_TYPE_BOOL)
        out += struct.pack("<?", val)
    elif isinstance(val, int):
        if val >= 0:
            out += struct.pack("<II", GGUF_TYPE_UINT32, val)
        else:
            out += struct.pack("<Ii", GGUF_TYPE_INT32, val)
    elif isinstance(val, float):
        out += struct.pack("<If", GGUF_TYPE_FLOAT32, val)
    elif isinstance(val, str):
        out += struct.pack("<I", GGUF_TYPE_STRING)
        out += _pack_str(val)
    elif isinstance(val, (list, tuple)):
        out += struct.pack("<I", GGUF_TYPE_ARRAY)
        if len(val) == 0 or isinstance(val[0], str):
            out += struct.pack("<IQ", GGUF_TYPE_STRING, len(val))
            for item in val:
                out += _pack_str(str(item))
        elif isinstance(val[0], int):
            out += struct.pack("<IQ", GGUF_TYPE_INT32, len(val))
            for item in val:
                out += struct.pack("<i", int(item))
        elif isinstance(val[0], float):
            out += struct.pack("<IQ", GGUF_TYPE_FLOAT32, len(val))
            for item in val:
                out += struct.pack("<f", float(item))
        else:
            raise TypeError(f"Unsupported GGUF array element type for {key}: {type(val[0])}")
    else:
        raise TypeError(f"Unsupported GGUF metadata type for {key}: {type(val)}")
    return bytes(out)


def write_gguf_v3(
    path: str | Path,
    metadata: dict[str, Any],
    tensors: list[tuple[str, tuple[int, ...], int, bytes]],
    *,
    alignment: int = GGUF_DEFAULT_ALIGNMENT,
) -> Path:
    """Write a valid GGUF v3 file.

    Each tensor tuple is `(name, dims_gguf, ggml_type_id, raw_bytes)`, where `dims_gguf`
    follows GGML/GGUF dimension order (innermost/contiguous dim first, i.e. reversed NumPy shape).
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(metadata)
    meta.setdefault("general.alignment", int(alignment))

    header = bytearray()
    header += GGUF_MAGIC
    header += struct.pack("<IQQ", 3, len(tensors), len(meta))
    for k, v in meta.items():
        header += _pack_kv(k, v)

    # Compute tensor data offsets aligned to `alignment`
    offsets: list[int] = []
    cur_off = 0
    for _name, _dims, _tid, raw in tensors:
        pad = (alignment - (cur_off % alignment)) % alignment
        cur_off += pad
        offsets.append(cur_off)
        cur_off += len(raw)

    for (name, dims, tid, _raw), off in zip(tensors, offsets):
        header += _pack_str(name)
        header += struct.pack("<I", len(dims))
        for d in dims:
            header += struct.pack("<Q", int(d))
        header += struct.pack("<IQ", int(tid), int(off))

    hdr_pad = (alignment - (len(header) % alignment)) % alignment
    header += b"\x00" * hdr_pad

    with p.open("wb") as f:
        f.write(header)
        written = 0
        for (_name, _dims, _tid, raw), off in zip(tensors, offsets):
            if off > written:
                f.write(b"\x00" * (off - written))
                written = off
            f.write(raw)
            written += len(raw)
    return p


def f32_tensor_entry(name: str, arr: np.ndarray) -> tuple[str, tuple[int, ...], int, bytes]:
    """Build a `(name, dims_gguf, GGML_TYPE_F32, raw_bytes)` tuple from a NumPy array."""
    a = np.ascontiguousarray(arr, dtype="<f4")
    dims_gguf = tuple(int(d) for d in reversed(a.shape))
    return name, dims_gguf, 0, a.tobytes()
