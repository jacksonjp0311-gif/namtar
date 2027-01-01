"""Standalone Pure-NumPy GGUF v2/v3 Reader & 19-Type GGML Block Dequantizer.

Supports local single-file, local multi-shard (`*-00001-of-0000N.gguf`), and remote
HTTPS / Hugging Face HTTP Range streaming (`0.0 MB` GPU VRAM, zero PyTorch/gguf deps).
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import struct
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

GGUF_MAGIC = b"GGUF"
GGUF_DEFAULT_ALIGNMENT = 32

# (name, block_size, type_size_bytes)
GGML_TYPES: dict[int, tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
    34: ("TQ1_0", 256, 54),
    35: ("TQ2_0", 256, 66),
    39: ("MXFP4", 32, 17),
}

SUPPORTED_DEQUANT_TYPES: frozenset[int] = frozenset(
    {0, 1, 2, 3, 6, 7, 8, 9, 10, 11, 12, 13, 14, 20, 24, 25, 26, 30, 39}
)

_IQ4_NL_LUT = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=np.float32,
)

_MXFP4_E2M1_LUT = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)

_SCALAR_FMT: dict[int, tuple[str, int]] = {
    0: ("<B", 1),
    1: ("<b", 1),
    2: ("<H", 2),
    3: ("<h", 2),
    4: ("<I", 4),
    5: ("<i", 4),
    6: ("<f", 4),
    7: ("<?", 1),
    10: ("<Q", 8),
    11: ("<q", 8),
    12: ("<d", 8),
}

_SHARD_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)


def _http_range_get(url: str, byte_range: tuple[int, int] | None = None, timeout: int = 180) -> bytes:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Unsupported URL scheme: {parsed.scheme}")
    headers = {"User-Agent": "namtar/0.1.0"}
    if byte_range is not None:
        headers["Range"] = f"bytes={byte_range[0]}-{byte_range[1]}"
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    host = (parsed.hostname or "").lower()
    if hf_token and (host == "huggingface.co" or host.endswith(".huggingface.co") or host == "hf.co"):
        headers["Authorization"] = f"Bearer {hf_token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def ggml_type_info(type_id: int) -> tuple[str, int, int]:
    return GGML_TYPES.get(int(type_id), (f"UNKNOWN_{type_id}", 1, 1))


def ggml_tensor_nbytes(dims: tuple[int, ...], type_id: int) -> int:
    _, block_size, type_size = ggml_type_info(type_id)
    n_elems = int(math.prod(dims)) if dims else 0
    if n_elems == 0:
        return 0
    if block_size == 1:
        return n_elems * type_size
    if n_elems % block_size != 0:
        raise ValueError(f"Element count {n_elems} not divisible by block_size {block_size} (type={type_id})")
    return (n_elems // block_size) * type_size


def decode_bf16_bytes(raw: bytes, shape: tuple[int, ...]) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype="<u2")
    u32 = u16.astype(np.uint32) << np.uint32(16)
    return u32.view("<f4").reshape(shape).copy()


def _unpack_k4_scales_mins(scales_bytes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    q = scales_bytes.astype(np.uint16)
    sc = np.empty((q.shape[0], 8), dtype=np.float32)
    mn = np.empty((q.shape[0], 8), dtype=np.float32)
    sc[:, 0:4] = (q[:, 0:4] & 63).astype(np.float32)
    mn[:, 0:4] = (q[:, 4:8] & 63).astype(np.float32)
    sc[:, 4:8] = ((q[:, 8:12] & 0x0F) | ((q[:, 0:4] >> 6) << 4)).astype(np.float32)
    mn[:, 4:8] = ((q[:, 8:12] >> 4) | ((q[:, 4:8] >> 6) << 4)).astype(np.float32)
    return sc, mn


def dequantize_ggml_blocks(raw: bytes, dims_gguf: tuple[int, ...], type_id: int) -> np.ndarray:
    """Bit-exact vectorized NumPy dequantization of GGML tensor bytes into float32."""
    np_shape = tuple(int(d) for d in reversed(dims_gguf))
    n_elems = int(math.prod(np_shape))
    if n_elems == 0:
        return np.empty(np_shape, dtype=np.float32)

    tname, block_size, type_size = ggml_type_info(type_id)
    expected = ggml_tensor_nbytes(dims_gguf, type_id)
    if len(raw) < expected:
        raise ValueError(f"Short read for {tname}: got {len(raw)} bytes, need {expected}")
    buf = memoryview(raw)[:expected]

    if type_id == 0:
        return np.frombuffer(buf, dtype="<f4").reshape(np_shape).copy()
    if type_id == 1:
        return np.frombuffer(buf, dtype="<f2").astype(np.float32).reshape(np_shape)
    if type_id == 30:
        return decode_bf16_bytes(bytes(buf), np_shape)
    if type_id == 24:
        return np.frombuffer(buf, dtype="<i1").astype(np.float32).reshape(np_shape)
    if type_id == 25:
        return np.frombuffer(buf, dtype="<i2").astype(np.float32).reshape(np_shape)
    if type_id == 26:
        return np.frombuffer(buf, dtype="<i4").astype(np.float32).reshape(np_shape)

    n_blocks = n_elems // block_size
    b = np.frombuffer(buf, dtype=np.uint8).reshape(n_blocks, type_size)

    if type_id == 2:  # Q4_0
        d = b[:, 0:2].copy().view("<f2").astype(np.float32)
        qs = b[:, 2:18]
        return (np.concatenate([(qs & 0x0F).astype(np.int16) - 8, (qs >> 4).astype(np.int16) - 8], axis=1).astype(np.float32) * d).reshape(np_shape)
    if type_id == 3:  # Q4_1
        d = b[:, 0:2].copy().view("<f2").astype(np.float32)
        m = b[:, 2:4].copy().view("<f2").astype(np.float32)
        qs = b[:, 4:20]
        return (np.concatenate([(qs & 0x0F).astype(np.float32), (qs >> 4).astype(np.float32)], axis=1) * d + m).reshape(np_shape)
    if type_id == 6:  # Q5_0
        d = b[:, 0:2].copy().view("<f2").astype(np.float32)
        qh = b[:, 2:6].copy().view("<u4")
        qs = b[:, 6:22]
        xh0 = ((qh >> np.arange(16, dtype=np.uint32)[None, :]) & 1).astype(np.int16) << 4
        xh1 = ((qh >> np.arange(16, 32, dtype=np.uint32)[None, :]) & 1).astype(np.int16) << 4
        x0 = ((qs & 0x0F).astype(np.int16) | xh0) - 16
        x1 = ((qs >> 4).astype(np.int16) | xh1) - 16
        return (np.concatenate([x0, x1], axis=1).astype(np.float32) * d).reshape(np_shape)
    if type_id == 7:  # Q5_1
        d = b[:, 0:2].copy().view("<f2").astype(np.float32)
        m = b[:, 2:4].copy().view("<f2").astype(np.float32)
        qh = b[:, 4:8].copy().view("<u4")
        qs = b[:, 8:24]
        xh0 = ((qh >> np.arange(16, dtype=np.uint32)[None, :]) & 1).astype(np.int16) << 4
        xh1 = ((qh >> np.arange(16, 32, dtype=np.uint32)[None, :]) & 1).astype(np.int16) << 4
        x0 = (qs & 0x0F).astype(np.int16) | xh0
        x1 = (qs >> 4).astype(np.int16) | xh1
        return (np.concatenate([x0, x1], axis=1).astype(np.float32) * d + m).reshape(np_shape)
    if type_id == 8:  # Q8_0
        d = b[:, 0:2].copy().view("<f2").astype(np.float32)
        qs = b[:, 2:34].view(np.int8).astype(np.float32)
        return (qs * d).reshape(np_shape)
    if type_id == 9:  # Q8_1
        d = b[:, 0:2].copy().view("<f2").astype(np.float32)
        qs = b[:, 4:36].view(np.int8).astype(np.float32)
        return (qs * d).reshape(np_shape)
    if type_id == 20:  # IQ4_NL
        d = b[:, 0:2].copy().view("<f2").astype(np.float32)
        qs = b[:, 2:18]
        return (np.concatenate([_IQ4_NL_LUT[qs & 0x0F], _IQ4_NL_LUT[qs >> 4]], axis=1) * d).reshape(np_shape)
    if type_id == 39:  # MXFP4
        e = b[:, 0:1].astype(np.float32)
        sc = np.exp2(e - np.float32(127.0))
        qs = b[:, 1:17]
        return (np.concatenate([_MXFP4_E2M1_LUT[qs & 0x0F], _MXFP4_E2M1_LUT[qs >> 4]], axis=1) * sc).reshape(np_shape)
    if type_id == 10:  # Q2_K
        scales = b[:, 0:16]
        qs = b[:, 16:80]
        d = b[:, 80:82].copy().view("<f2").astype(np.float32)
        dmin = b[:, 82:84].copy().view("<f2").astype(np.float32)
        dl = d * (scales & 0x0F).astype(np.float32)
        ml = dmin * (scales >> 4).astype(np.float32)
        out = np.empty((n_blocks, 256), dtype=np.float32)
        is_idx = 0
        for half in range(2):
            q = qs[:, half * 32 : (half + 1) * 32]
            base = half * 128
            for step, shift in enumerate((0, 2, 4, 6)):
                y_off = base + step * 32
                out[:, y_off : y_off + 16] = dl[:, is_idx : is_idx + 1] * ((q[:, 0:16] >> shift) & 3).astype(np.float32) - ml[:, is_idx : is_idx + 1]
                is_idx += 1
                out[:, y_off + 16 : y_off + 32] = dl[:, is_idx : is_idx + 1] * ((q[:, 16:32] >> shift) & 3).astype(np.float32) - ml[:, is_idx : is_idx + 1]
                is_idx += 1
        return out.reshape(np_shape)
    if type_id == 11:  # Q3_K
        hmask = b[:, 0:32]
        qs = b[:, 32:96]
        sc_raw = b[:, 96:108].copy().view("<u4")
        d = b[:, 108:110].copy().view("<f2").astype(np.float32)
        km1, km2 = np.uint32(0x03030303), np.uint32(0x0F0F0F0F)
        a0, a1, tmp = sc_raw[:, 0], sc_raw[:, 1], sc_raw[:, 2]
        aux = np.empty((n_blocks, 4), dtype=np.uint32)
        aux[:, 0] = (a0 & km2) | (((tmp >> 0) & km1) << 4)
        aux[:, 1] = (a1 & km2) | (((tmp >> 2) & km1) << 4)
        aux[:, 2] = ((a0 >> 4) & km2) | (((tmp >> 4) & km1) << 4)
        aux[:, 3] = ((a1 >> 4) & km2) | (((tmp >> 6) & km1) << 4)
        dl = d * (aux.view(np.uint8).astype(np.int16) - 32).astype(np.float32)
        out = np.empty((n_blocks, 256), dtype=np.float32)
        is_idx = 0
        m_bit = 1
        for half in range(2):
            q = qs[:, half * 32 : (half + 1) * 32]
            base = half * 128
            for step, shift in enumerate((0, 2, 4, 6)):
                y_off = base + step * 32
                q_lo = ((q[:, 0:16] >> shift) & 3).astype(np.int16) - np.where((hmask[:, 0:16] & m_bit) != 0, 0, 4)
                out[:, y_off : y_off + 16] = dl[:, is_idx : is_idx + 1] * q_lo.astype(np.float32)
                is_idx += 1
                q_hi = ((q[:, 16:32] >> shift) & 3).astype(np.int16) - np.where((hmask[:, 16:32] & m_bit) != 0, 0, 4)
                out[:, y_off + 16 : y_off + 32] = dl[:, is_idx : is_idx + 1] * q_hi.astype(np.float32)
                is_idx += 1
                m_bit <<= 1
        return out.reshape(np_shape)
    if type_id == 12:  # Q4_K
        d = b[:, 0:2].copy().view("<f2").astype(np.float32)
        dmin = b[:, 2:4].copy().view("<f2").astype(np.float32)
        sc, mn = _unpack_k4_scales_mins(b[:, 4:16])
        qs = b[:, 16:144]
        out = np.empty((n_blocks, 256), dtype=np.float32)
        for g in range(4):
            q = qs[:, g * 32 : (g + 1) * 32]
            out[:, g * 64 : g * 64 + 32] = d * sc[:, 2 * g : 2 * g + 1] * (q & 0x0F).astype(np.float32) - dmin * mn[:, 2 * g : 2 * g + 1]
            out[:, g * 64 + 32 : (g + 1) * 64] = d * sc[:, 2 * g + 1 : 2 * g + 2] * (q >> 4).astype(np.float32) - dmin * mn[:, 2 * g + 1 : 2 * g + 2]
        return out.reshape(np_shape)
    if type_id == 13:  # Q5_K
        d = b[:, 0:2].copy().view("<f2").astype(np.float32)
        dmin = b[:, 2:4].copy().view("<f2").astype(np.float32)
        sc, mn = _unpack_k4_scales_mins(b[:, 4:16])
        qh = b[:, 16:48]
        qs = b[:, 48:176]
        out = np.empty((n_blocks, 256), dtype=np.float32)
        for g in range(4):
            q = qs[:, g * 32 : (g + 1) * 32]
            q1 = (q & 0x0F).astype(np.float32) + np.where((qh & (1 << (2 * g))) != 0, 16.0, 0.0).astype(np.float32)
            q2 = (q >> 4).astype(np.float32) + np.where((qh & (1 << (2 * g + 1))) != 0, 16.0, 0.0).astype(np.float32)
            out[:, g * 64 : g * 64 + 32] = d * sc[:, 2 * g : 2 * g + 1] * q1 - dmin * mn[:, 2 * g : 2 * g + 1]
            out[:, g * 64 + 32 : (g + 1) * 64] = d * sc[:, 2 * g + 1 : 2 * g + 2] * q2 - dmin * mn[:, 2 * g + 1 : 2 * g + 2]
        return out.reshape(np_shape)
    if type_id == 14:  # Q6_K
        ql = b[:, 0:128]
        qh = b[:, 128:192]
        sc = b[:, 192:208].view(np.int8).astype(np.float32)
        d = b[:, 208:210].copy().view("<f2").astype(np.float32)
        out = np.empty((n_blocks, 256), dtype=np.float32)
        is_l = np.arange(32) // 16
        for half in range(2):
            ql_h = ql[:, half * 64 : (half + 1) * 64]
            qh_h = qh[:, half * 32 : (half + 1) * 32]
            sc_h = sc[:, half * 8 : (half + 1) * 8]
            base = half * 128
            q1 = ((ql_h[:, 0:32] & 0x0F) | (((qh_h >> 0) & 3) << 4)).astype(np.int16) - 32
            q2 = ((ql_h[:, 32:64] & 0x0F) | (((qh_h >> 2) & 3) << 4)).astype(np.int16) - 32
            q3 = ((ql_h[:, 0:32] >> 4) | (((qh_h >> 4) & 3) << 4)).astype(np.int16) - 32
            q4 = ((ql_h[:, 32:64] >> 4) | (((qh_h >> 6) & 3) << 4)).astype(np.int16) - 32
            out[:, base + 0 : base + 32] = d * sc_h[:, is_l + 0] * q1.astype(np.float32)
            out[:, base + 32 : base + 64] = d * sc_h[:, is_l + 2] * q2.astype(np.float32)
            out[:, base + 64 : base + 96] = d * sc_h[:, is_l + 4] * q3.astype(np.float32)
            out[:, base + 96 : base + 128] = d * sc_h[:, is_l + 6] * q4.astype(np.float32)
        return out.reshape(np_shape)

    raise NotImplementedError(f"GGML dequantizer not implemented for type {type_id} ({tname})")


class _ByteReader:
    def __init__(self, *, local_path: Path | None = None, url: str | None = None, chunk_bytes: int = 2 * 1024 * 1024):
        self.local_path = local_path
        self.url = url
        self.chunk_bytes = int(chunk_bytes)
        self._buf = bytearray()
        self._file = local_path.open("rb") if local_path is not None else None
        self.pos = 0
        self.http_bytes_fetched = 0

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None

    def _ensure(self, end_pos: int) -> None:
        if end_pos <= len(self._buf):
            return
        if self._file is not None:
            self._file.seek(len(self._buf))
            chunk = self._file.read(max(end_pos - len(self._buf), self.chunk_bytes))
            self._buf.extend(chunk)
        elif self.url is not None:
            start = len(self._buf)
            fetch_len = max(end_pos - start, 8 * 1024 * 1024 if start >= 4 * 1024 * 1024 else self.chunk_bytes)
            raw = _http_range_get(self.url, (start, start + fetch_len - 1), timeout=180)
            self.http_bytes_fetched += len(raw)
            self._buf.extend(raw)
        if end_pos > len(self._buf):
            raise EOFError(f"Unexpected EOF reading GGUF at byte {end_pos}")

    def read(self, n: int) -> bytes:
        end = self.pos + n
        self._ensure(end)
        out = bytes(self._buf[self.pos : end])
        self.pos = end
        return out

    def skip(self, n: int) -> None:
        end = self.pos + n
        self._ensure(end)
        self.pos = end


@dataclass
class GGUFTensorInfo:
    name: str
    dims: tuple[int, ...]
    np_shape: tuple[int, ...]
    type_id: int
    type_name: str
    offset: int
    nbytes: int
    n_elements: int
    shard_index: int = 0
    shard_source: str = ""
    data_start: int = 0

    @property
    def absolute_offset(self) -> int:
        return self.data_start + self.offset


@dataclass
class GGUFSourceSpec:
    label: str
    is_remote: bool
    shards: list[str]
    repo: str = ""
    rev: str = "main"
    filename: str = ""


@dataclass
class GGUFIndex:
    source: GGUFSourceSpec
    version: int
    alignment: int
    metadata: dict[str, Any]
    tensors: dict[str, GGUFTensorInfo]
    vocab_tokens: list[str] = field(default_factory=list)
    parse_seconds: float = 0.0
    header_bytes_fetched: int = 0

    def read_tensor_raw(self, name: str, max_bytes: int | None = None) -> bytes:
        info = self.tensors[name]
        nbytes = min(info.nbytes, int(max_bytes)) if max_bytes is not None else info.nbytes
        if self.source.is_remote:
            return _http_range_get(info.shard_source, (info.absolute_offset, info.absolute_offset + nbytes - 1), timeout=240)
        with Path(info.shard_source).open("rb") as f:
            f.seek(info.absolute_offset)
            return f.read(nbytes)

    def decode_tensor(self, name: str) -> tuple[np.ndarray, dict[str, Any]]:
        info = self.tensors[name]
        raw = self.read_tensor_raw(name)
        w = dequantize_ggml_blocks(raw, info.dims, info.type_id)
        meta = {
            "tensor": name,
            "ggml_type": info.type_name,
            "ggml_type_id": info.type_id,
            "shape": list(info.np_shape),
            "raw_bytes": len(raw),
            "raw_sha256": hashlib.sha256(raw).hexdigest(),
            "shard": Path(info.shard_source).name if not self.source.is_remote else info.shard_source.rsplit("/", 1)[-1],
            "absolute_offset": info.absolute_offset,
        }
        return w, meta

    def decode_rows(self, name: str, row_indices: list[int]) -> np.ndarray:
        """Stream and decode ONLY selected rows of a 2D GGUF tensor (fast `Q_prot` extraction!)."""
        info = self.tensors[name]
        if len(info.np_shape) != 2:
            raise ValueError(f"decode_rows requires 2D tensor, got {info.np_shape}")
        n_rows, n_cols = info.np_shape
        row_bytes = ggml_tensor_nbytes((n_cols,), info.type_id)
        out = np.empty((len(row_indices), n_cols), dtype=np.float32)
        if self.source.is_remote:
            for k, r in enumerate(row_indices):
                if r < 0 or r >= n_rows:
                    raise IndexError(f"Row {r} out of range [0, {n_rows})")
                off = info.absolute_offset + r * row_bytes
                raw = _http_range_get(info.shard_source, (off, off + row_bytes - 1), timeout=120)
                out[k] = dequantize_ggml_blocks(raw, (n_cols,), info.type_id)
        else:
            with Path(info.shard_source).open("rb") as f:
                for k, r in enumerate(row_indices):
                    if r < 0 or r >= n_rows:
                        raise IndexError(f"Row {r} out of range [0, {n_rows})")
                    f.seek(info.absolute_offset + r * row_bytes)
                    raw = f.read(row_bytes)
                    out[k] = dequantize_ggml_blocks(raw, (n_cols,), info.type_id)
        return out


def _parse_single_gguf_shard(
    source_path_or_url: str,
    *,
    is_remote: bool,
    shard_index: int = 0,
    load_vocab: bool = False,
) -> tuple[int, int, dict[str, Any], dict[str, GGUFTensorInfo], list[str], int]:
    reader = _ByteReader(
        local_path=None if is_remote else Path(source_path_or_url),
        url=source_path_or_url if is_remote else None,
    )
    try:
        magic, version, n_tensors, n_kv = struct.unpack("<4sIQQ", reader.read(24))
        if magic != GGUF_MAGIC:
            raise ValueError(f"Not a GGUF file: {source_path_or_url}")
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {version}")

        def _rstr() -> str:
            n = struct.unpack("<Q", reader.read(8))[0]
            return reader.read(n).decode("utf-8", errors="replace")

        def _skip_str() -> None:
            n = struct.unpack("<Q", reader.read(8))[0]
            reader.skip(n)

        def _rval(vtype: int, key_name: str = "") -> Any:
            if vtype in _SCALAR_FMT:
                fmt, sz = _SCALAR_FMT[vtype]
                return struct.unpack(fmt, reader.read(sz))[0]
            if vtype == 8:
                return _rstr()
            if vtype == 9:
                etype, count = struct.unpack("<IQ", reader.read(12))
                if load_vocab and key_name == "tokenizer.ggml.tokens" and etype == 8:
                    return [_rstr() for _ in range(count)]
                if count <= 32 and etype in _SCALAR_FMT:
                    fmt, sz = _SCALAR_FMT[etype]
                    return list(struct.unpack(f"<{count}{fmt[1:]}", reader.read(count * sz)))
                if count <= 16 and etype == 8:
                    return [_rstr() for _ in range(count)]
                if etype in _SCALAR_FMT:
                    _, sz = _SCALAR_FMT[etype]
                    reader.skip(count * sz)
                elif etype == 8:
                    for _ in range(count):
                        _skip_str()
                else:
                    for _ in range(count):
                        _rval(etype)
                return {"__array_len__": int(count), "__elem_type__": int(etype)}
            raise ValueError(f"Unknown GGUF value type {vtype} for {key_name!r}")

        meta: dict[str, Any] = {}
        vocab_tokens: list[str] = []
        for _ in range(n_kv):
            k = _rstr()
            vtype = struct.unpack("<I", reader.read(4))[0]
            val = _rval(vtype, key_name=k)
            if k == "tokenizer.ggml.tokens":
                if isinstance(val, list):
                    vocab_tokens = val
                    meta["tokenizer.ggml.tokens.__len__"] = len(val)
                elif isinstance(val, dict):
                    meta["tokenizer.ggml.tokens.__len__"] = val.get("__array_len__", 0)
            else:
                if isinstance(val, dict) and "__array_len__" in val:
                    meta[f"{k}.__len__"] = val["__array_len__"]
                else:
                    meta[k] = val

        alignment = int(meta.get("general.alignment", GGUF_DEFAULT_ALIGNMENT) or GGUF_DEFAULT_ALIGNMENT)
        raw_tensors: list[tuple[str, tuple[int, ...], int, int]] = []
        for _ in range(n_tensors):
            tname = _rstr()
            n_dims = struct.unpack("<I", reader.read(4))[0]
            dims = struct.unpack(f"<{n_dims}Q", reader.read(8 * n_dims))
            type_id, offset = struct.unpack("<IQ", reader.read(12))
            raw_tensors.append((tname, tuple(int(d) for d in dims), int(type_id), int(offset)))

        pad = (alignment - (reader.pos % alignment)) % alignment
        data_start = reader.pos + pad

        tensors: dict[str, GGUFTensorInfo] = {}
        for tname, dims, type_id, offset in raw_tensors:
            type_name, _, _ = ggml_type_info(type_id)
            n_elems = int(math.prod(dims)) if dims else 0
            nbytes = ggml_tensor_nbytes(dims, type_id)
            tensors[tname] = GGUFTensorInfo(
                name=tname,
                dims=dims,
                np_shape=tuple(reversed(dims)),
                type_id=type_id,
                type_name=type_name,
                offset=offset,
                nbytes=nbytes,
                n_elements=n_elems,
                shard_index=shard_index,
                shard_source=source_path_or_url,
                data_start=data_start,
            )
        return version, alignment, meta, tensors, vocab_tokens, reader.http_bytes_fetched
    finally:
        reader.close()


def resolve_gguf_source(spec: str, *, rev: str = "main", gguf_file: str = "") -> GGUFSourceSpec:
    s = spec.strip()
    if s.startswith(("http://", "https://")):
        return GGUFSourceSpec(label=s, is_remote=True, shards=[s])
    p = Path(s)
    if p.exists():
        if p.is_dir():
            files = sorted(str(x) for x in p.glob("*.gguf"))
            if not files:
                raise FileNotFoundError(f"No .gguf files in {p}")
            return GGUFSourceSpec(label=str(p), is_remote=False, shards=files)
        m = _SHARD_RE.match(p.name)
        if m:
            prefix, _, total_s = m.group(1), m.group(2), m.group(3)
            total = int(total_s)
            siblings = [p.parent / f"{prefix}-{i:05d}-of-{total:05d}.gguf" for i in range(1, total + 1)]
            if all(x.exists() for x in siblings):
                return GGUFSourceSpec(label=str(p), is_remote=False, shards=[str(x) for x in siblings])
        return GGUFSourceSpec(label=str(p), is_remote=False, shards=[str(p)])

    repo = s
    fname = gguf_file.strip()
    if ":" in s and not re.match(r"^[A-Za-z]:[\\/]", s):
        repo, fname = s.split(":", 1)
    if not fname:
        raise ValueError(f"Remote GGUF spec '{spec}' requires ':filename.gguf' or gguf_file=")
    m = _SHARD_RE.match(fname)
    if m:
        prefix, _, total_s = m.group(1), m.group(2), m.group(3)
        total = int(total_s)
        urls = [f"https://huggingface.co/{repo}/resolve/{rev}/{prefix}-{i:05d}-of-{total:05d}.gguf" for i in range(1, total + 1)]
    else:
        urls = [f"https://huggingface.co/{repo}/resolve/{rev}/{fname}"]
    return GGUFSourceSpec(label=f"{repo}@{rev}:{fname}", is_remote=True, shards=urls, repo=repo, rev=rev, filename=fname)


def open_gguf_index(spec: str, *, rev: str = "main", gguf_file: str = "", load_vocab: bool = False) -> GGUFIndex:
    t0 = time.perf_counter()
    resolved = resolve_gguf_source(spec, rev=rev, gguf_file=gguf_file)
    all_tensors: dict[str, GGUFTensorInfo] = {}
    merged_meta: dict[str, Any] = {}
    vocab: list[str] = []
    version = 3
    alignment = GGUF_DEFAULT_ALIGNMENT
    total_hdr_bytes = 0
    for idx, sh in enumerate(resolved.shards):
        v, align, meta, tensors, vtoks, hdr_b = _parse_single_gguf_shard(
            sh, is_remote=resolved.is_remote, shard_index=idx, load_vocab=(load_vocab and idx == 0)
        )
        if idx == 0:
            version, alignment, merged_meta, vocab = v, align, meta, vtoks
        all_tensors.update(tensors)
        total_hdr_bytes += hdr_b
    return GGUFIndex(
        source=resolved,
        version=version,
        alignment=alignment,
        metadata=merged_meta,
        tensors=all_tensors,
        vocab_tokens=vocab,
        parse_seconds=time.perf_counter() - t0,
        header_bytes_fetched=total_hdr_bytes,
    )
