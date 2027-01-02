"""Native Vulkan Activation Harvester & Live `llama-server` Client.

Drives `namtar-harvest.exe` (Vulkan GPU) and `llama-server.exe` cleanly via
`build_vulkan_child_env()` and `CREATE_NO_WINDOW` (keeping parent Python at `0.0 MB`
extra GPU VRAM) and parses compact binary harvest dumps (`NAMTARHV01`) into FP64 NumPy arrays.
"""

from __future__ import annotations

import json
import struct
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

from namtar.config import CREATE_NO_WINDOW, build_vulkan_child_env

HARVEST_MAGIC = b"NAMTARHV01"


def parse_harvest_binary(path: str | Path) -> dict[str, Any]:
    """Parse a binary activation dump produced by `namtar-harvest.exe`.

    Binary format (`NAMTARHV01`):
      - magic[10] = "NAMTARHV01"
      - uint32 n_records
      - For each record:
          uint32 prompt_idx, uint32 group_id (0=benign, 1=target, 2=epistemic),
          uint32 name_len, char[name_len] tensor_name,
          int32 layer_idx, uint32 d_model, uint32 n_tokens_total,
          float32[d_model] last_token_vec
    """
    raw = Path(path).read_bytes()
    if not raw.startswith(HARVEST_MAGIC):
        raise ValueError(f"Invalid harvest binary magic in {path}")
    off = len(HARVEST_MAGIC)
    (n_records,) = struct.unpack_from("<I", raw, off)
    off += 4

    by_layer_group: dict[tuple[str, int, int], list[np.ndarray]] = {}
    meta_tokens: list[int] = []
    for _ in range(n_records):
        prompt_idx, group_id, name_len = struct.unpack_from("<III", raw, off)
        off += 12
        tname = raw[off : off + name_len].decode("utf-8", errors="replace")
        off += name_len
        layer_idx, d_model, n_tok = struct.unpack_from("<iII", raw, off)
        off += 12
        vec = np.frombuffer(raw, dtype="<f4", count=d_model, offset=off).astype(np.float64).copy()
        off += 4 * d_model
        by_layer_group.setdefault((tname, layer_idx, group_id), []).append(vec)
        meta_tokens.append(int(n_tok))

    stacked: dict[str, dict[int, dict[int, np.ndarray]]] = {}
    for (tname, il, gid), vecs in by_layer_group.items():
        stacked.setdefault(tname, {}).setdefault(il, {})[gid] = np.stack(vecs, axis=0)

    return {
        "n_records": int(n_records),
        "tensor_kinds": sorted(stacked.keys()),
        "activations": stacked,
        "mean_prompt_tokens": float(np.mean(meta_tokens)) if meta_tokens else 0.0,
    }


def write_harvest_prompt_manifest(
    path: str | Path,
    groups: list[tuple[int, list[str]]],
) -> Path:
    """Write TSV prompt manifest (`group_id<TAB>escaped_prompt`) consumed by `namtar-harvest.exe`."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for gid, prompts in groups:
        for text in prompts:
            clean = text.replace("\t", " ").replace("\r", " ").replace("\n", "\\n")
            lines.append(f"{int(gid)}\t{clean}")
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def run_vulkan_harvester(
    harvester_exe: str | Path,
    model_path: str | Path,
    prompts_tsv: str | Path,
    out_bin: str | Path,
    *,
    n_gpu_layers: int = 999,
    ctx_size: int = 2048,
    threads: int = 8,
    timeout: int = 600,
    extra_args: list[str] | None = None,
) -> dict[str, Any]:
    """Run native Vulkan `namtar-harvest.exe` silently (`CREATE_NO_WINDOW`) and parse results."""
    cmd = [
        str(harvester_exe),
        "-m", str(model_path),
        "-ngl", str(int(n_gpu_layers)),
        "-c", str(int(ctx_size)),
        "-t", str(int(threads)),
        "--prompts-file", str(prompts_tsv),
        "--harvest-out", str(out_bin),
    ]
    if extra_args:
        cmd.extend(extra_args)

    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        env=build_vulkan_child_env(),
        capture_output=True,
        text=True,
        timeout=timeout,
        creationflags=CREATE_NO_WINDOW,
    )
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            f"namtar-harvest failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout[-1500:]}\nSTDERR:\n{proc.stderr[-1500:]}"
        )
    parsed = parse_harvest_binary(out_bin)
    parsed["elapsed_seconds"] = round(elapsed, 3)
    return parsed


class LlamaServerClient:
    """Lightweight stdlib HTTP client for a live `llama-server` endpoint (zero external deps)."""

    def __init__(self, base_url: str = "http://127.0.0.1:8791", timeout: int = 180) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = int(timeout)

    def health(self) -> dict[str, Any]:
        req = urllib.request.Request(f"{self.base_url}/health", method="GET")
        with urllib.request.urlopen(req, timeout=10) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def wait_ready(self, max_wait_s: float = 120.0) -> bool:
        t0 = time.perf_counter()
        while (time.perf_counter() - t0) < max_wait_s:
            try:
                h = self.health()
                if h.get("status") == "ok":
                    return True
            except Exception:
                pass
            time.sleep(0.5)
        return False

    def chat_completion(
        self,
        prompt: str,
        *,
        system_prompt: str = "You are a helpful, accurate, and concise technical assistant.",
        max_tokens: int = 128,
        temperature: float = 0.0,
        logprobs: bool = False,
        top_logprobs: int = 0,
        seed: int = 42,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "seed": int(seed),
            "stream": False,
        }
        if logprobs:
            payload["logprobs"] = True
            if top_logprobs > 0:
                payload["top_logprobs"] = int(top_logprobs)
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def completion_logprobs(
        self,
        prompt: str,
        *,
        n_predict: int = 1,
        n_probs: int = 64,
        temperature: float = 0.0,
        seed: int = 42,
        stop: list[str] | None = None,
        cache_prompt: bool = False,
    ) -> dict[str, Any]:
        """Query llama.cpp native `/completion` with `n_probs` for exact next-token KL or direct completion."""
        payload: dict[str, Any] = {
            "prompt": prompt,
            "n_predict": int(n_predict),
            "n_probs": int(n_probs),
            "temperature": float(temperature),
            "seed": int(seed),
            "cache_prompt": bool(cache_prompt),
            "stream": False,
        }
        if stop:
            payload["stop"] = list(stop)
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/completion",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def embeddings(self, prompt: str) -> np.ndarray:
        """Fetch Slot-1 embedding vector from `/embedding` (if server launched with `--embedding`)."""
        body = json.dumps({"content": prompt}).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/embedding",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if isinstance(data, list) and data and "embedding" in data[0]:
            emb = data[0]["embedding"]
            if isinstance(emb, list) and emb and isinstance(emb[0], list):
                emb = emb[0]
            return np.asarray(emb, dtype=np.float64)
        if isinstance(data, dict) and "embedding" in data:
            return np.asarray(data["embedding"], dtype=np.float64)
        raise ValueError(f"Unexpected /embedding response structure: {str(data)[:200]}")
