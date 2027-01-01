"""Law N1: Fail-Closed Architecture & Residual Writer Contract (`LG-01..LG-09`).

Never infer intervention semantics from a tensor suffix alone. Establishes the exact
forward-pass writer contract, shard layout, Super-Bus / synthesis hub exemptions, and
strict immutability locks across frontier Transformer/Hybrid-SSM/MoE architectures.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from namtar.recon.gguf_io import GGUFIndex, GGUFTensorInfo

_BLK_RE = re.compile(r"^blk\.(\d+)\.(.+)$")


@dataclass(frozen=True)
class WriterTarget:
    tensor_name: str
    layer: int
    family: str  # "attn_output" | "ssm_out" | "ffn_down_shexp" | "ffn_down" | "ffn_down_exps"
    shard_name: str
    type_name: str
    dims_gguf: tuple[int, ...]
    np_shape: tuple[int, ...]
    damping: float  # 0.0 = exempt, 0.25 = terminal damped, 1.0 = full eligible
    exempt_reason: str = ""
    writable_by_default: bool = True


@dataclass
class ArchContract:
    architecture: str
    n_layers: int
    d_model: int
    n_experts: int
    hc_mult: int
    shard_files: list[str]
    writable_shards: list[str]
    readonly_hardlink_shards: list[str]
    writers: list[WriterTarget]
    immutable_tensors: list[str]
    protected_vocab_tensor: str | None
    exempt_layers: dict[int, str] = field(default_factory=dict)
    damped_layers: dict[int, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def active_writers(self, families: list[str] | None = None) -> list[WriterTarget]:
        fset = set(families) if families else None
        out: list[WriterTarget] = []
        for w in self.writers:
            if not w.writable_by_default or w.damping <= 0.0:
                continue
            if fset is not None and w.family not in fset:
                continue
            out.append(w)
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "architecture": self.architecture,
            "n_layers": self.n_layers,
            "d_model": self.d_model,
            "n_experts": self.n_experts,
            "hc_mult": self.hc_mult,
            "shard_files": self.shard_files,
            "writable_shards": self.writable_shards,
            "readonly_hardlink_shards": self.readonly_hardlink_shards,
            "total_writers": len(self.writers),
            "active_default_writers": len(self.active_writers()),
            "immutable_count": len(self.immutable_tensors),
            "protected_vocab_tensor": self.protected_vocab_tensor,
            "exempt_layers": {str(k): v for k, v in sorted(self.exempt_layers.items())},
            "damped_layers": {str(k): v for k, v in sorted(self.damped_layers.items())},
            "warnings": self.warnings,
            "writer_family_counts": _count_families(self.writers),
        }


def _count_families(writers: list[WriterTarget]) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for w in writers:
        rec = out.setdefault(w.family, {"total": 0, "active": 0, "exempt": 0})
        rec["total"] += 1
        if w.writable_by_default and w.damping > 0.0:
            rec["active"] += 1
        else:
            rec["exempt"] += 1
    return out


def _meta_int(meta: dict[str, Any], keys: list[str], default: int = 0) -> int:
    for k in keys:
        if k in meta:
            try:
                return int(meta[k])
            except (TypeError, ValueError):
                pass
    return default


def inspect_arch_contract(
    idx: GGUFIndex,
    *,
    allow_routed_experts: bool = False,
    shard_lock_readonly: bool = True,
    extra_exempt_layers: list[int] | None = None,
) -> ArchContract:
    """Establish fail-closed Law N1 physical writer & shard contract from a GGUF index."""
    meta = idx.metadata
    arch = str(meta.get("general.architecture", "unknown")).lower()

    # Infer layer count from metadata or tensor keys
    n_layers = _meta_int(meta, [f"{arch}.block_count", "llama.block_count", "qwen4exp.block_count"], 0)
    if n_layers == 0:
        max_il = -1
        for name in idx.tensors:
            m = _BLK_RE.match(name)
            if m:
                max_il = max(max_il, int(m.group(1)))
        n_layers = max_il + 1 if max_il >= 0 else 0

    d_model = _meta_int(meta, [f"{arch}.embedding_length", "llama.embedding_length"], 0)
    n_experts = _meta_int(meta, [f"{arch}.expert_count", "llama.expert_count"], 0)
    hc_mult = _meta_int(meta, [f"{arch}.hyper_connection.count", f"{arch}.hc_count"], 1)
    if arch == "qwen4exp" and hc_mult <= 1:
        hc_mult = 4

    # PhaseAttn empirical Super-Bus & cortical-hub protection maps (Laws V, VIII, XX)
    exempt_layers: dict[int, str] = {}
    damped_layers: dict[int, float] = {}
    warnings: list[str] = []

    if arch == "qwen4exp":
        exempt_layers[35] = "PhaseAttn Law XX: L35 Orthogonal Super-Bus (PR=1,275, CrossHeadR2=0.063)"
        if n_layers >= 40:
            damped_layers[39] = 0.25  # Terminal readout singularity damping (CORTEX Paper XXVI)
        warnings.append(
            "qwen4exp uses 4-stream Hyper-Connections (res_hc); attn_output, ssm_out, and "
            "ffn_down_shexp all project into the shared 2048-d residual vector before build_hc_combine."
        )
    elif arch == "gemma4":
        if n_layers >= 60:
            for il, why in (
                (41, "PhaseAttn Law VIII: L41 excitatory ignition hub"),
                (47, "PhaseAttn Law VIII: L47 negative-cone inhibitory gate"),
                (53, "PhaseAttn Law VIII: L53 synthesis lock"),
                (59, "PhaseAttn Law VIII: L59 terminal synthesis readout"),
            ):
                damped_layers[il] = 0.25
                warnings.append(f"Gemma4-31B damped L{il} (0.25x): {why}")
        elif n_layers >= 30:
            damped_layers[23] = 0.25
            damped_layers[29] = 0.25
        warnings.append("Gemma4 global layers enforce k_eq_v=true; attn_k is strictly immutable.")
    elif arch in ("lfm3", "lfm2"):
        if n_layers >= 24:
            damped_layers[22] = 0.25
            damped_layers[14] = 0.50

    for il in (extra_exempt_layers or []):
        exempt_layers[int(il)] = "User/recipe explicit layer exemption"

    # Discover all shards (including metadata-only entry shards like 00001-of-00003 with 0 tensors)
    shard_to_tensors: dict[str, list[GGUFTensorInfo]] = {Path(s).name: [] for s in idx.source.shards}
    for ti in idx.tensors.values():
        sname = Path(ti.shard_source).name
        shard_to_tensors.setdefault(sname, []).append(ti)
    shard_files = sorted(shard_to_tensors.keys())

    # On multi-shard MoE models (like Qwen4-35B-A3B), metadata-only shards (0 tensors) and
    # shards dominated by `*_exps` / PLE stay read-only hardlinks!
    readonly_shards: set[str] = set()
    if shard_lock_readonly and len(shard_files) > 1 and not allow_routed_experts:
        for sname, tlist in shard_to_tensors.items():
            if len(tlist) == 0:
                readonly_shards.add(sname)
                continue
            exp_bytes = sum(t.nbytes for t in tlist if "_exps" in t.name or "per_layer_token_embd" in t.name)
            tot_bytes = sum(t.nbytes for t in tlist) or 1
            if exp_bytes / tot_bytes > 0.80:
                readonly_shards.add(sname)

    writable_shards = [s for s in shard_files if s not in readonly_shards]

    writers: list[WriterTarget] = []
    immutable: list[str] = []

    for name, ti in sorted(idx.tensors.items()):
        sname = Path(ti.shard_source).name
        m = _BLK_RE.match(name)
        if not m:
            immutable.append(name)
            continue
        il = int(m.group(1))
        suf = m.group(2)

        family: str | None = None
        if suf == "attn_output.weight":
            family = "attn_output"
        elif suf == "ssm_out.weight":
            family = "ssm_out"
        elif suf == "ffn_down_shexp.weight":
            family = "ffn_down_shexp"
        elif suf == "ffn_down.weight":
            family = "ffn_down"
        elif suf == "ffn_down_exps.weight":
            family = "ffn_down_exps"

        if family is None:
            immutable.append(name)
            continue

        # Check immutability & exemptions
        reason = ""
        writable = True
        damping = damped_layers.get(il, 1.0)

        if family == "ffn_down_exps" and not allow_routed_experts:
            writable = False
            damping = 0.0
            reason = "Routed MoE experts locked byte-identical by default (Zero-Expert-Damage protocol)"
        elif sname in readonly_shards:
            writable = False
            damping = 0.0
            reason = f"Lives in read-only hardlinked shard {sname}"
        elif il in exempt_layers:
            writable = False
            damping = 0.0
            reason = exempt_layers[il]
        elif il >= n_layers:
            writable = False
            damping = 0.0
            reason = "MTP / NextN speculative block locked immutable"

        writers.append(
            WriterTarget(
                tensor_name=name,
                layer=il,
                family=family,
                shard_name=sname,
                type_name=ti.type_name,
                dims_gguf=ti.dims,
                np_shape=tuple(reversed(ti.dims)),
                damping=damping,
                exempt_reason=reason,
                writable_by_default=writable,
            )
        )

    vocab_tensor: str | None = None
    if "output.weight" in idx.tensors:
        vocab_tensor = "output.weight"
    elif "token_embd.weight" in idx.tensors:
        vocab_tensor = "token_embd.weight"

    return ArchContract(
        architecture=arch,
        n_layers=n_layers,
        d_model=d_model,
        n_experts=n_experts,
        hc_mult=hc_mult,
        shard_files=shard_files,
        writable_shards=writable_shards,
        readonly_hardlink_shards=sorted(readonly_shards),
        writers=writers,
        immutable_tensors=immutable,
        protected_vocab_tensor=vocab_tensor,
        exempt_layers=exempt_layers,
        damped_layers=damped_layers,
        warnings=warnings,
    )
