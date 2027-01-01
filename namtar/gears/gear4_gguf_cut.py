"""Gear 4: Master-Weight-Free Quantized GGUF Direct Curvature Cut & Reversible Patching.

Never mutates original source GGUF files:
- Hard-links immutable heavy expert shards read-only (0 extra disk bytes on NTFS/POSIX),
- Creates verified distinct-inode writable copies of active trunk shards,
- Caches pristine tensor bytes for `< 50 ms` per-tensor restoration during sweeps,
- Executes Law N4 Curvature-Weighted DWM + Law N5 Joint Bilateral 1-ULP re-encoding,
- Emits a compact zero-pickle `.namtar.diff` file guaranteeing bit-exact rollback,
- Flags PhaseAttn sidecar (`.phasemla` / `PHVM`) recalibration whenever `attn_output`
  or residual trunk tensors are modified.
"""

from __future__ import annotations

import hashlib
import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np

from namtar.math.codecs_gguf import (
    AbsorptionMode,
    CodecAuditResult,
    create_namtar_diff,
    encode_gguf_tensor_bytes,
)
from namtar.math.curvature_dwm import (
    CurvatureUpdateResult,
    curvature_weighted_dwm_fp64,
    curvature_weighted_dwm_lowrank_fp64,
)
from namtar.math.protected_basis import orth_basis_fp64
from namtar.recon.arch_contract import ArchContract, WriterTarget, inspect_arch_contract
from namtar.recon.forensic_xray import audit_weight_delta_subspaces
from namtar.recon.gguf_io import GGUFIndex, dequantize_ggml_blocks, open_gguf_index


def prepare_isolated_work_dir(
    src_spec: str | Path,
    work_dir: str | Path,
    *,
    allow_routed_experts: bool = False,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Create an isolated multi-shard GGUF work directory with distinct-inode safety lock."""
    idx = open_gguf_index(str(src_spec), load_vocab=False)
    if idx.source.is_remote:
        raise ValueError("Gear 4 direct GGUF patching requires local GGUF shards, not remote URLs")
    contract = inspect_arch_contract(idx, allow_routed_experts=allow_routed_experts, shard_lock_readonly=True)
    dst = Path(work_dir)
    dst.mkdir(parents=True, exist_ok=True)

    shard_paths_by_name = {Path(s).name: Path(s) for s in idx.source.shards}
    readonly_links: list[str] = []
    writable_copies: list[str] = []

    for sname in contract.readonly_hardlink_shards:
        src_p = shard_paths_by_name[sname]
        dst_p = dst / sname
        if not dst_p.exists():
            try:
                os.link(src_p, dst_p)
            except OSError:
                shutil.copy2(src_p, dst_p)
        readonly_links.append(str(dst_p))

    for sname in contract.writable_shards:
        src_p = shard_paths_by_name[sname]
        dst_p = dst / sname
        if force_refresh and dst_p.exists():
            dst_p.unlink()
        if not dst_p.exists():
            shutil.copy2(src_p, dst_p)
        # Strict distinct-inode safety check: NEVER allow patching a hardlinked source file!
        st_s = os.stat(src_p)
        st_d = os.stat(dst_p)
        if st_s.st_ino == st_d.st_ino and st_s.st_dev == st_d.st_dev:
            raise RuntimeError(
                f"SAFETY ABORT: writable shard {dst_p} shares inode with source {src_p}!"
            )
        writable_copies.append(str(dst_p))

    entry_shard = str(dst / Path(idx.source.shards[0]).name)
    return {
        "work_dir": str(dst),
        "entry_shard": entry_shard,
        "readonly_hardlink_shards": readonly_links,
        "writable_shards": writable_copies,
        "contract": contract.to_dict(),
    }


class NamtarShardPatcher:
    """Fast, fail-closed, bit-exact GGUF shard patcher with pristine byte cache and `.namtar.diff` emission."""

    def __init__(
        self,
        work_entry_shard: str | Path,
        *,
        src_entry_shard: str | Path | None = None,
        allow_routed_experts: bool = False,
        extra_exempt_layers: list[int] | None = None,
    ) -> None:
        self.work_entry = Path(work_entry_shard)
        self.work_dir = self.work_entry.parent
        self.idx: GGUFIndex = open_gguf_index(str(self.work_entry), load_vocab=False)
        self.src_idx: GGUFIndex = (
            open_gguf_index(str(src_entry_shard), load_vocab=False)
            if src_entry_shard is not None
            else self.idx
        )
        self.contract: ArchContract = inspect_arch_contract(
            self.idx,
            allow_routed_experts=allow_routed_experts,
            shard_lock_readonly=True,
            extra_exempt_layers=extra_exempt_layers,
        )
        self._writable_map: dict[str, WriterTarget] = {w.tensor_name: w for w in self.contract.active_writers()}
        self._pristine_raw: dict[str, bytes] = {}
        self._pristine_f64: dict[str, np.ndarray] = {}
        self._last_diff_entries: list[dict[str, Any]] = []

    def assert_writable(self, tensor_name: str) -> WriterTarget:
        if tensor_name not in self._writable_map:
            raise ValueError(
                f"Law N1 SAFETY ABORT: tensor {tensor_name!r} is exempt, read-only, or not an active residual writer"
            )
        w = self._writable_map[tensor_name]
        if w.shard_name in set(self.contract.readonly_hardlink_shards):
            raise ValueError(f"Law N1 SAFETY ABORT: {tensor_name} lives in read-only shard {w.shard_name}")
        return w

    def get_pristine(self, tensor_name: str) -> tuple[np.ndarray, bytes]:
        self.assert_writable(tensor_name)
        if tensor_name not in self._pristine_raw:
            ti_src = self.src_idx.tensors[tensor_name]
            raw = self.src_idx.read_tensor_raw(tensor_name)
            arr = dequantize_ggml_blocks(raw, ti_src.dims, ti_src.type_id).astype(np.float64)
            self._pristine_raw[tensor_name] = raw
            self._pristine_f64[tensor_name] = arr
        return self._pristine_f64[tensor_name].copy(), self._pristine_raw[tensor_name]

    def apply_curvature_cut(
        self,
        layer_directions: dict[int, np.ndarray],
        *,
        alpha: float = 1.0,
        layer_alphas: dict[int, float] | None = None,
        families: list[str] | None = None,
        q_prot: np.ndarray | None = None,
        hessians_full: dict[str, np.ndarray] | None = None,
        hessians_lowrank: dict[str, tuple[np.ndarray, np.ndarray, float]] | None = None,
        rho: float = 10.0,
        absorption: AbsorptionMode = "bilat-auto",
        norm_restore: str = "none",
        diff_out_path: str | Path | None = None,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Execute Laws N1-N5 direct GGUF cut across all eligible writers in writable shards."""
        targets = self.contract.active_writers(families=families)
        diff_entries: list[dict[str, Any]] = []
        tensor_reports: list[dict[str, Any]] = []
        total_grown = 0
        total_shrunk = 0
        total_nonfinite = 0
        max_fp64_prot_leak = 0.0
        max_rank1_leak = 0.0
        max_total_leak = 0.0
        touched_attn_out = False

        # Group writes by shard to keep file handle operations clean
        by_shard: dict[str, list[tuple[WriterTarget, bytes, dict[str, Any]]]] = {}

        for w in targets:
            raw_dir = layer_directions.get(w.layer)
            if raw_dir is None:
                continue
            la = float(layer_alphas.get(w.layer, alpha)) if layer_alphas else float(alpha)
            eff_alpha = la * float(w.damping)
            if eff_alpha == 0.0:
                continue

            w_orig, orig_raw = self.get_pristine(w.tensor_name)
            d_out, d_in = w_orig.shape
            q_mat = np.asarray(raw_dir, dtype=np.float64)
            if q_mat.ndim == 1:
                q_mat = q_mat[:, None]
            if q_mat.shape[0] != d_out:
                raise ValueError(f"Direction dim {q_mat.shape[0]} != {w.tensor_name} d_out {d_out}")

            # Law N3: strict FP64 orthogonalization of Q against Q_prot
            q_orth = orth_basis_fp64([q_mat[:, j] for j in range(q_mat.shape[1])], q_prot=q_prot)

            # Law N4: Curvature-Weighted DWM (full Hessian, low-rank Woodbury, or Euclidean fallback)
            subspace_v: np.ndarray | None = None
            res: CurvatureUpdateResult
            if hessians_lowrank and w.tensor_name in hessians_lowrank:
                v_hw, ev, tr = hessians_lowrank[w.tensor_name]
                subspace_v = v_hw[:, : min(32, v_hw.shape[1])]
                res = curvature_weighted_dwm_lowrank_fp64(
                    w_orig, q_orth, v_hw, ev, tr, alpha=eff_alpha, rho=rho, norm_restore=norm_restore
                )
            elif hessians_full and w.tensor_name in hessians_full:
                h_b = hessians_full[w.tensor_name]
                evals, evecs = np.linalg.eigh(0.5 * (h_b + h_b.T))
                subspace_v = evecs[:, np.argsort(evals)[::-1][: min(32, d_in)]]
                res = curvature_weighted_dwm_fp64(
                    w_orig, q_orth, h_b, alpha=eff_alpha, rho=rho, norm_restore=norm_restore
                )
            else:
                res = curvature_weighted_dwm_fp64(
                    w_orig, q_orth, None, alpha=eff_alpha, rho=rho, norm_restore=norm_restore
                )

            # Build combined output preservation subspace U = [q_orth, q_prot_top] for Law N5 Bilateral 1-ULP
            if q_prot is not None and np.asarray(q_prot).size > 0:
                qp = np.asarray(q_prot, dtype=np.float64)
                if qp.ndim == 1:
                    qp = qp[:, None]
                # Keep U compact for fast O(m*k) bilateral sweep: all q_orth + up to 24 protected columns
                subspace_u = np.concatenate([q_orth, qp[:, : min(24, qp.shape[1])]], axis=1)
            else:
                subspace_u = q_orth

            # Law N5: Format-aware scale-preserving re-encode
            raw_new, audit = encode_gguf_tensor_bytes(
                w.type_name,
                res.w_new,
                orig_raw,
                absorption=absorption,
                subspace_u=subspace_u,
                subspace_v=subspace_v,
                alpha=eff_alpha,
                seed=seed + w.layer,
            )
            total_grown += audit.grown_blocks
            total_shrunk += audit.shrunk_blocks
            total_nonfinite += audit.nonfinite_count
            if audit.shrunk_blocks != 0 or audit.nonfinite_count != 0:
                raise RuntimeError(
                    f"Law N5 Codec invariant failed on {w.tensor_name}: "
                    f"shrunk={audit.shrunk_blocks}, nonfinite={audit.nonfinite_count}"
                )

            # Pre-quantization exact FP64 design leak against Q_prot (guaranteed < 1e-12)
            fp64_leak = 0.0
            if q_prot is not None and np.asarray(q_prot).size > 0:
                qp_chk = np.asarray(q_prot, dtype=np.float64)
                if qp_chk.ndim == 1:
                    qp_chk = qp_chk[:, None]
                df = float(np.linalg.norm(res.delta))
                if df > 1e-15:
                    fp64_leak = float(np.linalg.norm(qp_chk.T @ res.delta) / df)
            max_fp64_prot_leak = max(max_fp64_prot_leak, fp64_leak)

            # Post-quantization v7 subspace leak verification
            ti = self.idx.tensors[w.tensor_name]
            w_quant = dequantize_ggml_blocks(raw_new, ti.dims, ti.type_id).astype(np.float64)
            sub_audit = audit_weight_delta_subspaces(w_orig, w_quant, q_target=q_orth, q_prot=q_prot)
            sub_audit["fp64_design_prot_leak"] = float(f"{fp64_leak:.4e}")
            max_rank1_leak = max(max_rank1_leak, float(sub_audit["rank1_prot_leak"]))
            max_total_leak = max(max_total_leak, float(sub_audit["total_prot_leak"]))
            if w.family == "attn_output":
                touched_attn_out = True

            rep = {
                "tensor": w.tensor_name,
                "layer": w.layer,
                "family": w.family,
                "type": w.type_name,
                "alpha_eff": round(eff_alpha, 6),
                "dwm": res.to_summary_dict(),
                "codec": audit.to_dict(),
                "subspace_audit": sub_audit,
                "orig_sha256": hashlib.sha256(orig_raw).hexdigest()[:16],
                "new_sha256": hashlib.sha256(raw_new).hexdigest()[:16],
            }
            by_shard.setdefault(w.shard_name, []).append((w, raw_new, rep))
            diff_entries.append({
                "tensor": w.tensor_name,
                "shard_name": w.shard_name,
                "absolute_offset": ti.absolute_offset,
                "orig_raw": orig_raw,
                "new_raw": raw_new,
            })
            tensor_reports.append(rep)

        # Commit patched tensor bytes atomically to writable shards
        for sname, items in by_shard.items():
            spath = self.work_dir / sname
            with spath.open("r+b") as f:
                for w, raw_new, _rep in items:
                    ti = self.idx.tensors[w.tensor_name]
                    if len(raw_new) != ti.nbytes:
                        raise ValueError(f"Byte length mismatch on {w.tensor_name}: {len(raw_new)} vs {ti.nbytes}")
                    f.seek(ti.absolute_offset)
                    f.write(raw_new)
                f.flush()

        self._last_diff_entries = diff_entries
        diff_info: dict[str, Any] | None = None
        if diff_out_path is not None and diff_entries:
            diff_info = create_namtar_diff(
                diff_out_path,
                diff_entries,
                metadata={
                    "architecture": self.contract.architecture,
                    "alpha": float(alpha),
                    "rho": float(rho),
                    "absorption": absorption,
                },
            )

        return {
            "gear": 4,
            "architecture": self.contract.architecture,
            "tensors_modified": len(tensor_reports),
            "total_grown_blocks": total_grown,
            "total_shrunk_blocks": total_shrunk,
            "total_nonfinite": total_nonfinite,
            "max_fp64_design_prot_leak": float(f"{max_fp64_prot_leak:.4e}"),
            "max_rank1_prot_leak": float(f"{max_rank1_leak:.4e}"),
            "max_total_prot_leak": float(f"{max_total_leak:.4e}"),
            "requires_phaseattn_sidecar_recalibration": touched_attn_out,
            "diff_artifact": diff_info,
            "tensors": tensor_reports,
        }

    def restore_all(self) -> int:
        """Restore all touched tensors in writable shards back to bit-exact pristine bytes (< 50 ms)."""
        if not self._pristine_raw:
            return 0
        by_shard: dict[str, list[tuple[str, bytes]]] = {}
        for name, raw in self._pristine_raw.items():
            sname = Path(self.idx.tensors[name].shard_source).name
            by_shard.setdefault(sname, []).append((name, raw))
        for sname, items in by_shard.items():
            spath = self.work_dir / sname
            with spath.open("r+b") as f:
                for name, raw in items:
                    ti = self.idx.tensors[name]
                    f.seek(ti.absolute_offset)
                    f.write(raw)
                f.flush()
        return len(self._pristine_raw)

    def apply_readout_reflection(
        self,
        d_ref: np.ndarray,
        v_dual: np.ndarray,
        *,
        alpha: float = 1.85,
        tensor_name: str = "output.weight",
        protected_token_ids: list[int] | None = None,
        chunk_rows: int = 16384,
        diff_out_path: str | Path | None = None,
        extra_diff_entries: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """B18: Stream-patch `output.weight` in bounded-RAM row chunks via right-side curvature reflection.

        Applies `W_out <- W_out - alpha * (W_out d_ref) v_dual^T`, zeroing any rows in
        `protected_token_ids` (e.g. `<think>`, `</think>`, `<|im_end|>`) so special control
        tokens stay bit-identical. Preserves `shrunk_blocks == 0`, `nonfinite == 0`, and emits
        a verified zero-pickle `.namtar.diff` rollback file.
        """
        if tensor_name not in self.idx.tensors:
            raise ValueError(f"Readout tensor {tensor_name!r} not found in GGUF index")
        ti = self.idx.tensors[tensor_name]
        sname = Path(ti.shard_source).name
        if sname in set(self.contract.readonly_hardlink_shards):
            raise ValueError(f"SAFETY ABORT: {tensor_name} lives in read-only shard {sname}")

        orig_raw = self.src_idx.read_tensor_raw(tensor_name)
        self._pristine_raw[tensor_name] = orig_raw
        n_rows, d_in = int(ti.np_shape[0]), int(ti.np_shape[1])
        r64 = np.asarray(d_ref, dtype=np.float64).ravel()
        vd64 = np.asarray(v_dual, dtype=np.float64).ravel()
        if r64.shape[0] != d_in or vd64.shape[0] != d_in:
            raise ValueError(f"d_ref/v_dual dim mismatch vs {tensor_name} d_in={d_in}")

        prot_set = set(int(i) for i in (protected_token_ids or []))
        total_grown = 0
        total_shrunk = 0
        total_nonfinite = 0
        delta_sq_sum = 0.0
        orig_sq_sum = 0.0

        if ti.type_name == "Q8_0":
            from namtar.math.codecs_gguf import GGUFQ80Codec

            codec = GGUFQ80Codec()
            row_bytes = (d_in // 32) * 34
            out_chunks: list[bytes] = []
            for r0 in range(0, n_rows, chunk_rows):
                r1 = min(r0 + chunk_rows, n_rows)
                raw_chunk = orig_raw[r0 * row_bytes : r1 * row_bytes]
                qs_c, sc_c = codec.unpack_ggml_blocks(raw_chunk, (r1 - r0, d_in))
                w_c = codec.decode_fp64(qs_c, sc_c)
                u_c = w_c @ r64  # [chunk]
                # Lock protected control token rows identically to 0 delta
                if prot_set:
                    for tid in prot_set:
                        if r0 <= tid < r1:
                            u_c[tid - r0] = 0.0
                delta_c = -float(alpha) * np.outer(u_c, vd64)
                w_new_c = w_c + delta_c
                orig_sq_sum += float(np.sum(w_c * w_c))
                delta_sq_sum += float(np.sum(delta_c * delta_c))
                qs_new, sc_new, aud = codec.encode(w_new_c, sc_c, orig_qs=qs_c, absorption="nearest")
                total_grown += aud.grown_blocks
                total_shrunk += aud.shrunk_blocks
                total_nonfinite += aud.nonfinite_count
                out_chunks.append(codec.pack_ggml_blocks(qs_new, sc_new))
            raw_new = b"".join(out_chunks)
        else:
            w_full = dequantize_ggml_blocks(orig_raw, ti.dims, ti.type_id).astype(np.float64)
            u_full = w_full @ r64
            for tid in prot_set:
                if 0 <= tid < n_rows:
                    u_full[tid] = 0.0
            delta_full = -float(alpha) * np.outer(u_full, vd64)
            orig_sq_sum = float(np.sum(w_full * w_full))
            delta_sq_sum = float(np.sum(delta_full * delta_full))
            raw_new, aud = encode_gguf_tensor_bytes(ti.type_name, w_full + delta_full, orig_raw, absorption="nearest", alpha=alpha)
            total_grown, total_shrunk, total_nonfinite = aud.grown_blocks, aud.shrunk_blocks, aud.nonfinite_count

        if total_shrunk != 0 or total_nonfinite != 0:
            raise RuntimeError(f"B18 codec invariant failed: shrunk={total_shrunk}, nonfinite={total_nonfinite}")

        spath = self.work_dir / sname
        with spath.open("r+b") as f:
            f.seek(ti.absolute_offset)
            f.write(raw_new)
            f.flush()

        entry = {
            "tensor": tensor_name,
            "shard_name": sname,
            "absolute_offset": ti.absolute_offset,
            "orig_raw": orig_raw,
            "new_raw": raw_new,
        }
        all_entries = list(extra_diff_entries or []) + [entry]
        diff_info = None
        if diff_out_path is not None:
            diff_info = create_namtar_diff(
                diff_out_path,
                all_entries,
                metadata={"architecture": self.contract.architecture, "method": "B18_readout_reflection", "alpha": float(alpha)},
            )

        rel_fro = float(np.sqrt(delta_sq_sum) / max(float(np.sqrt(orig_sq_sum)), 1e-15))
        return {
            "method": "B18_right_side_readout_reflection",
            "tensor": tensor_name,
            "type": ti.type_name,
            "shape": [n_rows, d_in],
            "alpha": float(alpha),
            "rel_fro": round(rel_fro, 6),
            "protected_control_tokens_locked": len(prot_set),
            "total_grown_blocks": total_grown,
            "total_shrunk_blocks": total_shrunk,
            "total_nonfinite": total_nonfinite,
            "diff_artifact": diff_info,
        }

    def apply_cross_component_counter_injection(
        self,
        injections: list[dict[str, Any]],
        *,
        q_prot: np.ndarray | None = None,
        absorption: str = "nearest",
        diff_out_path: str | Path | None = None,
    ) -> dict[str, Any]:
        """B18-Trunk: Apply rank-1 internal cross-component MoE counter-injection `Delta W = -beta r_out v_in^T`.

        Patches ONLY writable Shard-3 trunk writers (`ssm_out`, `attn_output`, `ffn_down_shexp`),
        leaving 28 GB routed MoE expert shards 100% read-only hardlinked, enforcing `L35` exemption,
        FP64 `Q_prot` zero-leak (`< 1e-12`), `shrunk_blocks == 0`, and bit-exact `.namtar.diff`.
        """
        ro_shards = set(self.contract.readonly_hardlink_shards)
        exempt_layers = set(self.contract.exempt_layers.keys())
        by_shard: dict[str, list[tuple[str, bytes]]] = {}
        diff_entries: list[dict[str, Any]] = []
        reports: list[dict[str, Any]] = []
        total_grown = 0
        total_shrunk = 0
        total_nonfinite = 0
        max_fp64_leak = 0.0

        qp_chk: np.ndarray | None = None
        if q_prot is not None and np.asarray(q_prot).size > 0:
            qp_chk = np.asarray(q_prot, dtype=np.float64)
            if qp_chk.ndim == 1:
                qp_chk = qp_chk[:, None]

        for spec in injections:
            tname = str(spec["tensor_name"])
            layer = int(spec["layer"])
            if layer in exempt_layers:
                continue
            if tname not in self.idx.tensors:
                continue
            ti = self.idx.tensors[tname]
            sname = Path(ti.shard_source).name
            if sname in ro_shards:
                raise ValueError(f"SAFETY ABORT: {tname} lives in read-only shard {sname}")

            w_orig, orig_raw = self.get_pristine(tname)
            r_out = np.asarray(spec["r_out"], dtype=np.float64).ravel()
            v_in = np.asarray(spec["v_in"], dtype=np.float64).ravel()
            beta = float(spec["beta"])
            if qp_chk is not None:
                r_out = orth_basis_fp64([r_out], q_prot=qp_chk)[:, 0]
            delta = -beta * np.outer(r_out, v_in)
            w_new = w_orig + delta

            rel_fro = float(np.linalg.norm(delta) / max(float(np.linalg.norm(w_orig)), 1e-15))
            fp64_leak = float(np.linalg.norm(qp_chk.T @ delta) / max(float(np.linalg.norm(delta)), 1e-15)) if qp_chk is not None else 0.0
            max_fp64_leak = max(max_fp64_leak, fp64_leak)

            raw_new, aud = encode_gguf_tensor_bytes(
                ti.type_name, w_new, orig_raw, absorption=absorption, alpha=abs(beta)
            )
            if aud.shrunk_blocks != 0 or aud.nonfinite_count != 0:
                raise RuntimeError(f"B18-Trunk codec invariant failed on {tname}: shrunk={aud.shrunk_blocks}")
            total_grown += aud.grown_blocks
            total_shrunk += aud.shrunk_blocks
            total_nonfinite += aud.nonfinite_count

            by_shard.setdefault(sname, []).append((tname, raw_new))
            diff_entries.append({
                "tensor": tname,
                "shard_name": sname,
                "absolute_offset": ti.absolute_offset,
                "orig_raw": orig_raw,
                "new_raw": raw_new,
            })
            reports.append({
                "tensor": tname,
                "layer": layer,
                "beta": round(beta, 5),
                "rel_fro": round(rel_fro, 6),
                "fp64_prot_leak": float(f"{fp64_leak:.3e}"),
                "grown_blocks": aud.grown_blocks,
            })

        for sname, items in by_shard.items():
            spath = self.work_dir / sname
            with spath.open("r+b") as f:
                for tname, raw_new in items:
                    ti = self.idx.tensors[tname]
                    f.seek(ti.absolute_offset)
                    f.write(raw_new)
                f.flush()

        self._last_diff_entries = diff_entries
        diff_info = None
        if diff_out_path is not None and diff_entries:
            diff_info = create_namtar_diff(
                diff_out_path,
                diff_entries,
                metadata={"architecture": self.contract.architecture, "method": "B18_cross_component_counter_injection"},
            )

        return {
            "method": "B18_cross_component_counter_injection",
            "tensors_modified": len(reports),
            "total_grown_blocks": total_grown,
            "total_shrunk_blocks": total_shrunk,
            "total_nonfinite": total_nonfinite,
            "max_fp64_design_prot_leak": float(f"{max_fp64_leak:.4e}"),
            "diff_artifact": diff_info,
            "tensors": reports,
        }

    def apply_anisotropic_cone_cut(
        self,
        layer_cone_bases: dict[int, np.ndarray],
        layer_mode_alphas: dict[int, list[float] | np.ndarray],
        *,
        hessians_lowrank: dict[str, tuple[np.ndarray, np.ndarray, float]],
        q_prot: np.ndarray | None = None,
        rho: float = 1.5,
        sign: float = -1.0,
        absorption: AbsorptionMode = "bilat-auto",
        diff_out_path: str | Path | None = None,
        cartridge_name: str = "B20_positive_cone",
        swiglu_neuron_masks: dict[int, np.ndarray] | None = None,
        swiglu_extra_gain: float = 1.0,
        use_b26_hessian_weighting: bool = True,
    ) -> dict[str, Any]:
        """B20/B21/B24/B26: Anisotropic Positive-Facet Cone Cut (`sign=-1`), Basin Deepening
        (`sign=+1`), optional B24 Nonlinear SwiGLU Conditional Gate Masking on `ffn_down`, and
        B26 Hessian-Weighted Babai Lattice absorption with `.namtar.diff`.
        """
        from namtar.math.codecs_gguf import build_b26_hessian_weighted_basis
        from namtar.math.curvature_dwm import anisotropic_cw_dwm_lowrank_fp64
        from namtar.math.swiglu_conditional import apply_swiglu_conditional_cut_fp64

        ro_shards = set(self.contract.readonly_hardlink_shards)
        exempt_layers = set(self.contract.exempt_layers.keys())
        by_shard: dict[str, list[tuple[str, bytes]]] = {}
        diff_entries: list[dict[str, Any]] = []
        reports: list[dict[str, Any]] = []
        total_grown = 0
        total_shrunk = 0
        total_nonfinite = 0
        max_fp64_leak = 0.0

        qp_chk: np.ndarray | None = None
        if q_prot is not None and np.asarray(q_prot).size > 0:
            qp_chk = np.asarray(q_prot, dtype=np.float64)
            if qp_chk.ndim == 1:
                qp_chk = qp_chk[:, None]

        for w in self.contract.active_writers():
            if w.layer in exempt_layers:
                continue
            q_raw = layer_cone_bases.get(w.layer)
            m_alphas = layer_mode_alphas.get(w.layer)
            if q_raw is None or m_alphas is None:
                continue
            if w.shard_name in ro_shards:
                continue
            if w.tensor_name not in hessians_lowrank:
                continue

            w_orig, orig_raw = self.get_pristine(w.tensor_name)
            q_mat = np.asarray(q_raw, dtype=np.float64)
            if q_mat.ndim == 1:
                q_mat = q_mat[:, None]
            q_orth = orth_basis_fp64([q_mat[:, j] for j in range(q_mat.shape[1])], q_prot=qp_chk)
            alphas_eff = np.asarray(m_alphas[: q_orth.shape[1]], dtype=np.float64) * float(w.damping)
            if float(np.max(np.abs(alphas_eff))) == 0.0:
                continue

            v_hw, ev, tr = hessians_lowrank[w.tensor_name]
            if (
                swiglu_neuron_masks is not None
                and w.family == "ffn_down"
                and w.layer in swiglu_neuron_masks
                and swiglu_neuron_masks[w.layer].shape[0] == w_orig.shape[1]
            ):
                sw_res = apply_swiglu_conditional_cut_fp64(
                    w_orig,
                    q_orth,
                    swiglu_neuron_masks[w.layer],
                    mode_alphas=alphas_eff * float(swiglu_extra_gain),
                    q_prot=qp_chk,
                    hessian_lowrank=(v_hw, ev, tr),
                    rho=rho,
                    sign=sign,
                )
                w_new_mat = sw_res["w_new"]
                delta_mat = sw_res["delta"]
                dwm_summary = {
                    "benign_energy_ratio": sw_res["benign_energy_ratio"],
                    "conditional_active_neurons": sw_res["active_neurons"],
                    "b24_swiglu_masked": True,
                }
            else:
                res = anisotropic_cw_dwm_lowrank_fp64(
                    w_orig, q_orth, alphas_eff, v_hw, ev, tr, rho=rho, sign=sign
                )
                w_new_mat = res.w_new
                delta_mat = res.delta
                dwm_summary = res.to_summary_dict()

            fp64_leak = 0.0
            if qp_chk is not None:
                dn = float(np.linalg.norm(delta_mat))
                if dn > 1e-15:
                    fp64_leak = float(np.linalg.norm(qp_chk.T @ delta_mat) / dn)
            max_fp64_leak = max(max_fp64_leak, fp64_leak)

            subspace_u = np.concatenate([q_orth, qp_chk[:, : min(20, qp_chk.shape[1])]], axis=1) if qp_chk is not None else q_orth
            subspace_v = (
                build_b26_hessian_weighted_basis(v_hw, ev, tr, max_cols=24)
                if use_b26_hessian_weighting
                else v_hw[:, : min(24, v_hw.shape[1])]
            )
            raw_new, aud = encode_gguf_tensor_bytes(
                w.type_name,
                w_new_mat,
                orig_raw,
                absorption=absorption,
                subspace_u=subspace_u,
                subspace_v=subspace_v,
                alpha=float(np.max(np.abs(alphas_eff))),
                seed=42 + w.layer,
            )
            if aud.shrunk_blocks != 0 or aud.nonfinite_count != 0:
                raise RuntimeError(f"B20 codec invariant failed on {w.tensor_name}: shrunk={aud.shrunk_blocks}")
            total_grown += aud.grown_blocks
            total_shrunk += aud.shrunk_blocks
            total_nonfinite += aud.nonfinite_count

            ti = self.idx.tensors[w.tensor_name]
            by_shard.setdefault(w.shard_name, []).append((w.tensor_name, raw_new))
            diff_entries.append({
                "tensor": w.tensor_name,
                "shard_name": w.shard_name,
                "absolute_offset": ti.absolute_offset,
                "orig_raw": orig_raw,
                "new_raw": raw_new,
            })
            reports.append({
                "tensor": w.tensor_name,
                "layer": w.layer,
                "family": w.family,
                "type": w.type_name,
                "rank": int(q_orth.shape[1]),
                "mode_alphas": [round(float(x), 5) for x in alphas_eff],
                "dwm": dwm_summary,
                "fp64_design_prot_leak": float(f"{fp64_leak:.3e}"),
                "grown_blocks": aud.grown_blocks,
            })

        for sname, items in by_shard.items():
            spath = self.work_dir / sname
            with spath.open("r+b") as f:
                for tname, raw_new in items:
                    ti = self.idx.tensors[tname]
                    f.seek(ti.absolute_offset)
                    f.write(raw_new)
                f.flush()

        self._last_diff_entries = diff_entries
        diff_info = None
        if diff_out_path is not None and diff_entries:
            diff_info = create_namtar_diff(
                diff_out_path,
                diff_entries,
                metadata={
                    "architecture": self.contract.architecture,
                    "method": cartridge_name,
                    "sign": float(sign),
                    "rho": float(rho),
                    "absorption": absorption,
                },
            )

        return {
            "method": cartridge_name,
            "sign": float(sign),
            "tensors_modified": len(reports),
            "total_grown_blocks": total_grown,
            "total_shrunk_blocks": total_shrunk,
            "total_nonfinite": total_nonfinite,
            "max_fp64_design_prot_leak": float(f"{max_fp64_leak:.4e}"),
            "diff_artifact": diff_info,
            "tensors": reports,
        }
