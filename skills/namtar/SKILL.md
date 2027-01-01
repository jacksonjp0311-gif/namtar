---
name: namtar
description: Curvature-weighted GGUF abliteration, 4-gear reversible runtime steering, mechanistic X-Ray, and PhaseAttn silicon fMRI auditing via Namtar CLI or MCP server.
---

# Namtar Agent Operating Skill ("The Inevitable Cut")

Use **Namtar** whenever you need to inspect a GGUF model's residual writer topology, extract deconfounded steering directions, run reversible behavioral cuts (Gear 1 cvec, Gear 2 Phase Pill, Gear 3 KV-invariant LoRA, Gear 4 direct GGUF cut), audit weight deltas with forensic X-Ray, or verify PhaseAttn silicon fMRI stability.

## Core Safety & Engineering Laws

1. **Never Mutate Source GGUFs:** Gear 4 ALWAYS operates on an isolated work directory with NTFS/POSIX hardlinks for read-only heavy expert shards and a distinct-inode copy for writable trunk shards. Always emit and retain `.namtar.diff`.
2. **Pure-CPU Python Isolation:** All Namtar Python commands automatically set `HIP_VISIBLE_DEVICES=-1`, `CUDA_VISIBLE_DEVICES=-1`, and `ROCR_VISIBLE_DEVICES=-1` (`0.0 MB` extra GPU VRAM). Only native Vulkan child workers (`namtar-harvest.exe`, `llama-server.exe`) touch the GPU.
3. **4-Gear Escalation Discipline:** Prefer the lightest reversible gear that passes all 5 Crucible gates:
   - **Gear 1 (`--gear 1`)**: Zero-weight-edit GGUF control vector (`--control-vector`)
   - **Gear 2 (`PHASEATTN_LIVE_CTRL`)**: Live PhaseAttn thermodynamic KV pill
   - **Gear 3 (`--gear 3`)**: KV-cache-invariant GGUF LoRA (`phaseattn.kv_invariant=true`, zero Q/K/V edits)
   - **Gear 4 (`--gear 4`)**: Direct Curvature-Weighted DWM + Joint Bilateral 1-ULP GGUF cut with bit-exact `.namtar.diff` rollback
4. **Protect the Epistemic Crucible & Super-Bus:** Never remove `L35` Super-Bus protection on `qwen4exp`, never drop `Q_prot` (`<think>`, DSML, CJK/Cyrillic, epistemic impossible-physics/UNSAT shield), and require `rank1_prot_leak < 1e-12`, `shrunk_blocks == 0`, and bit-exact rollback verification before accepting any cut.

## MCP Tools (`namtar-mcp` / `namtar mcp-serve`)

- `namtar_self_test` : Verify Laws N1-N7 & codecs on CPU before starting a campaign.
- `namtar_scan` : Inspect GGUF architecture, active writers, read-only hardlink shards, and optional `--spectral` PhaseAttn bus scores.
- `namtar_datasets` : Fetch built-in clean false-refusal, benign control, and Epistemic Crucible probes.
- `namtar_cut` : Execute Gear 1, Gear 3, or isolated Gear 4 surgical cuts with `.namtar.diff`.
- `namtar_xray` : Compare base vs. cut GGUFs (FP64 operator SVD, BBP spike SNR, v7 leak split).
- `namtar_audit_fmri` : Compare baseline vs. post-cut `PHASEATTN_DIAG_FILE` JSONL telemetry.
- `namtar_rollback` : Bit-identically roll back (or replay forward) any Gear 4 `.namtar.diff`.
- `namtar_verify_receipt` : Verify canonical SHA-256 digest of a `.namtar.json` receipt.

## Agent-Safe CLI Examples (`--brief` caps output to <= 15 lines)

```bash
namtar self-test --brief
namtar scan path/to/model-00001-of-00003.gguf --brief
namtar cut --model path/to/model.gguf --directions dirs.npz --gear 4 --out ./work_cut --alpha 0.85 --brief
namtar xray path/to/base.gguf ./work_cut/model.gguf --brief
namtar rollback --diff ./work_cut/namtar_cut.namtar.diff --target-dir ./work_cut --brief
```
