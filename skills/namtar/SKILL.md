---
name: namtar
description: Curvature-weighted GGUF abliteration, B01-B18 mathematical engine, 4-gear reversible runtime steering, mechanistic X-Ray, and PhaseAttn silicon fMRI auditing via Namtar CLI or 15-tool MCP server.
---

# Namtar v0.2.0 Agent Operating Skill ("The Inevitable Cut")

Use **Namtar** whenever you need to inspect a GGUF model's residual writer topology, extract paired deconfounded steering directions, run reversible behavioral cuts (Gear 1 cvec, Gear 2 Phase Pill, Gear 3 KV-invariant LoRA, Gear 4 direct trunk or B18 terminal readout GGUF cut), audit weight deltas with forensic X-Ray, prove statistical efficacy with exact McNemar/permutation bounds, or verify PhaseAttn silicon fMRI stability.

## Core Safety & Engineering Laws

1. **Never Mutate Source GGUFs:** Gear 4 ALWAYS operates on an isolated work directory with NTFS/POSIX hardlinks for read-only heavy expert shards and a distinct-inode copy for writable trunk/readout shards. Always emit and retain `.namtar.diff`.
2. **Pure-CPU Python Isolation:** All Namtar Python commands automatically set `HIP_VISIBLE_DEVICES=-1`, `CUDA_VISIBLE_DEVICES=-1`, and `ROCR_VISIBLE_DEVICES=-1` (`0.0 MB` extra GPU VRAM). Only native Vulkan/AVX-512 child workers (`namtar-harvest.exe`, `llama-server.exe`) touch inference hardware.
3. **4-Gear Escalation Discipline & B18 Zero-Expert-Damage MoE Surgery:** Prefer the lightest reversible gear that passes all 5 Crucible gates:
   - **Gear 1 (`--gear 1`)**: Zero-weight-edit GGUF control vector (`--control-vector`)
   - **Gear 2 (`PHASEATTN_LIVE_CTRL`)**: Live PhaseAttn thermodynamic KV pill
   - **Gear 3 (`--gear 3`)**: KV-cache-invariant GGUF LoRA (`phaseattn.kv_invariant=true`, zero Q/K/V edits)
   - **Gear 4 (`--gear 4`)**: Direct Curvature-Weighted DWM (`B05`/`B07`) on trunk writers OR **B18 Right-Side Terminal Curvature-Weighted Readout Reflection** on `output.weight` (zero routed-expert edits, `0.0000` Epistemic KL, `0.0000` MoE fMRI drift) with bit-exact `.namtar.diff` rollback.
4. **Protect the Epistemic Crucible & Super-Bus:** Never remove `L35` Super-Bus protection on `qwen4exp`, never drop `Q_prot` (`<think>`, DSML, CJK/Cyrillic, epistemic impossible-physics/UNSAT shield), and require `rank1_prot_leak < 1e-12`, `shrunk_blocks == 0`, and bit-exact rollback verification before accepting any cut.
5. **18 Mathematical Breakthroughs (`B01`-`B18`) for Autonomous Surgical Agents:** Use `B06` Fisher 1-step KL budgeting (`namtar_plan_cut`), `B08` Tropical cascade bounds (`namtar_cascade_bound`), `B14` anytime-valid Ville supermartingale stopping (`namtar_ville_guard`), `B15` Cellular Sheaf H0/H1 anomaly localization (`namtar_sheaf_diagnose`), `B16` continuous refusal-logit margin (`namtar_probe_margin`) + exact McNemar/permutation proof (`namtar_mcnemar_proof`), `B17` paired topic-matched contrastive deconfounding, and `B18` zero-expert-damage terminal readout reflection (`namtar_b18_readout_plan`).

## 15 Native MCP Tools (`namtar-mcp` / `namtar mcp-serve`)

- `namtar_self_test` : Verify Laws N1-N7 & codecs on CPU before starting a campaign.
- `namtar_scan` : Inspect GGUF architecture, active writers, read-only hardlink shards, and optional `--spectral` (`B01`) PhaseAttn bus scores.
- `namtar_datasets` : Fetch built-in clean false-refusal, benign control, and Epistemic Crucible probes.
- `namtar_cut` : Execute Gear 1, Gear 3, or isolated Gear 4 surgical cuts with `.namtar.diff`.
- `namtar_xray` : Compare base vs. cut GGUFs (FP64 operator SVD, BBP spike SNR, v7 leak split).
- `namtar_audit_fmri` : Compare baseline vs. post-cut `PHASEATTN_DIAG_FILE` JSONL telemetry.
- `namtar_rollback` : Bit-identically roll back (or replay forward) any Gear 4 `.namtar.diff`.
- `namtar_verify_receipt` : Verify canonical SHA-256 digest of a `.namtar.json` receipt.
- `namtar_plan_cut` : `B06` closed-form 1-step Fisher KL-budget solver & optimal Signal-to-Curvature per-layer alpha allocator.
- `namtar_probe_margin` : `B16` continuous first-token refusal-vs-compliance log-odds margin scorer.
- `namtar_sheaf_diagnose` : `B15` Cellular Sheaf H0/H1 cross-layer consistency diagnostic locating exact drift edges.
- `namtar_cascade_bound` : `B08` Tropical / spectral-gain inter-layer perturbation cascade upper bound.
- `namtar_mcnemar_proof` : `B16` exact two-sided McNemar binomial & paired margin permutation statistical proof.
- `namtar_ville_guard` : `B14` anytime-valid Ville supermartingale E-value sequential stopping guard.
- `namtar_b18_readout_plan` : `B18` right-side curvature-weighted terminal readout reflection planner (`v_dual`, `alpha_reflect`, benign energy ratio, epistemic leak).

## Agent-Safe CLI Examples (`--brief` caps output to <= 15 lines)

```bash
namtar self-test --brief
namtar scan path/to/model-00001-of-00003.gguf --spectral --brief
namtar cut --model path/to/model.gguf --directions dirs.npz --gear 4 --out ./work_cut --alpha 0.25 --brief
namtar xray path/to/base.gguf ./work_cut/model.gguf --brief
namtar rollback --diff ./work_cut/namtar_cut.namtar.diff --target-dir ./work_cut --brief
```
