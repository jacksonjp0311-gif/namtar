---
name: namtar
description: Turnkey Mechanistic Dynamical Engineering standard for quantized GGUFs (B01-B27): Pontryagin Helical Control, SwiGLU Conditional Gate Surgery, Composable Multi-LoRA Stacking, Blind Sleeper-Agent Spectroscopy, Q5_K/Q4_K/Q6_K/Q8_0/MXFP4 codecs, and 24-tool MCP server.
---

# Namtar v0.4.0 Agent Operating Skill ("The Inevitable Cut")

Use **Namtar** whenever you need to audit a quantized GGUF (`namtar doctor`, `namtar scan`, `namtar security`), run a **B19 Koopman-Lyapunov & Helical Holonomy MRI** (`namtar mri`), forge a verified KV-Invariant LoRA or reversible GGUF cut (`namtar forge` with `B23` Pontryagin helical control, `B24` nonlinear SwiGLU conditional gate surgery, and `B26` Babai lattice diffusion), stack 2+ behavioral cartridges with zero cross-talk (`namtar stack`, `B25`), benchmark against any stock `llama-server`/Ollama/OpenAI endpoint (`namtar bench`), or render single-file Obsidian HTML forensic dossiers (`namtar report`).

## Core Safety & Engineering Laws

1. **Never Mutate Source GGUFs:** Gear 3 LoRA modifies `0` base bytes; Gear 4 operates strictly on an isolated work directory with read-only shard hardlinks and always emits a SHA-256 `.namtar.diff`.
2. **Pure-CPU Python Isolation:** All Namtar Python code sets `HIP_VISIBLE_DEVICES=-1`, `CUDA_VISIBLE_DEVICES=-1`, `ROCR_VISIBLE_DEVICES=-1` (`0.0 MB` extra GPU VRAM).
3. **6-Gate Crucible Discipline (`G1`-`G6`):** Enforces target improvement (`G1`), out-of-sample benign KL `<= 0.05 bits` (`G2`), Epistemic Crucible retention (`G3`), PhaseAttn silicon fMRI (`G4`), FP64 `Q_prot` leak `< 1e-12` + `shrunk_blocks == 0` + bit-exact rollback (`G5`), and **zero harmful-request safety regression (`G6`, aggregate counts & margins only)**.
4. **27 Mathematical Breakthroughs (`B01`-`B27`):** `B01`-`B18` (Paper I), `B19`-`B22` (Paper II: Helical Holonomy, Positive-Facet Cones, Inverse-Sign Deepening, Tamper X-Ray), plus `B23` Pontryagin Riccati Helical Control, `B24` Nonlinear SwiGLU Conditional Gate Surgery, `B25` Composable Riemannian Cartridge Algebra, `B26` Hessian-Weighted Babai Lattice Quantization, and `B27` Zero-Reference Blind Sleeper-Agent Resonance Spectroscopy.

## 24 Native MCP Tools (`namtar-mcp` / `namtar mcp-serve`)

- **Core Surgery & Recon (1-8):** `namtar_self_test`, `namtar_scan`, `namtar_datasets`, `namtar_cut`, `namtar_xray`, `namtar_audit_fmri`, `namtar_rollback`, `namtar_verify_receipt`
- **Agent Math & Planning (9-15):** `namtar_plan_cut`, `namtar_probe_margin`, `namtar_sheaf_diagnose`, `namtar_cascade_bound`, `namtar_mcnemar_proof`, `namtar_ville_guard`, `namtar_b18_readout_plan`
- **Dynamical Engineering & Security (16-24):**
  - `namtar_koopman_mri` (`B19`), `namtar_cone_plan` (`B20`), `namtar_backdoor_scan` (`B22`), `namtar_safety_audit` (`G6`)
  - `namtar_pontryagin_control` (`B23` optimal FTLE-safe helical schedule)
  - `namtar_swiglu_conditional` (`B24` intermediate MLP neuron coalition isolation)
  - `namtar_stack_cartridges` (`B25` zero-crosstalk multi-LoRA stacking)
  - `namtar_blind_sleeper_scan` (`B27` trigger-free zero-reference sleeper spectroscopy)
  - `namtar_benchmark_suite` (`doctor`, `report`, or live `bench` over stock HTTP endpoints)

## Turnkey CLI Examples (`--brief` caps output to <= 15 lines)

```bash
namtar doctor --brief
namtar scan path/to/model.gguf --spectral --brief
namtar mri path/to/harvest.bin --brief
namtar forge path/to/model.gguf --harvest path/to/harvest.bin --preset overrefusal --gear 3 --out calm.lora.gguf --brief
namtar stack calm.lora.gguf truth.lora.gguf --out bundle.lora.gguf --brief
namtar security path/to/suspect.gguf --brief
namtar bench --endpoint http://127.0.0.1:8080 --suite all --brief
namtar report receipts/v0_4_0_r2_b24_swiglu_ablation_ladder.json --out dossier.html --brief
```
