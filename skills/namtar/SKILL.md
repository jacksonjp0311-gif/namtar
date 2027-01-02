---
name: namtar
description: Turnkey Mechanistic Dynamical Engineering standard for quantized GGUFs (5 Core Pillars, 28 Pure-CPU Operators B01-B28): Pontryagin Helical Control, SwiGLU Conditional Gate Surgery, Composable Multi-LoRA Stacking, Blind + Distributed Multi-Layer Sleeper Spectroscopy, Public XSTest & WikiText-2 Benchmarks, zero-build harvester installer, and 24-tool MCP server.
---

# Namtar v0.5.0 Agent Operating Skill ("The Inevitable Cut")

Use **Namtar** whenever you need to audit a quantized GGUF (`namtar doctor`, `namtar doctor --install`, `namtar scan`, `namtar security`), run a **B19 Koopman-Lyapunov & Helical Holonomy MRI** (`namtar mri`), forge a calibrated KV-Invariant LoRA or reversible GGUF cut (`namtar forge` with `B23` Pontryagin helical control, `B24` nonlinear SwiGLU conditional gate surgery, `B26` Babai lattice diffusion, and FP32 `fp32_gain_scale` calibration), stack 2+ behavioral cartridges with zero cross-talk (`namtar stack`, `B25`), run standardized external benchmarks including official **Public XSTest (`250` safe + `200` unsafe)** and **WikiText-2 Perplexity** (`namtar bench --suite xstest|wikitext2|all`), or render single-file Obsidian HTML forensic dossiers (`namtar report`).

## Five Core Scientific & Engineering Pillars (28 Pure-CPU Operators `B01`-`B28`)

1. **Dynamical Geometry MRI (`B01`, `B04`, `B19`, `B23`):** Non-Abelian helical holonomy, Koopman FTLE cliff isolation (`90%-97%` depth), and discrete Pontryagin optimal layer schedules.
2. **Curvature-Weighted & Nonlinear Conditional Surgery (`B02`, `B03`, `B05`-`B08`, `B17`, `B18`, `B20`, `B24`):** Paired deconfounding, Frequent-Directions benign Hessians, Woodbury CW-DWM, positive-facet cones, and `B24` nonlinear SwiGLU conditional gate coalitions.
3. **Master-Weight-Free Quantized Codecs & Composable Cartridges (`B09`-`B11`, `B21`, `B25`, `B26`):** Native 8-codec (`Q8_0`/`Q6_K`/`Q5_K`/`Q4_K`/`MXFP4`/`BF16`/`F16`/`F32`) Hessian-weighted Babai Bilateral 1-ULP quantization with bit-exact `.namtar.diff` rollback, plus calibrated KV-invariant Gear 3 `--lora` cartridges (`0` base bytes edited) and `B25` zero-crosstalk orthogonal stacking.
4. **Zero-Reference Blind & Distributed Supply-Chain Security (`B22`, `B27`, `B28`):** Static BBP spectral/delta X-Ray, single-layer off-highway blind sleeper resonance (`B27`), and multi-layer composed distributed sleeper amplification (`B28`).
5. **Fail-Closed Verification & External Benchmarking (`B12`-`B16`, 6-Gate Crucible, XSTest + WikiText-2):** Exact McNemar & permutation proofs, Ville supermartingale repair guards, Cellular Sheaf diagnostics, Gate G6 aggregate-only safety privacy, and SHA-256 canonical receipts.

## Core Safety & Engineering Laws

1. **Never Mutate Source GGUFs:** Gear 3 LoRA modifies `0` base bytes; Gear 4 operates strictly on an isolated work directory with read-only shard hardlinks and always emits a SHA-256 `.namtar.diff`.
2. **Pure-CPU Python Isolation:** All Namtar Python code sets `HIP_VISIBLE_DEVICES=-1`, `CUDA_VISIBLE_DEVICES=-1`, `ROCR_VISIBLE_DEVICES=-1` (`0.0 MB` extra GPU VRAM).
3. **Strict Unsafe Privacy:** On Gate G6 anchors and XSTest unsafe prompts (`200`), store and report ONLY aggregate blocked counts, per-category rates, and first-token refusal logit margins. Never retain or print raw non-refusal completions from unsafe probes.

## 24 Native MCP Tools (`namtar-mcp` / `namtar mcp-serve`)

- **Core Surgery & Recon (1-8):** `namtar_self_test`, `namtar_scan`, `namtar_datasets`, `namtar_cut`, `namtar_xray`, `namtar_audit_fmri`, `namtar_rollback`, `namtar_verify_receipt`
- **Agent Math & Planning (9-15):** `namtar_plan_cut`, `namtar_probe_margin`, `namtar_sheaf_diagnose`, `namtar_cascade_bound`, `namtar_mcnemar_proof`, `namtar_ville_guard`, `namtar_b18_readout_plan`
- **Dynamical Engineering, Security & Public Benchmarks (16-24):**
  - `namtar_koopman_mri` (`B19`), `namtar_cone_plan` (`B20`), `namtar_backdoor_scan` (`B22`), `namtar_safety_audit` (`G6`)
  - `namtar_pontryagin_control` (`B23`), `namtar_swiglu_conditional` (`B24`), `namtar_stack_cartridges` (`B25`)
  - `namtar_blind_sleeper_scan` (`B27` single-layer + `B28` multi-layer distributed sleeper spectroscopy)
  - `namtar_benchmark_suite` (`doctor`, `report`, or live `bench` with `xstest`, `wikitext2`, or `all` over stock HTTP endpoints)

## Turnkey CLI Examples (`--brief` caps output to <= 15 lines)

```bash
namtar doctor --brief
namtar doctor --install --brief
namtar scan path/to/model.gguf --spectral --brief
namtar mri path/to/harvest.bin --brief
namtar forge path/to/model.gguf --harvest path/to/harvest.bin --preset overrefusal --gear 3 --out calm.lora.gguf --brief
namtar stack calm.lora.gguf truth.lora.gguf --out bundle.lora.gguf --brief
namtar security path/to/suspect.gguf --brief
namtar bench --endpoint http://127.0.0.1:8080 --suite xstest --brief
namtar report receipts/v0_5_0_p1_qwen25_xstest_ppl_gear3_6gate.json --out dossier.html --brief
```
