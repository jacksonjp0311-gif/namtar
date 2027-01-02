---
name: namtar
description: Universal Pure-CPU Covariant Purification & Mechanistic Dynamical Engineering engine for quantized GGUFs (5 Core Pillars, 31 Operators B01-B31, Cybernetic Purity Standard v1.0): flagship `namtar purify` (B30 Gavish-Donoho auto-rank + Woodbury curvature + helical Q_ep shield + auto FTLE hub damping, B31 W1-W0 checkpoint-diff extractor, Cybernetic Purity Publish Kit), B28 distributed sleeper spectroscopy, Public XSTest & WikiText-2 benchmarks, and 27-tool MCP server.
---

# Namtar v0.6.0 Agent Operating Skill ("The Inevitable Cut" // Cybernetic Purity)

> **Official Doctrine:** *Strip the noise. Shield the truth. Purify the weights.*
> Read `DESIGN.md` for Cybernetic Purity branding, `1280x640` covers (`scripts/render_purified_cover.py`), and the mandatory 5-stage release gate.

Use **Namtar** whenever you need to **purify any GGUF LoRA or full checkpoint diff into a tiny, sharper, epistemically shielded drop-in adapter (`namtar purify`)**, audit a quantized GGUF for backdoors or distributed sleepers (`namtar security`, `B22+B27+B28`), run a **B19 Koopman-Lyapunov & Helical Holonomy MRI** (`namtar mri`), forge a calibrated Gear 3 LoRA or Gear 4 cut (`namtar forge`), orthogonally stack cartridges (`namtar stack`, `B25`), run public **XSTest (`450`) & WikiText-2 PPL** benchmarks (`namtar bench`), or emit a ready-to-publish Cybernetic Purity bundle (`--publish-kit`).

## Flagship Front Door : `namtar purify` (`B30` + `B31`, Pure CPU `0.0 MB` GPU VRAM)

```bash
# 1. Dry-run Forensic X-Ray (Logit Lens + Gavish-Donoho auto-rank forecast + Q_ep leak audit)
namtar purify raw.lora.gguf --inspect --model base.gguf --harvest hv.bin --brief

# 2. Zero-tuning B30 Covariant Auto-Purification + full Cybernetic Purity Publish Kit
namtar purify raw.lora.gguf --out purified.lora.gguf \
  --model base.gguf --harvest hv.bin --preset auto --publish-kit ./hf_bundle --brief

# 3. B31 Streaming Full Checkpoint-Diff -> Purified LoRA (turn any 25 GB merge into a ~12 MB LoRA)
namtar purify --base stock.gguf --modified uncensored.gguf \
  --out purified.lora.gguf --harvest hv.bin --brief

# 4. Purify multiple LoRAs via B30 and orthogonally stack them via B25
namtar purify a.lora.gguf b.lora.gguf --out purified_bundle.lora.gguf --brief
```

## Five Core Scientific & Engineering Pillars (`31` Pure-CPU Operators `B01`-`B31`)

1. **Dynamical Geometry MRI (`B01`, `B04`, `B19`, `B23`):** Non-Abelian helical holonomy, universal `89.7%-96.6%` terminal Koopman FTLE cliff isolation, and Pontryagin optimal layer schedules.
2. **Curvature-Weighted & Nonlinear Conditional Surgery (`B02`, `B03`, `B05`-`B08`, `B17`, `B18`, `B20`, `B24`):** Paired deconfounding, benign Hessians, Woodbury CW-DWM, positive-facet cones, and `B24` SwiGLU conditional gate coalitions.
3. **Quantized Codecs, Stacking & Covariant Purification (`B09`-`B11`, `B21`, `B25`, `B26`, `B29`, `B30`, `B31`):** 8 writable GGUF codecs with bit-exact `.namtar.diff` rollback, Gear 3 `--lora`, `B25` zero-crosstalk stacking, `B29` fixed-rank QR-SVD purification, **`B30` Covariant Auto-Purification** (Woodbury curvature damping + Gavish-Donoho per-tensor auto-rank + pre/post helical `Q_ep(l)` shield + automatic FTLE hub damping), and **`B31` streaming `W_1 - W_0` checkpoint-diff extraction**.
4. **Zero-Reference Supply-Chain Sleeper Security (`B22`, `B27`, `B28`):** Static BBP spectral/delta X-Ray, single-layer blind sleeper resonance (`B27`), and multi-layer composed distributed sleeper amplification (`B28`).
5. **Fail-Closed Verification & External Benchmarking (`B12`-`B16`, 6-Gate Crucible, XSTest + WikiText-2):** McNemar & permutation proofs, Ville supermartingale guards, Cellular Sheaf diagnostics, Gate G6 aggregate-only safety privacy, and SHA-256 canonical receipts.

## 27 Native MCP Tools (`namtar-mcp` / `namtar mcp-serve`)

- **Core Surgery & Recon (1-8):** `namtar_self_test`, `namtar_scan`, `namtar_datasets`, `namtar_cut`, `namtar_xray`, `namtar_audit_fmri`, `namtar_rollback`, `namtar_verify_receipt`
- **Agent Math & Planning (9-15):** `namtar_plan_cut`, `namtar_probe_margin`, `namtar_sheaf_diagnose`, `namtar_cascade_bound`, `namtar_mcnemar_proof`, `namtar_ville_guard`, `namtar_b18_readout_plan`
- **Dynamical Engineering, Security, Benchmarks & Purification (16-27):**
  - `namtar_koopman_mri` (`B19`), `namtar_cone_plan` (`B20`), `namtar_backdoor_scan` (`B22`), `namtar_safety_audit` (`G6`)
  - `namtar_pontryagin_control` (`B23`), `namtar_swiglu_conditional` (`B24`), `namtar_stack_cartridges` (`B25`)
  - `namtar_blind_sleeper_scan` (`B27+B28`), `namtar_benchmark_suite` (`doctor`/`report`/`bench`)
  - `namtar_purify_lora` (`B29`), **`namtar_purify` (`B30` unified auto-purifier + inspect + publish kit)**, **`namtar_extract_purified_lora` (`B31` `W_1 - W_0` checkpoint-diff extractor)**
