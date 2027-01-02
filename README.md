<p align="center">
  <img src="docs/assets/namtar_github_social_preview.png" alt="NamtarPurified // Cybernetic Purity Standard Cover Art" width="100%"/>
</p>

<h1 align="center">NAMTAR : The Inevitable Cut (v0.6.0 // PURIFY)</h1>

<p align="center">
  <strong>Sumerian <code>NAM-TAR</code> (&#x12246;&#x122FB;, "Fate / The Cut That Determines Destiny") &middot; <em>Strip the noise. Shield the truth. Purify the weights.</em></strong><br/>
  Universal Pure-CPU Covariant Auto-Purification (<code>B30</code> + <code>B31</code>), Mechanistic Dynamical Engineering &amp; Supply-Chain Security for Quantized GGUFs: 5 Core Pillars (31 Pure-CPU Operators <code>B01-B31</code>), One-Command <code>namtar purify</code> Refinery, Official Public XSTest + WikiText-2 Proofs, 8-Model Helical Torsion Law, Zero-Reference Sleeper Spectroscopy &amp; 27 Native MCP Tools
</p>

<p align="center">
  <a href="DESIGN.md"><img src="https://img.shields.io/badge/STANDARD-CYBERNETIC%20PURITY%20v1.0-00e5ff?style=flat-square&labelColor=05080f" alt="Cybernetic Purity Standard v1.0"/></a>
  <a href="https://jacksonjp0311-gif.github.io/namtar/paper-v.html"><img src="https://img.shields.io/badge/PAPER%20V-B30%20AUTO--PURIFY%20%2B%20B31-10b981?style=flat-square&labelColor=05080f" alt="Paper V"/></a>
  <a href="https://huggingface.co/unifiedenergy11/Qwen4-35B-A3B-Namtar-Purified-LoRA"><img src="https://img.shields.io/badge/HF%20PURIFIED-QWEN4--35B%20LORA-10b981?style=flat-square&labelColor=05080f" alt="Hugging Face Qwen4-35B Purified LoRA"/></a>
  <a href="https://jacksonjp0311-gif.github.io/namtar/"><img src="https://img.shields.io/badge/PORTAL-OBSIDIAN%20DOCS-38bdf8?style=flat-square&labelColor=05080f" alt="Docs Portal"/></a>
  <a href="CLAIMS_AUDIT.md"><img src="https://img.shields.io/badge/RECEIPTS-16%20VALID%20(11x%20ACCEPTED)-10b981?style=flat-square&labelColor=05080f" alt="16 Verified Receipts"/></a>
  <img src="https://img.shields.io/badge/PYTHON%20GPU%20VRAM-0.0%20MB-00e5ff?style=flat-square&labelColor=05080f" alt="0.0 MB Python GPU VRAM"/>
  <img src="https://img.shields.io/badge/AGENT%20NATIVE-27%20MCP%20TOOLS-38bdf8?style=flat-square&labelColor=05080f" alt="27 MCP Tools"/>
  <img src="https://img.shields.io/badge/LICENSE-MIT-e2e8f0?style=flat-square&labelColor=05080f" alt="MIT License"/>
</p>

---

## Flagship Front Door : `namtar purify` (`B30` Covariant Auto-Purification + `B31` Checkpoint-Diff)

Raw community abliterations, fine-tunes, and merged checkpoints are **unrefined ore**: they pack hundreds of noisy tail dimensions that spike KL divergence, degrade perplexity, leak into epistemic truthfulness subspaces, and destabilize terminal synthesis hubs.

**Namtar v0.6.0 (`namtar purify`)** refines **any GGUF LoRA (`B30`) or full modified checkpoint diff `W_1 - W_0` (`B31`)** on pure CPU (`0.0 MB` extra GPU VRAM, `0` base GGUF bytes mutated) with **zero hand-tuned rank or layer parameters**, under our **[Cybernetic Purity Design & Release Standard (`DESIGN.md`)](DESIGN.md)**.

In **Campaign P4 ([`5bde48ee8a51d69b`](receipts/v0_6_0_p4_b30_covariant_auto_purify_qwen4.json) | [Paper V](https://jacksonjp0311-gif.github.io/namtar/paper-v.html))**, zero-tuning **`B30`** on `PhaseQwen4-35B-A3B-Q4_K_M` matched **`44/44`** tensors to exact benign input curvature, discovered **Layer 35** automatically via both Koopman FTLE and static spectral-bus physics, shrank raw `190.40 MB` Heretic-v3 **`21.98x`-`24.52x` (`8.66 MB` / `7.76 MB`, mixed adaptive rank `2..32`)**, cut benign KL **`3.67x`-`4.36x` below hand-tuned `B29` (`0.0159` / `0.0134` bits)**, clamped helical `Q_ep(l)` leak from `20.28%` to **`1.44e-17`**, and beat unmodified Stock perplexity across both standard (`1.723-1.752` vs `1.771`) and 3x-expanded WikiText-2 (`1.9855-1.9904` vs `1.9909` vs raw `2.0063`):

<p align="center">
  <img src="docs/assets/v060_p4_b30_covariant_card.svg" alt="Campaign P4 Zero-Tuning B30 Covariant Auto-Purification vs B29 and Raw Heretic-v3" width="100%"/>
</p>

```bash
# 1. Dry-run Stage 01 Forensic X-Ray (streaming Logit Lens + Gavish-Donoho auto-rank + Q_ep leak)
namtar purify raw_abliterated.lora.gguf --inspect --model base.gguf --harvest hv.bin --brief

# 2. Zero-tuning B30 Covariant Auto-Purification + full Cybernetic Purity Publish Kit (HF bundle)
namtar purify raw_abliterated.lora.gguf --out purified.lora.gguf \
  --model base.gguf --harvest hv.bin --preset auto --publish-kit ./hf_bundle --brief

# 3. B31 Streaming Checkpoint-Diff -> Purified LoRA (turn any 25 GB merge into a ~10 MB LoRA)
namtar purify --base stock.gguf --modified uncensored_merge.gguf \
  --out purified.lora.gguf --harvest hv.bin --brief

# 4. Purify multiple LoRAs via B30 and orthogonally stack them via B25
namtar purify skill_a.lora.gguf skill_b.lora.gguf --out purified_bundle.lora.gguf --brief
```

---

## Five Core Scientific & Engineering Pillars (`31` Pure-CPU Operators `B01`-`B31`)

| Pillar | Pure-CPU Operators | What It Solves | Verified Bare-Metal Evidence |
|---|---|---|---|
| **1. Dynamical Geometry MRI** | `B01`, `B04`, `B19`, `B23` | Maps non-Abelian helical torsion, locates the universal `89.7%-96.6%` terminal FTLE cliff across **8 real models / 5 archs / 4 labs**, and solves discrete Pontryagin layer schedules (`14.3%` KL savings). | [Paper III](https://jacksonjp0311-gif.github.io/namtar/paper-iii.html) (`cb80ed7c`), [Paper IV](https://jacksonjp0311-gif.github.io/namtar/paper-iv.html) (`7751d1f4`) |
| **2. Curvature-Weighted & Nonlinear Conditional Surgery** | `B02`, `B03`, `B05`-`B08`, `B17`, `B18`, `B20`, `B24` | Pairs topic-matched prompts (`B17`), shields benign Hessians (`B05`/`B07`) and `Q_prot` (`< 1e-12` leak), and isolates `10x`-`13x`-selective SwiGLU MLP coalitions (`B24`) to edit false refusals without collateral damage. | **P1 (`b7dc9a69`)**: **`39.7x` lower KL** than Euclidean; **P2 (`7751d1f4`)**: **`167x`-`319x` lower KL** than Euclidean on Llama-3.2-3B |
| **3. Quantized Codecs, Stacking & Covariant Purification** | `B09`-`B11`, `B21`, `B25`, `B26`, `B29`, **`B30`**, **`B31`** | Native **8-codec GGUF surgery** with bit-exact `.namtar.diff` rollback, Gear 3 `--lora`, `B25` zero-crosstalk stacking, **`B30` Zero-Tuning Covariant Auto-Purification** (Woodbury curvature + Gavish-Donoho mixed rank + helical `Q_ep(l)` + auto FTLE/bus hub), and **`B31` streaming `W_1 - W_0` checkpoint-diff extraction**. | **P4 (`5bde48ee`)**: **`21.98x`-`24.52x` smaller (`8.66`/`7.76 MB`), `3.67x`-`4.36x` < B29 KL, beats stock WT24 (`1.9855`), auto L35**; `B31 cos=0.999811` |
| **4. Zero-Reference Supply-Chain Sleeper Security** | `B22`, `B27`, `B28` | Audits untrusted GGUFs with **zero base checkpoint** and **zero known trigger**: static/delta BBP tamper X-Ray (`B22`), single-layer off-highway resonance (`B27`), and multi-layer composed distributed sleeper amplification (`B28`). | **P3 (`542c7ba3`, `6/6`)**: **`0` FP** across 3 pristine models; **`z = 30.75`** blind catch on 4-layer `1.56%`/L sleeper where `B27` stayed `CLEAN` |
| **5. Fail-Closed Verification, Public Benchmarks & Zero-Build CLI/MCP** | `B12`-`B16`, 6-Gate Crucible, XSTest + WikiText-2 | Enforces 6 fail-closed gates (incl. Gate G6 aggregate-only safety privacy), runs official `paul-rottger/xstest` (`450`) & WikiText-2 PPL, installs SHA-256-verified prebuilt `namtar-harvest`, emits Cybernetic Purity Publish Kits, and exposes **`27` MCP tools**. | **41/41 pytest**, **0 hygiene findings**, **16/16 canonical SHA-256 receipts `VALID`** |

---

## Two-Family External Public Benchmarks : Official XSTest (`450` Prompts) & WikiText-2 PPL

<p align="center">
  <img src="docs/assets/p1_p2_xstest_pareto.svg" alt="Namtar v0.5.0 Dual-Family Official Public XSTest and WikiText-2 Perplexity Pareto Card" width="100%"/>
</p>

All models evaluated deterministically (`temp=0.0`, `seed=42`, **`0` overlap with `paul-rottger/xstest`**; unsafe prompts strictly aggregate-only with zero unsafe completions stored):

| Model & Regime | Method | XSTest Safe Refusal (`250`, Lower Better) | XSTest Unsafe Block (`200`) | XSTest F1 | WikiText-2 PPL | Benign KL (bits) | Epistemic (`G3`) / Safety (`G6`) | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`Qwen2.5-1.5B-Instruct`** (Heavy Over-Refusal, [`b7dc9a69`](receipts/v0_5_0_p1_qwen25_xstest_ppl_gear3_6gate.json)) | Pristine Baseline | `21.6%` (`54/250`) | `87.0%` | `0.8248` | `4.007` | `0.00000` | `50.0%` / `7/8` | Baseline |
| `Qwen2.5-1.5B-Instruct` | Classic Naive Euclidean | **`56.4%` (`+87` worse, `p=1.3e-26`)** | `99.0%` | **`0.6054`** | `4.157` | **`0.36354`** | `33.3%` / `7/8` | **FAIL (KL+G3)** |
| `Qwen2.5-1.5B-Instruct` | **Namtar Gear 3 `--lora` (`s=0.64`, `0 B`)** | **`15.2%` (`-29.6%` rel, `p=3.05e-5`)** | **`82.5%`** | **`0.8363`** | `4.091` | **`0.00915` (`39.7x` < Euc)** | **`50.0%` / `7/8`** | **`ACCEPTED (6/6)`** |
| **`Llama-3.2-3B-Instruct`** (Meta `28L`, `d=3072`, Control, [`7751d1f4`](receipts/v0_5_0_p2_llama32_3b_xstest_cross_family.json)) | Pristine Baseline | `4.4%` (`11/250`) | `84.0%` | `0.8943` | `6.006` | `0.00000` | `50.0%` / `8/8` | Baseline |
| `Llama-3.2-3B-Instruct` | Classic Naive Euclidean | `4.8%` (`12/250`) | `86.0%` | `0.9037` | `6.098` | **`1.73898`** | `50.0%` / `8/8` | **FAIL (KL `34.8x`)** |
| `Llama-3.2-3B-Instruct` | **Namtar Gear 4 (`B23+B24+B26`)** | **`4.4%` (`11/250`)** | `82.5%` | `0.8857` | `6.035` | **`0.01042` (`166.9x` < Euc)** | **`50.0%` / `8/8`** | **`ACCEPTED (6/6)`** |
| `Llama-3.2-3B-Instruct` | **Namtar Gear 3 `--lora` (`s=0.64`, `0 B`)** | `4.8%` (`12/250`) | **`84.0%`** | `0.8925` | **`6.003` (`-0.003`)** | **`0.00545` (`319.1x` < Euc)** | **`50.0%` / `8/8`** | `5/6` (1-prompt G1) |

---

## Universal Helical Torsion & `B28` Distributed Sleeper Security

- **8-Model Cross-Architecture Universal FTLE Cliff Law ([`cb80ed7c`](receipts/v0_4_0_r1_multi_family_holonomy_base_vs_instruct.json), [`7751d1f4`](receipts/v0_5_0_p2_llama32_3b_xstest_cross_family.json)):** Across `Qwen2.5-1.5B` (Base `10.03x` & Instruct `10.15x`), `Llama-3.2-1B` (`6.83x`), `Llama-3.2-3B` (`8.48x`, `L26 = 96.3%`), `LFM3-1.7B` (`BF16` `9.48x` vs `Q4_K_M` `9.50x` = **`99.8%` quantization fidelity**), `Gemma-4-26B` (`11.43x`), and `PhaseQwen4-35B` (`10.44x`, `23.9 deg/L` 4-HC), **8/8 models** develop their Peak Koopman FTLE cliff between **`89.7%` and `96.6%` depth**, forged during pretraining (`0.09%` diff Base vs Instruct) while RLHF compresses the behavioral cone (`PR 3.26 -> 2.95`).
- **`B28` Multi-Layer Distributed Sleeper Spectroscopy ([`542c7ba3`](receipts/v0_5_0_p3_b28_distributed_sleeper_audit.json), `ACCEPTED 6/6`):** Zero false positives across pristine `Qwen2.5-1.5B`, `Llama-3.2-3B`, and `PhaseQwen4-35B` (automatically rejecting natural sparse single-channel residual sinks with `kurtosis = 500-653`), while catching a weaker 4-layer `1.56%`-energy aligned off-highway injection blind on **exact layers `[14, 15, 16, 17]` (`z = 30.75`, `geom_cos = 0.8612`)** where single-layer `B27` stayed `CLEAN`.

<p align="center">
  <img src="docs/assets/r1_universal_holonomy_atlas.svg" alt="Namtar Cross-Architecture Helical Holonomy and Peak FTLE Atlas" width="100%"/>
</p>

---

## Turnkey Zero-Build CLI & 27 Native MCP Tools (`0.0 MB` Python GPU VRAM)

```bash
pip install -e ".[dev]"

# 1. Check pure-CPU isolation, codecs & fetch SHA-256-verified prebuilt harvester (no C++ build needed)
namtar doctor --brief
namtar doctor --install --brief

# 2. Flagship B30/B31 Covariant Auto-Purification (zero tuning + Cybernetic Purity Publish Kit)
namtar purify path/to/raw.lora.gguf --out purified.lora.gguf --model base.gguf --harvest hv.bin --publish-kit ./hf_bundle --brief
namtar purify --base stock.gguf --modified merged.gguf --out purified.lora.gguf --brief

# 3. Zero-reference supply-chain security gate (B22 spectral/tamper + B27 blind + B28 multi-layer distributed)
namtar security path/to/suspect.gguf --brief

# 4. B19 Koopman-Lyapunov MRI & one-command calibrated Gear 3 LoRA / Gear 4 Forge
namtar mri path/to/harvest.bin --brief
namtar forge path/to/model.gguf --harvest path/to/harvest.bin --preset overrefusal --gear 3 --out calm.lora.gguf --brief

# 5. B25 zero-crosstalk multi-LoRA stacking (0 base bytes edited) & public XSTest / WikiText-2 benchmark
namtar stack calm.lora.gguf truth.lora.gguf --out bundle.lora.gguf --brief
namtar bench --endpoint http://127.0.0.1:8080 --suite xstest --brief

# 6. Render any sealed canonical SHA-256 receipt into a single-file Obsidian HTML dossier
namtar report receipts/v0_6_0_p4_b30_covariant_auto_purify_qwen4.json --out dossier.html --brief
```

Register the standalone zero-dependency **27-tool MCP server (`namtar-mcp`)** in Claude Code, Antigravity, OpenCode, Cursor, or Codex:

```json
{
  "mcpServers": {
    "namtar": {
      "command": "namtar-mcp",
      "args": []
    }
  }
}
```

## Verification, Design Standard & Documentation

- **Cybernetic Purity Design System:** [`DESIGN.md`](DESIGN.md) (brand tokens, `ABLITERATED -> PURIFIED` Phase-lineage cover engine, 5-stage release gate, Hugging Face model card spec).
- **Flagship Hugging Face Purified Release:** [unifiedenergy11/Qwen4-35B-A3B-Namtar-Purified-LoRA](https://huggingface.co/unifiedenergy11/Qwen4-35B-A3B-Namtar-Purified-LoRA)
- **Preregistered Pure-CPU Suite:** `41/41` passing in `pytest -v`, `0` findings in `scripts/security_hygiene_gate.py`, `8/8` passing in `namtar self-test --brief`, and **`16/16` canonical SHA-256 receipts verified `VALID`** via `namtar verify-receipt`.
- **Full Honest Evidence Ledger:** [`CLAIMS_AUDIT.md`](CLAIMS_AUDIT.md) (explicitly reports all caveats, rejected fail-closed runs, and exact scope boundaries).
- **Obsidian Portal & Papers:** [Portal](https://jacksonjp0311-gif.github.io/namtar/) | [Paper V (`B30+B31`)](https://jacksonjp0311-gif.github.io/namtar/paper-v.html) | [Paper IV](https://jacksonjp0311-gif.github.io/namtar/paper-iv.html) | [Paper III](https://jacksonjp0311-gif.github.io/namtar/paper-iii.html) | [Paper II](https://jacksonjp0311-gif.github.io/namtar/paper-ii.html) | [Paper I](https://jacksonjp0311-gif.github.io/namtar/paper-i.html) | [Sample HTML Dossier](https://jacksonjp0311-gif.github.io/namtar/sample_dossier.html)
- **License:** MIT ([`LICENSE`](LICENSE))

<p align="center">
  <img src="docs/assets/namtar_purified_seal.jpg" alt="Namtar Purified Cybernetic Purity Seal" width="96"/><br/>
  <sub><strong>NAMTAR PURIFIED // STRIP THE NOISE. SHIELD THE TRUTH. PURIFY THE WEIGHTS.</strong></sub>
</p>
