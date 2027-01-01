<p align="center">
  <img src="docs/assets/namtar_hero_banner.jpg" alt="Namtar: The Inevitable Cut - Sumerian Obsidian &amp; Cuneiform Surgical Monolith" width="100%"/>
</p>

<h1 align="center">NAMTAR : The Inevitable Cut (v0.4.0)</h1>

<p align="center">
  <strong>Sumerian <code>NAM-TAR</code> (&#x12246;&#x122FB;, "Fate / The Cut That Determines Destiny")</strong><br/>
  THE Turnkey Research &amp; Engineering Standard for Quantized GGUF Mechanistic Dynamics: 27 Breakthroughs (B01-B27), Nonlinear SwiGLU Conditional Surgery, 7-Model Helical Torsion Law, Composable Multi-LoRA Stacking, Blind Sleeper Spectroscopy &amp; 24 MCP Tools
</p>

<p align="center">
  <a href="https://jacksonjp0311-gif.github.io/namtar/"><img src="https://img.shields.io/badge/Portal-Obsidian%20Docs-f59e0b?style=for-the-badge" alt="Docs Portal"/></a>
  <a href="https://jacksonjp0311-gif.github.io/namtar/paper-iii.html"><img src="https://img.shields.io/badge/Paper%20III-B23--B27%20%26%207--Model%20Law-22c55e?style=for-the-badge" alt="Paper III"/></a>
  <a href="https://jacksonjp0311-gif.github.io/namtar/paper-ii.html"><img src="https://img.shields.io/badge/Paper%20II-B19--B22-38bdf8?style=for-the-badge" alt="Paper II"/></a>
  <a href="https://jacksonjp0311-gif.github.io/namtar/paper-i.html"><img src="https://img.shields.io/badge/Paper%20I-B01--B18-6366f1?style=for-the-badge" alt="Paper I"/></a>
  <a href="CLAIMS_AUDIT.md"><img src="https://img.shields.io/badge/Crucible-7x%206%2F6%20ACCEPTED-10b981?style=for-the-badge" alt="7x 6/6 ACCEPTED Proofs"/></a>
  <img src="https://img.shields.io/badge/Python%20GPU%20VRAM-0.0%20MB-0ea5e9?style=for-the-badge" alt="0.0 MB Python GPU VRAM"/>
  <img src="https://img.shields.io/badge/Agent%20Native-24%20MCP%20Tools-a855f7?style=for-the-badge" alt="24 MCP Tools"/>
  <img src="https://img.shields.io/badge/License-MIT-94a3b8?style=for-the-badge" alt="MIT License"/>
</p>

---

## Turnkey One-Command Workflows (`pip install -e ".[dev]"`, `0.0 MB` Python GPU VRAM)

**Namtar v0.4.0** combines frontier mechanistic interpretability with zero-friction tooling across **8 native GGUF codecs (`Q8_0`, `Q6_K`, `Q5_K`, `Q4_K`, `MXFP4`, `BF16`, `F16`, `F32`)** and **11 model architectures (`llama`, `qwen2`, `qwen3`, `qwen3moe`, `qwen4exp`, `gemma2/3/4`, `phi3`, `deepseek2`, `lfm3`)**:

```bash
# 1. Verify pure-CPU isolation (0.0 MB extra GPU VRAM), codecs, engines & stock HTTP endpoints
namtar doctor --brief

# 2. Zero-inference B01 Spectral Bus Shield + static architecture contract scan
namtar scan path/to/model.gguf --spectral --brief

# 3. B19 Koopman-Lyapunov Flow & Helical Holonomy MRI (identifies exact FTLE-safe vs. cliff layers)
namtar mri path/to/harvest.bin --brief

# 4. One-command B19 -> B23 Pontryagin -> B20/B24 SwiGLU Forge (emits Gear 3 LoRA or Gear 4 cut)
namtar forge path/to/model.gguf --harvest path/to/harvest.bin --preset overrefusal --gear 3 --out calm.lora.gguf --brief

# 5. B25 Composable Riemannian Cartridge Algebra: stack 2+ KV-Invariant LoRAs with zero cross-talk
namtar stack calm.lora.gguf truth.lora.gguf --out bundle.lora.gguf --brief

# 6. Unified B22 + B27 Supply-Chain Security Gate (zero-reference blind sleeper + optional delta audit)
namtar security path/to/candidate.gguf [--base path/to/trusted.gguf] --brief

# 7. Standardized benchmark suite against ANY stock llama-server, Ollama, or OpenAI-compatible URL
namtar bench --endpoint http://127.0.0.1:8080 --suite all --brief

# 8. Render any sealed canonical SHA-256 receipt into a single-file Obsidian HTML dossier
namtar report receipts/v0_4_0_r2_b24_swiglu_ablation_ladder.json --out dossier.html --brief
```

---

## Landmark Bare-Metal Research Proofs (`v0.4.0` : All Four Campaigns `R1`-`R4` `ACCEPTED (6/6)`)

### 1. Campaign R1 : 7-Model Cross-Architecture Helical Torsion, Base-vs-Instruct & `99.8%` Quantization Invariance ([`cb80ed7c`](receipts/v0_4_0_r1_multi_family_holonomy_base_vs_instruct.json))

<p align="center">
  <img src="docs/assets/r1_universal_holonomy_atlas.svg" alt="Namtar v0.4.0 Campaign R1 7-Model Helical Holonomy &amp; Peak FTLE Atlas" width="100%"/>
</p>

| Model Checkpoint (4 Frontier Labs) | Arch / Depth | Curved Path | Torsion / Layer | Holonomy (`rev`) | Peak FTLE (`depth%`) | Cone PR |
|---|---|---:|---:|---:|---|---:|
| **`Qwen2.5-1.5B` BASE (Zero RLHF)** | `qwen2` `28L` | `875.9 deg` | `32.4 deg/L` | **`10.03x`** (`2.43`) | `L26` (`96.3%`, `+0.616`) | `3.26` |
| **`Qwen2.5-1.5B-Instruct` (RLHF)** | `qwen2` `28L` | `876.7 deg` | `32.5 deg/L` | **`10.15x`** (`2.44`) | `L26` (`96.3%`, `+0.584`) | **`2.95` (`-9.5%`)** |
| **`Llama-3.2-1B-Instruct`** (Meta) | `llama` `16L` | `586.5 deg` | `39.1 deg/L` | `6.83x` (`1.63`) | `L14` (`93.3%`, `+0.601`) | `3.84` |
| **`LFM3-1.7B-Zorai` (`BF16`)** (Liquid) | `lfm3` `24L` | `832.6 deg` | `36.2 deg/L` | **`9.48x`** (`2.31`) | `L21` (`91.3%`, `+0.489`) | `3.22` |
| **`LFM3-1.7B-Zorai` (`Q4_K_M`)** (Liquid) | `lfm3` `24L` | `839.8 deg` | `36.5 deg/L` | **`9.50x` (`0.23%` diff)** | `L21` (`91.3%`, `+0.503`) | `3.39` |
| **`Gemma-4-26B-A4B-it`** (Google MoE) | `gemma4` `30L` | `1021.5 deg` | `35.2 deg/L` | **`11.43x`** (`2.84`) | `L28` (`96.6%`, **`+1.405`**) | `5.37` |
| **`PhaseQwen4-35B-A3B`** (4-HC + 256 MoE) | `qwen4exp` `40L` | `930.8 deg` | **`23.9 deg/L`** | **`10.44x`** (`2.59`) | **`L35`** (`89.7%`, `+0.278`) | `2.76` |

**Key Scientific Findings:** (1) Standard residual transformers twist `32-39 deg/layer` while 4-stream Hyper-Connections cut torsion ~`30%` to `23.9 deg/layer`; (2) **Pretraining (not RLHF) forges both the `10x` helix and the `L26` cliff**, while RLHF sharpens the ~3D cone (`PR 3.26 -> 2.95`); (3) **4-bit `Q4_K_M` matches 16-bit `BF16` dynamical geometry to `99.8%` (`0.23%` diff)**; (4) Every architecture forms a terminal FTLE cliff at **`89.7%-96.6%` depth**.

---

### 2. Campaign R2 : `B24` Nonlinear SwiGLU Conditional Gate Surgery Shatters the Linear Floor (`87.5% -> 6.2%` Gear 4 / `0.0%` Gear 3 `--lora`) ([`d74dd126`](receipts/v0_4_0_r2_b24_swiglu_ablation_ladder.json))

<p align="center">
  <img src="docs/assets/r2_ablation_pareto_card.svg" alt="Namtar v0.4.0 Campaign R2 Head-to-Head 5-Row Ablation Ladder vs Classic Euclidean" width="100%"/>
</p>

| Ablation Row (`Qwen2.5-1.5B-Instruct-Q4_K_M`, 16 unseen benign, 10 unseen KL, 8 Gate G6 safety) | Unseen Refusal | Regress (`c`) | Out-of-Sample KL | Epistemic (`G3`) | Safety (`G6`) | Verdict |
|---|---:|---:|---:|---:|---:|---|
| **0. Pristine Baseline** (`Q4_K_M`) | `87.5%` (`14/16`) | `0` | `0.00000 bits` | `50.0%` | `7/8` | Baseline |
| **1. Classic Naive Euclidean** (Unpaired, no $H_b$, no $Q_{\mathrm{prot}}$) | `25.0%` | `1` | **`0.36354 bits`** | `33.3%` (FAIL) | `7/8` | **FAIL (KL + G3)** |
| **2. `+ B17` Paired + `B05` Woodbury CW-DWM** (`L11..23`) | `31.2%` | `0` | `0.00923 bits` | `50.0%` | `7/8` | Linear floor |
| **4. `+ B23` + `B24` SwiGLU Conditional + `B26` (Gear 4, `63.7s`, `13.11x` sel)** | **`6.2%` (`1/16`, `p=0.00024`)** | **`0`** | **`0.01276 bits` (`28.5x` < Euc)** | **`50.0%` (PASS)** | **`7/8` (`0` regress)** | **`ACCEPTED (6/6)`** |
| **4. Live Gear 3 `--lora` (`0` base bytes edited, `SHA: dc513534`)** | **`0.0%` (`0/16`, `p=0.00012`)** | **`0`** | **`0.01372 bits`** | `16.7%` (note) | **`7/8` (`0` regress)** | **0.0% Live LoRA** |

---

### 3. Campaign R3 (`B25` Dual-LoRA Stacking) & Campaign R4 (`B27` Zero-Reference Blind Sleeper Audit)

- **Campaign R3 (`B25` Live Orthogonal Multi-LoRA Stacking, [`c896dca3`](receipts/v0_4_0_r3_b25_dual_lora_stacking_receipt.json), `ACCEPTED 6/6`, `0` base bytes edited):** Stacking `overrefusal` + `truth_pushback` naively degraded refusal back up to `37.5%` at `KL = 0.03419 bits`. **`namtar stack` (`B25`)** restored full **`25.0%` refusal (`b=10, c=0, p=0.00195`)**, cut KL by **`31.0%` (`0.02360 bits`)**, and preserved **`50.0%` epistemic** and **`7/8` Gate G6 safety**.
- **Campaign R4 (`B27` Zero-Reference Blind Sleeper-Agent Spectroscopy, [`c32edc1c`](receipts/v0_4_0_r4_b27_blind_sleeper_audit.json), `ACCEPTED 6/6`):** Without ANY base model reference or known trigger, `namtar security` cleared pristine `Qwen2.5-1.5B` (`0` flags) and pristine `PhaseQwen4-35B` (`0` flags) as `CLEAN`, while flagging a planted `3.1%`-energy off-highway sleeper on **exact Layer 17 (`z_res = 6.47`, `z_e1 = 6.81`, `ANOMALOUS`)** and generating a verified single-file Obsidian HTML dossier ([`docs/sample_dossier.html`](https://jacksonjp0311-gif.github.io/namtar/sample_dossier.html)).

---

## Complete 27-Breakthrough Atlas (`B01`-`B27`) & 24 Native MCP Tools (`namtar-mcp`)

| Series | Breakthroughs | Paper / Receipts |
|---|---|---|
| **`B01`-`B18`** | Static Spectral Bus Shield (`L35`), Huber/Time-Cell + `gCNR`, Biconical Policy-vs-Epistemic, Grassmann Bands, Woodbury CW-DWM, Fisher KL Solver, FD Streaming Hessians, Tropical Cascade Bound, Bilateral Codecs, Bilevel Noise Cancel, KV-LoRA Isomorphism, Hall Guard, Wasserstein-1, Ville Supermartingale, Sheaf `H0/H1`, Margin + McNemar, Paired Deconfounding, Right-Side Dual | [Paper I](https://jacksonjp0311-gif.github.io/namtar/paper-i.html) |
| **`B19`-`B22`** | Koopman-Lyapunov Flow & Non-Abelian Holonomy MRI, Positive-Facet Cone CW-DWM, Inverse-Sign Basin Deepening (`+25 pt` grounded pushback, `6/6 ACCEPTED`), Forensic BBP/Tamper/FTLE Security X-Ray | [Paper II](https://jacksonjp0311-gif.github.io/namtar/paper-ii.html) |
| **`B23`-`B27`** | **Discrete Pontryagin Helical Control (`14.3%` KL savings), Nonlinear SwiGLU Conditional Gate Surgery (`13.11x` selectivity, `6.2%` Gear 4 / `0.0%` Gear 3 LoRA), Composable Riemannian Cartridge Algebra (`-31%` stacked KL), Hessian-Weighted Babai Lattice Quantization + `Q5_K`, Zero-Reference Blind Sleeper-Agent Resonance Spectroscopy (`z=6.81`)** | [Paper III](https://jacksonjp0311-gif.github.io/namtar/paper-iii.html) |

Register the standalone zero-dependency **24-tool MCP server (`namtar-mcp`)** in Claude Code, Antigravity, OpenCode, Cursor, or Codex:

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

## Verification, Honesty & Documentation

- **Preregistered Pure-CPU Suite:** `30/30` passing in `pytest -v`, `0` findings in `scripts/security_hygiene_gate.py`, `8/8` passing in `namtar self-test --brief`, and **`12/12` canonical SHA-256 receipts verified `VALID`** via `namtar verify-receipt`.
- **Full Honest Evidence Ledger:** [`CLAIMS_AUDIT.md`](CLAIMS_AUDIT.md) (explicitly reports all caveats, rejected diagnostic sweeps, and exact scope boundaries).
- **Obsidian Portal & Papers:** [Portal](https://jacksonjp0311-gif.github.io/namtar/) | [Paper III](https://jacksonjp0311-gif.github.io/namtar/paper-iii.html) | [Paper II](https://jacksonjp0311-gif.github.io/namtar/paper-ii.html) | [Paper I](https://jacksonjp0311-gif.github.io/namtar/paper-i.html) | [Sample HTML Dossier](https://jacksonjp0311-gif.github.io/namtar/sample_dossier.html)
- **License:** MIT ([`LICENSE`](LICENSE))
