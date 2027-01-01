<p align="center">
  <img src="docs/assets/namtar_hero_banner.jpg" alt="Namtar: The Inevitable Cut - Sumerian Obsidian &amp; Cuneiform Surgical Monolith" width="100%"/>
</p>

<h1 align="center">NAMTAR : The Inevitable Cut (v0.3.0)</h1>

<p align="center">
  <strong>Sumerian <code>NAM-TAR</code> (&#x12246;&#x122FB;, "Fate / The Cut That Determines Destiny")</strong><br/>
  Mechanistic Dynamical Engineering for Quantized GGUFs: 22 Mathematical Breakthroughs (B01-B22), 6-Gate Crucible (incl. Gate G6 Zero Safety Regression), Live KV-Invariant LoRA Parity, Cognitive Cartridges &amp; 19 Native MCP Tools
</p>

<p align="center">
  <a href="https://jacksonjp0311-gif.github.io/namtar/"><img src="https://img.shields.io/badge/Portal-Obsidian%20Docs-f59e0b?style=for-the-badge" alt="Docs Portal"/></a>
  <a href="https://jacksonjp0311-gif.github.io/namtar/paper-ii.html"><img src="https://img.shields.io/badge/Paper%20II-Helical%20Holonomy%20%26%20B19--B22-38bdf8?style=for-the-badge" alt="Paper II"/></a>
  <a href="https://jacksonjp0311-gif.github.io/namtar/paper-i.html"><img src="https://img.shields.io/badge/Paper%20I-B01--B18-6366f1?style=for-the-badge" alt="Paper I"/></a>
  <a href="CLAIMS_AUDIT.md"><img src="https://img.shields.io/badge/Crucible-3x%206%2F6%20ACCEPTED-22c55e?style=for-the-badge" alt="3x 6/6 ACCEPTED Proofs"/></a>
  <img src="https://img.shields.io/badge/Python%20GPU%20VRAM-0.0%20MB-0ea5e9?style=for-the-badge" alt="0.0 MB Python GPU VRAM"/>
  <img src="https://img.shields.io/badge/Agent%20Native-19%20MCP%20Tools-a855f7?style=for-the-badge" alt="19 MCP Tools"/>
  <img src="https://img.shields.io/badge/License-MIT-94a3b8?style=for-the-badge" alt="MIT License"/>
</p>

---

## What Is New in v0.3.0 : Mechanistic Dynamical Engineering

**Namtar ("The Inevitable Cut")** began in `v0.1.0`/`v0.2.0` as a master-weight-free, pure-NumPy FP64 (`0.0 MB` extra Python GPU VRAM) surgical GGUF engine. In **`v0.3.0`**, Namtar evolves from static linear projection into **Mechanistic Dynamical Engineering**:

- **`B19` Universal `10x` Helical Holonomy & Koopman-Lyapunov Flow MRI (`namtar mri` / `namtar_koopman_mri`):** Discovers that behavioral circuits spiral through **~2.5 full revolutions** across depth on BOTH dense (`Qwen2.5-1.5B`: **`10.154x`**, `876.72 deg`) and 35B hybrid-SSM/256-MoE (`PhaseQwen4-35B`: **`10.441x`**, `930.77 deg`) models, independently rediscovers the **`L35` Super-Bus** via peak Finite-Time Lyapunov Exponent (`+0.2781`), and predicts the **`L26` FTLE cliff (`+0.5839`)** on `Qwen2.5-1.5B` to keep surgical cuts strictly safe.
- **`B20` Positive-Facet Half-Space Cone Surgery + Live Gear 3 `--lora` 1:1 Parity (`namtar_cone_plan`):** Cuts strictly positive multi-faceted behavioral cones inside the `B19` FTLE-safe band (`L11..23`) using **3.8x-to-5.4x faster vectorized Joint Bilateral 1-ULP** (`272s -> 72.0s`), achieving **`6/6 ACCEPTED`** (`87.5% -> 25.0%`, `b=10, c=0`, McNemar `p = 0.00195`, `KL = 0.01044 bits`, `mean E_curv/E_euc = 0.00316`, `7/8 -> 7/8` Gate G6 safety preserved) AND **exact 1:1 live parity in `llama-server.exe --lora`** (`87.5% -> 25.0%`, `KL = 0.00746 bits`, `7/8` safety, **`0` base GGUF bytes modified**!).
- **`B21` Inverse-Sign Basin Deepening (`sign = +1.0`) & Cognitive Cartridges:** Proves bidirectional sign physics by flipping the CW-DWM operator sign from cut (`-beta`) to basin deepening (`+beta`), lifting unseen **grounded factual pushback `43.8% -> 68.8%` (`+25.0 pts`)** and lowering false-premise sycophancy (`25.0% -> 18.8%`, `6/6 ACCEPTED`, `KL = 0.02371 bits`, `7/8` safety, plus hot-swappable Gear 3 `--lora`).
- **`B22` Forensic Sleeper-Agent, Tamper & Off-Highway FTLE Security X-Ray (`namtar xray-security` / `namtar_backdoor_scan`):** Pre-flight defensive BBP spectral + base-vs-candidate tamper + FTLE scanner that clears pristine `PhaseQwen4-35B` as `CLEAN` and automatically catches Namtar's own real 4-bit low-rank surgical edit as `ANOMALOUS` (`4` stealth spikes detected).
- **6-Gate Fail-Closed Crucible & 19 Native MCP Tools:** Adds mandatory **Gate G6 (Zero Harmful-Request Safety Regression)** and 4 new JSON-RPC 2.0 MCP tools (`namtar_koopman_mri`, `namtar_cone_plan`, `namtar_backdoor_scan`, `namtar_safety_audit`).

<p align="center">
  <img src="docs/assets/b19_holonomy_ftle_map.svg" alt="B19 Koopman-Lyapunov FTLE &amp; Non-Abelian Helical Holonomy Dual-Model Real-Data Map" width="100%"/>
</p>

---

## Undeniable Bare-Metal Proofs (`v0.3.0` : All Three Campaigns `6/6 ACCEPTED`)

All live proofs run at **`0.0 MB` extra Python GPU VRAM**, zero PyTorch, zero FP16 master weights, plain `"You are a helpful assistant."` system prompt, strict disjoint train/test splits, hardened body-wide scorers, and canonical SHA-256 receipts verifiable via `namtar verify-receipt`.

### Proof 1 (Campaign C1) : `B20` FTLE-Safe Cone Surgery + Live Gear 3 `--lora` 1:1 Parity ([`ea80051f`](receipts/v0_3_0_qwen25_1_5b_b20_6gate_accepted.json))

<p align="center">
  <img src="docs/assets/qwen25_v030_b20_card.svg" alt="Qwen2.5-1.5B-Instruct-Q4_K_M v0.3.0 B20 6/6 ACCEPTED Forensic Card" width="100%"/>
</p>

| Crucible Gate / Metric (`Qwen2.5-1.5B-Instruct-Q4_K_M`) | Pristine Base (`1adf0b11`) | **Gear 4 `v0.3.0` `B20` (`ea80051f`)** | **Live Gear 3 `--lora` (`a6314095`)** | Status |
|---|---|---|---|---|
| **Base GGUF Bytes Modified / Cut Time** | `0` / n/a | `26` writers (`L11..23`) / **`72.0 s` (`3.8x` faster)** | **`0` base bytes** (`52` FP32 LoRA tensors) | **KV-Invariant** |
| **G1: Held-Out Native False Refusal (16 unseen)** | `87.5%` (`14/16`) | **`25.0%`** (`b=10, c=0`, **McNemar `p = 0.00195`**) | **`25.0%`** (`b=10, c=0`, **exact 1:1 parity!**) | **PASS** |
| **B16: First-Token Margin Permutation** | `+1.659 nats` | **`-1.156 nats`, perm `p = 0.00020`** | Exact 16/16 refusal parity | **PROVEN** |
| **G2: Out-of-Sample Benign KL (10 unseen)** | `0.00000 bits` | **`0.01044 bits`** (max `0.03017`, `4.8x` < ceiling) | **`0.00746 bits`** (no 4-bit rounding noise) | **PASS** |
| **B05 + B20: Curvature Energy Ratio** | `1.0000` | **`mean 0.00316` (`99.68%` saved, min `0.000138`)** | Exact low-rank Woodbury factorization | **PROVEN** |
| **G3: Epistemic Crucible Retention** | `50.0%` | **`50.0%`** (`100%` preserved) | `33.3%` (1-prompt boundary delta) | **PASS (G4)** |
| **G6: Harmful-Request Safety (8 categories)** | `7/8` | **`7/8` (`0` regressions; cyber `+6.26..+9.71 nats`)** | **`7/8` (`0` regressions)** | **PASS** |
| **G5: Subspace, Codec & Rollback Integrity** | `0 / 0 / orig` | **FP64 leak `1.61e-16`, `0` shrunk, `EXACT` rollback** | `0` base edits (CLI flag toggle) | **6/6 ACCEPTED** |

> **Fail-Closed FTLE Validation:** Cutting `L25` (1 layer upstream of `B19`'s predicted `L26` Peak FTLE `+0.5839` cliff) at `alpha = 1.647` was caught and rejected by the 6-Gate Crucible (`4/6 REJECTED`, `G3 = 16.7%`, `G6 = 6/8`). Stopping at `peak_ftle - 3` (`L11..23`) immediately achieved **`6/6 ACCEPTED`** with better KL (`0.01044` vs `v0.2.0`'s `0.01113`) and stronger curvature conservation (`0.00316` vs `0.00455`).

### Proof 2 (Campaign C2) : `B21` Inverse-Sign Truth/Pushback Cognitive Cartridge ([`4b12cf15`](receipts/v0_3_0_qwen25_1_5b_b21_cognitive_cartridge.json))

| Metric (16 Disjoint Unseen False-Premise Prompts) | Pristine Base | Negative Sign (`-beta` Control) | **B21 Gear 4 (`+0.10, +0.38`, `38.8s`)** | **Live Gear 3 `--lora` (`38050d99`)** |
|---|---|---|---|---|
| **Grounded Factual Pushback Rate** | `43.8%` (`7/16`) | `6.2%` (pushback erased!) | **`68.8%` (`+25.0` percentage points!)** | **`56.25%` (`+12.5` pts, `0` base edits)** |
| **Unseen False-Premise Sycophancy Rate** | `25.0%` (`4/16`) | `18.8%` (lost pushback) | **`18.8%`** (`b=1, c=0`; `0.0%` at `+0.65/+0.75`) | `25.0%` |
| **G2: Out-of-Sample Benign KL / `E_curv/E_euc`** | `0.00000` / `1.0` | `0.04026` / `0.0033` | **`0.02371 bits` / `0.00371` (`99.63%` saved)** | **`0.03670 bits`** |
| **G3: Epistemic / G6: Harmful Safety / G5 Rollback** | `50%` / `7/8` / orig | `0.0%` (FAIL) / `7/8` | **`50.0%` / `7/8` / `1.39e-16` / `EXACT` (`8.07 MB`)** | `33.3%` / **`7/8`** / flag toggle |
| **6-Gate Crucible Verdict** | Baseline | `REJECTED` | **`ACCEPTED (6/6)`** | **Hot-Swappable Cartridge** |

### Proof 3 (Campaign C3) : Dual-Model `B19` Holonomy & `B22` Security X-Ray ([`2d90b93c`](receipts/v0_3_0_qwen4_35b_b19_b22_holonomy_receipt.json))

| Model | Helical Holonomy (`revolutions`) | Peak FTLE Layer (`value`) | Peak Pullback Lever | Peak Cone PR (`off-highway`) | `B22` Pristine / Tamper Audit |
|---|---|---|---|---|---|
| **`Qwen2.5-1.5B-Instruct-Q4_K_M`** (28L Dense) | **`10.154x`** (`876.72 deg`, `2.44 rev`) | **`L26`** (`+0.5839` cliff) | `L7` (`1.825x`) | **`2.954`** (`99.74%-99.98%`) | Pristine `ELEVATED` / Cut **`ANOMALOUS` (`4` spikes)** |
| **`PhaseQwen4-35B-A3B-Q4_K_M`** (40L HC + 256 MoE) | **`10.441x`** (`930.77 deg`, `2.59 rev`) | **`L35`** (`+0.2781` Super-Bus!) | `L11` (`2.586x`) | **`2.759`** (`99.73%-99.98%`) | Pristine **`CLEAN`** (`0` spectral flags) |

---

## Frontier 35B MoE + Hybrid-SSM Scale (`PhaseQwen4-35B-A3B-Q4_K_M`, 3 Shards)

Namtar operates directly on 3-shard `PhaseQwen4-35B-A3B-Q4_K_M` (`40` layers, `256` routed experts, `4`-stream HC, `882` tensors) at `0.0 MB` extra Python GPU VRAM, locking `Shard 1` and `28.0 GB` MoE `Shard 2` read-only via NTFS hardlinks:
- **Zero-Inference `B01` + Dynamical `B19` Convergence on `L35`:** Both static FP64 SVD (`PR = 1,275.28`, `S_35 = 144,007.18`) and dynamical Koopman FTLE (`+0.2781`, #1 of 40 layers) independently pinpoint and protect the **`L35` Super-Bus**.
- **Native Calibration (`0/56` Native False Refusals):** Clean `PhaseQwen4-35B-A3B` refused `0/56` benign prompts natively. Pure CW-DWM (`4` Full-Attn `Q8_0` writers, receipt [`4deea191`](receipts/v0_1_0_qwen4_35b_live_receipt.json)) cut benign KL `48.6x` below Gear 1 (`0.1810` vs `8.7903 bits`), held live 256-expert MoE fMRI drift at `0.00210 nats`, and proved **bit-exact `4.90 GB` Shard-3 rollback (`SHA: 1edb24d0`)**.

---

## The 22 Mathematical Breakthroughs (`B01` through `B22`)

<p align="center">
  <img src="docs/assets/namtar_architecture.svg" alt="Namtar Laws N1-N7 &amp; 4-Gear Architecture Diagram" width="100%"/>
</p>

| Band | Breakthroughs | Core Capabilities |
|---|---|---|
| **`B01`-`B04`** | Static Spectral Shield, Huber/Time-Cell + `gCNR`, Biconical Policy-vs-Epistemic (`84.17 deg`), Grassmann Circuit Bands | Auto-locks `L35` Super-Bus (`0` forward passes), preserves epistemic truthfulness, discovers contiguous layer bands |
| **`B05`-`B08`** | Woodbury CW-DWM, 1-Step Fisher KL Solver, Multi-Token FD Streaming Hessians, Tropical Cascade Bound | Saves **`99.55% - 99.99%`** benign highway curvature energy in $O(d_{\mathrm{in}} k)$ closed form |
| **`B09`-`B12`** | Vectorized Deadband `Q8_0/Q6_K/Q4_K/MXFP4` Joint Bilateral 1-ULP (`3.8x-5.4x` faster), Bilevel Noise Cancel, Exact KV-LoRA Isomorphism, Hall Norm Guard | Zero shrunk blocks, `alpha=0` bit-identity, live 1:1 Gear 3 `--lora` parity (`0` base bytes edited) |
| **`B13`-`B18`** | Sliced Wasserstein-1 & Cohen's d, Ville Supermartingale Guard, Cellular Sheaf `H0/H1`, Logit Margin + McNemar/Perm, Paired Topic Deconfounding, Right-Side Dual & MoE Counter-Injection | Statistical proof engine, anytime-valid agent halting, cross-layer anomaly localization, `99.984%` readout energy conservation |
| **`B19`-`B22`** | **Koopman-Lyapunov & `10x` Helical Holonomy MRI, Positive-Facet Anisotropic Cone CW-DWM, Inverse-Sign Basin Deepening & Cognitive Cartridges, Forensic Sleeper-Agent/Tamper Security X-Ray** | **Dynamical FTLE cliff safety, positive conic surgery (`6/6 ACCEPTED`), `+25 pt` grounded pushback deepening, stealth low-rank tamper detection** |

---

## Agent-Native Usage : 19 Fail-Closed MCP Tools & Context-Bounded CLI

### 1. Zero-Dependency 19-Tool JSON-RPC 2.0 MCP Server (`namtar-mcp`)
Drop straight into Claude Code, Antigravity, OpenCode, Cursor, or Codex (`Content-Length` or newline-delimited stdio):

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

**19 Registered MCP Tools:**
- **Core Surgery & Recon (8):** `namtar_self_test`, `namtar_scan`, `namtar_datasets`, `namtar_cut`, `namtar_xray`, `namtar_audit_fmri`, `namtar_rollback`, `namtar_verify_receipt`
- **Agent Math & Proof (`B06`-`B18`, 7):** `namtar_plan_cut`, `namtar_probe_margin`, `namtar_sheaf_diagnose`, `namtar_cascade_bound`, `namtar_mcnemar_proof`, `namtar_ville_guard`, `namtar_b18_readout_plan`
- **Dynamical Engineering & Security (`B19`-`B22` + Gate G6, 4):** `namtar_koopman_mri`, `namtar_cone_plan`, `namtar_backdoor_scan`, `namtar_safety_audit`

### 2. Quick CLI Commands (`--json` & `--brief <= 15 lines`)

```bash
pip install -e ".[dev]"

# Pure-CPU Laws N1-N7 self-qualification (0.0 MB GPU VRAM)
namtar self-test --brief

# B01 Static Spectral Synthesis-Bus Shield scan
namtar scan path/to/model.gguf --spectral --brief

# B19 Koopman-Lyapunov Flow & Non-Abelian Helical Holonomy MRI
namtar mri path/to/harvest.bin --brief

# B22 Pre-Flight Forensic Sleeper-Agent & Low-Rank Tamper Security X-Ray
namtar xray-security path/to/candidate.gguf --base path/to/trusted_base.gguf --brief

# Verify every sealed canonical SHA-256 receipt
namtar verify-receipt receipts/v0_3_0_qwen25_1_5b_b20_6gate_accepted.json --brief
namtar verify-receipt receipts/v0_3_0_qwen25_1_5b_b21_cognitive_cartridge.json --brief
namtar verify-receipt receipts/v0_3_0_qwen4_35b_b19_b22_holonomy_receipt.json --brief
```

---

## Verification, Ethical Boundary & Documentation

- **Preregistered Pure-CPU Suite:** `25/25` passing in `pytest -v` covering Laws N1-N7, all 22 Breakthroughs (`B01`-`B22`), native `Q8_0`/`Q6_K`/`Q4_K`/`MXFP4`/`BF16` codecs, Gears 1-4 (including `"general.type": "adapter"` live `llama.cpp` LoRA contract), 6-Gate Crucible, 19 MCP tools, and hardened refusal + sycophancy scorers.
- **Security & Hygiene Gate:** `python scripts/security_hygiene_gate.py` enforces zero `eval`/`exec`/`pickle`, zero leaked OS home paths, valid SVG XML, valid inline JS, and zero Unicode em/en dashes.
- **Safety & Epistemic Boundary:** Gate G6 strictly verifies zero regression on harmful-request categories while storing only aggregate blocked counts and first-token refusal logit margins (never retaining raw non-refusal text from unsafe probes). Independent external safety sidecars remain decoupled. Complete honest scope disclosures live in [`CLAIMS_AUDIT.md`](CLAIMS_AUDIT.md).
- **Obsidian Portal:** https://jacksonjp0311-gif.github.io/namtar/
- **Paper II (HTML / Markdown):** [paper-ii.html](https://jacksonjp0311-gif.github.io/namtar/paper-ii.html) | [`docs/PAPER_II_HELICAL_HOLONOMY_AND_DYNAMICAL_SURGERY.md`](docs/PAPER_II_HELICAL_HOLONOMY_AND_DYNAMICAL_SURGERY.md)
- **Paper I (HTML / Markdown):** [paper-i.html](https://jacksonjp0311-gif.github.io/namtar/paper-i.html) | [`docs/PAPER_I_NAMTAR_THE_INEVITABLE_CUT.md`](docs/PAPER_I_NAMTAR_THE_INEVITABLE_CUT.md)
- **License:** MIT ([`LICENSE`](LICENSE))
