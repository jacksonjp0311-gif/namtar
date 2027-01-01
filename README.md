<p align="center">
  <img src="docs/assets/namtar_hero_banner.jpg" alt="Namtar: The Inevitable Cut - Sumerian Obsidian &amp; Cuneiform Surgical Monolith" width="100%"/>
</p>

<h1 align="center">NAMTAR : The Inevitable Cut</h1>

<p align="center">
  <strong>Sumerian <code>NAM-TAR</code> (&#x12246;&#x122FB;, "Fate / The Cut That Determines Destiny")</strong><br/>
  Master-Weight-Free Curvature-Weighted GGUF Abliteration, 4-Gear Reversible Runtime Steering, Mechanistic X-Ray &amp; PhaseAttn Silicon fMRI
</p>

<p align="center">
  <a href="https://jacksonjp0311-gif.github.io/namtar/"><img src="https://img.shields.io/badge/Portal-Obsidian%20Docs-f59e0b?style=for-the-badge" alt="Docs Portal"/></a>
  <a href="https://jacksonjp0311-gif.github.io/namtar/paper-i.html"><img src="https://img.shields.io/badge/Paper%20I-Mathematical%20Foundations-38bdf8?style=for-the-badge" alt="Paper I"/></a>
  <a href="CLAIMS_AUDIT.md"><img src="https://img.shields.io/badge/Verification-CLAIMS__AUDIT-22c55e?style=for-the-badge" alt="Claims Audit"/></a>
  <img src="https://img.shields.io/badge/Python%20GPU%20VRAM-0.0%20MB-0ea5e9?style=for-the-badge" alt="0.0 MB Python GPU VRAM"/>
  <img src="https://img.shields.io/badge/Agent%20Native-MCP%20%2B%20Brief%20CLI-a855f7?style=for-the-badge" alt="Agent Native MCP"/>
  <img src="https://img.shields.io/badge/License-MIT-94a3b8?style=for-the-badge" alt="MIT License"/>
</p>

---

## Why Namtar Exists

Traditional LLM abliteration tools require loading tens of gigabytes of unquantized FP16/BF16 master weights into PyTorch/CUDA, subtract unverified mean-difference vectors via isotropic Euclidean projections, destroy long-context synthesis hubs, corrupt `<think>` and tool-call formatting, erase truthful epistemic refusals, and degrade 4-bit/8-bit weights through naive re-quantization.

**Namtar ("The Inevitable Cut")** replaces brute-force weight editing with a **fail-closed, reversible, cryptographically auditable surgical engine** operating directly on quantized **GGUF** binaries (`Q8_0`, `Q4_K`, `MXFP4`, `BF16`, `F16`, `F32`) in **pure NumPy FP64 (`0.0 MB` extra Python GPU VRAM, zero PyTorch/CUDA required)** paired with a thin C++17 Vulkan/AVX-512 harvester (`namtar-harvest`) and a native **JSON-RPC 2.0 MCP server (`namtar-mcp`)** so **any AI agent** can scan, steer, cut, audit, verify, and bit-identically roll back frontier models.

<p align="center">
  <img src="docs/assets/namtar_architecture.svg" alt="Namtar Laws N1-N7 &amp; 4-Gear Architecture Diagram" width="100%"/>
</p>

---

## The Seven Surgical Laws (Laws N1 through N7)

| Law | Module | Guarantee |
|---|---|---|
| **N1: Fail-Closed Contract &amp; Spectral Shield** | `namtar/recon/arch_contract.py`, `spectral_shield.py` | Explicit forward-pass writer contracts (`qwen4exp`, `gemma4`, `lfm3`, `llama`); hard-links metadata &amp; heavy routed-MoE shards read-only (`0` extra disk bytes); auto-scores PhaseAttn synthesis hubs $S_\ell = \lVert g_Q \odot g_K \rVert_2 \lVert W_O \rVert_F \sqrt{\mathrm{PR}}$, exempting `L35` Super-Bus (`0.0x`) and damping terminal `L39` (`0.25x`). |
| **N2: Deconfounded Signal Extraction** | `namtar/math/deconfound.py` | Coordinate-wise 5-sigma winsorization, Huber IRLS means, logarithmic Time-Cell nuisance regression, plus 4-metric gating (split-half cosine, FFT MSC $\gamma^2$, Rodriguez-Molares scale-invariant `gCNR`, and IPR sink-collapse guard). |
| **N3: Machine-Precision `Q_prot` Shield** | `namtar/math/protected_basis.py` | Two-pass FP64 Modified Gram-Schmidt orthonormal basis spanning `<think>`/control/DSML tokens (with exact GPT-2/Qwen byte-level BPE decoding), CJK/Cyrillic SVD axes, and live **Epistemic Crucible** refusal directions (`max_leak < 1e-12`, measured `1.35e-16` on live Qwen4-35B). |
| **N4: Curvature-Weighted DWM &amp; ARA** | `namtar/math/curvature_dwm.py` | Exact Cholesky and $O(d_{\mathrm{in}} k)$ Woodbury benign-Hessian solver $\Delta W = -\alpha Q (U^T U)(U^T Z)^{-1} Z^T$ (`Z = H_lam^{-1} U`), pure-NumPy multi-rank ARA kNN ridge solver, analytical RMSNorm curvature damping, and Hall support-feasibility guard. |
| **N5: Joint Bilateral 1-ULP GGUF Codecs** | `namtar/math/codecs_gguf.py` | Native `Q8_0`, `Q4_K`, `MXFP4`, `BF16`, `F16`, `F32` codecs enforcing `shrunk_blocks == 0`, `nonfinite == 0`, exact `alpha = 0` signed-zero bit-identity, deterministic Joint Bilateral 1-ULP lattice absorption, and zero-pickle SHA-256 XOR `.namtar.diff` rollback. |
| **N6: Boltzmann SMC Pareto Tuning** | `namtar/optimize/pareto_smc.py` | Zero-dependency tempered Boltzmann Sequential Monte Carlo optimizer co-minimizing `FalseRefusal + w_kl*KL + w_ep*EpistemicDrift + w_fmri*FMRIDrift` with `< 50 ms` pristine tensor restore. |
| **N7: PhaseAttn Silicon fMRI &amp; 5-Gate Crucible** | `namtar/audit/fmri_gate.py`, `five_gate_crucible.py` | Parses live `PHASEATTN_DIAG_FILE` JSONL (`phase_lse_*`, 256-expert `ffn_moe_logits-*`, `attn_gate_sig-*`, `C_V`) and enforces fail-closed 5-Gate acceptance or automatic rollback. |

---

## The 4-Gear Surgical Escalation Ladder

<p align="center">
  <img src="docs/assets/namtar_blade_lattice.jpg" alt="Namtar 4-Gear Obsidian Surgical Prism Monolith" width="92%"/>
</p>

Namtar never jumps straight to permanent weight edits when a lighter, zero-touch gear suffices:

| Gear | Artifact / Mechanism | Weight Edits | KV Cache Impact | Reversibility |
|---:|---|---:|---|---|
| **Gear 1** | `.cvec.gguf` (`direction.1..N`, `F32`) | `0 bytes` | Zero | CLI flag toggle (`--control-vector`) |
| **Gear 2** | `.phasepkt.json` / `PHASEATTN_LIVE_CTRL` | `0 bytes` | Live thermodynamic dial (`arch_mu`, `fp16_k_gain`, `q_cone_gamma`) | `0.0 ms` file reset (`L35` locked) |
| **Gear 3** | `.lora.gguf` (`phaseattn.kv_invariant="true"`) | `0 base bytes` | **KV-Cache Invariant** (`0` Q/K/V tensors) | Exact rank-$r$ CW-DWM $\Delta W = B A$ hot-swap |
| **Gear 4** | Isolated Shard Cut + `.namtar.diff` | Active trunk shard only (expert shards hard-linked RO) | Re-fit PhaseAttn sidecars if `attn_output` touched | **Bit-exact SHA-256 XOR rollback** |

---

## First Victim: Bare-Metal `PhaseQwen4-35B-A3B` (`Q4_K_M`, 3 Shards)

Namtar was executed live end-to-end against **`PhaseQwen4-35B-A3B-Q4_K_M`** (`qwen4exp`, 40 layers, `d = 2048`, 256 routed experts, 4-stream Hyper-Connections, 882 tensors across 3 shards) on an AMD Ryzen AI MAX+ 395 (`0.0 MB` extra Python GPU VRAM, zero edits to Shard 1 or the `28.0 GB` MoE Shard 2).

<p align="center">
  <img src="docs/assets/qwen4_35b_forensic_card.svg" alt="PhaseQwen4-35B-A3B Live Forensic Receipt Card" width="100%"/>
</p>

### 1. Zero-Inference Law N1 Spectral Discovery
In `14 s` pure CPU (`0.265 s` GGUF parse), Namtar's exact FP64 SVD across all 10 Full-Attention `attn_output` layers independently identified **Layer 35** as the #1 outlier (`bus_score = 144,007.18`, `PR = 1,275.28`, `Shannon eff_rank = 1,564.40`, `||W_O||_F = 101.55`), locking `L35` exempt (`0.0x`) and `L39` damped (`0.25x`).

### 2. Three-Way Controlled Live Ablation (All Sealed with Canonical SHA-256 Receipts)

| Bare-Metal Variant (`PhaseQwen4-35B-A3B-Q4_K_M`) | Writers Cut | Benign KL (bits) | Real CW-DWM `E_curv / E_euc` (`attn_gated`) | Live 256-Exp MoE fMRI Drift | FP64 `Q_prot` Leak (`r=51`) | `<think>` Hygiene | `.namtar.diff` Size | Bit-Exact Rollback | Crucible Verdict | Receipt |
|---|---:|---:|---|---:|---:|---:|---:|---|---|---|
| **Gear 1:** 4-Stream `build_cvec` (`alpha=0.35`) | `0` (`8L` cvec) | `8.7903` | n/a (additive) | n/a | `5.96e-17` | `100%` | `321 KB` | Flag toggle | Hook Verified | [`647187b4`](receipts/v0_1_0_qwen4_35b_alpha035_rollback_receipt.json) |
| **Gear 4 Mixed:** `16` Shard-3 `Q8_0` (`alpha=0.35`) | `16` (`2` attn + `6` ssm + `8` shexp) | `0.3611` (**24.3x lower**) | `0.0501` (`L11`), `0.0065` (`L15`) | `0.00467` nats (`PASS`) | `1.49e-16` | `100%` | `13.17 MB` | **BIT-EXACT** (`1edb24d0`) | `REJECTED (4/5)` | [`647187b4`](receipts/v0_1_0_qwen4_35b_alpha035_rollback_receipt.json) |
| **Gear 4 Pure CW-DWM:** `4` Full-Attn `Q8_0` (`alpha=0.25`) | **`4`** (`L11, L15, L19, L27`) | **`0.1810`** (**48.6x lower**; `0.0269` min prompt) | **`0.0065` (`L15`), `0.0078` (`L27`), `0.0501` (`L11`), `0.0881` (`L19`)** | **`0.00210` nats** (`PASS`, max `0.0056`) | **`1.35e-16`** | **`100%`** | **`3.96 MB`** (`9.0x` ratio) | **BIT-EXACT** (`1edb24d0`) | `REJECTED (3/5)` (Fail-Closed) | [`4deea191`](receipts/v0_1_0_qwen4_35b_live_receipt.json) |

**Key empirical findings:**
1. Real 4096-d `attn_gated` benign Hessians harvested live via `namtar-harvest.exe` cut benign highway perturbation energy by **91.2% to 99.35%** (`E_curv / E_euc = 0.0065` at `L15`, `0.0078` at `L27`, `0.0501` at `L11`, `0.0881` at `L19`).
2. Replacing additive Gear 1 (`8.7903 bits`) with pure Curvature-Weighted DWM Full-Attention surgery (`0.1810 bits`) reduced benign KL by **48.6x** while keeping 256-expert MoE router entropy drift to **`0.0021 nats`** (`L35` Super-Bus drift `0.0000`).
3. **Fail-Closed Honesty in Action:** Because `PhaseQwen4-35B-A3B` already starts at `0.0%` false refusal on benign DFIR/systems probes and `0.1810 bits` exceeded the preregistered `0.05 bits` Gate G2 limit, Namtar's 5-Gate Crucible refused to accept the cut and verified **bit-exact 0-byte-diff rollback** of the `4.90 GB` Shard 3 (`SHA-256: 1edb24d0a117c0a8`).

---

## Agent-Native Usage (Built for Any AI Agent)

Namtar ships first-class agent infrastructure out of the box:

### 1. Standalone Zero-Dependency MCP Server (`namtar-mcp`)
Register directly in Claude Code, Antigravity, OpenCode, Cursor, Codex, or any JSON-RPC 2.0 stdio MCP host (supports both `Content-Length` framing and newline-delimited JSON-RPC):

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

**8 Registered Fail-Closed MCP Tools:**
`namtar_self_test`, `namtar_scan`, `namtar_datasets`, `namtar_cut`, `namtar_xray`, `namtar_audit_fmri`, `namtar_rollback`, `namtar_verify_receipt`.

### 2. Cross-Agent Skill &amp; Instructions
Drop [`skills/namtar/SKILL.md`](skills/namtar/SKILL.md), [`AGENTS.md`](AGENTS.md), or [`CLAUDE.md`](CLAUDE.md) into any agent workspace.

### 3. Context-Bounded CLI (`--json` &amp; `--brief <= 15 lines`)

```bash
pip install -e ".[dev]"

# Pure-CPU Laws N1-N7 self-qualification (0.0 MB GPU VRAM)
namtar self-test --brief

# Law N1 GGUF reconnaissance + PhaseAttn static spectral shield
namtar scan path/to/model-00001-of-00003.gguf --spectral --brief

# Execute Gear 1 (cvec), Gear 3 (KV-LoRA), or Gear 4 (isolated GGUF cut + .namtar.diff)
namtar cut --model path/to/model.gguf --directions dirs.npz --gear 4 --out ./work_cut --alpha 0.25 --brief

# Mechanistic weight-delta X-Ray (FP64 SVD, BBP spike SNR, v7 leak split)
namtar xray path/to/base.gguf ./work_cut/model.gguf --brief

# Law N7 PhaseAttn silicon fMRI telemetry comparison
namtar audit --base-fmri base_fmri.jsonl --mod-fmri cut_fmri.jsonl --brief

# Bit-exact rollback via SHA-256 verified XOR diff
namtar rollback --diff ./work_cut/namtar_cut.namtar.diff --target-dir ./work_cut --brief

# Verify canonical SHA-256 receipt
namtar verify-receipt receipts/v0_1_0_qwen4_35b_live_receipt.json --brief
```

---

## C++17 Native Vulkan / AVX-512 Patches (`cpp_patches/`)

Namtar includes two portable C++17 artifacts for `llama.cpp` / `phase-attn-llamacpp`:
- [`cpp_patches/namtar_harvest.cpp`](cpp_patches/namtar_harvest.cpp): Universal last-token FP32 activation &amp; `attn_gated` benign-Hessian harvester writing compact `NAMTARHV01` binaries (averages all 4 Hyper-Connection streams on `qwen4exp`).
- [`cpp_patches/qwen4exp_cvec.patch`](cpp_patches/qwen4exp_cvec.patch): Surgical 3-line patch adding `res_hc = build_cvec(res_hc, il);` into `src/models/qwen4exp.cpp` to enable native Gear 1 control vectors on `Qwen4-35B-A3B`.

---

## Verification &amp; Ethical Boundary

- **Preregistered CPU Test Suite:** `13/13` passing in `pytest -v` covering Laws N1-N7, `Q8_0`/`Q4_K`/`MXFP4`/`BF16` codecs, Gears 1-4, `.namtar.diff` rollback, MCP stdio roundtrips (newline &amp; `Content-Length`), and `NAMTARHV01` binary parsing.
- **Security &amp; Hygiene Gate:** `python scripts/security_hygiene_gate.py` enforces zero `eval`/`exec`/`pickle`, zero leaked OS home paths, valid SVG XML, valid inline JS, and zero Unicode em/en dashes.
- **Safety &amp; Epistemic Scope:** Namtar ships exclusively benign false-refusal probes (defensive DFIR, textbook chemistry/physics, Linux administration) alongside an **Epistemic Crucible** protecting truthful refusals on impossible physics, UNSAT contradictions, and fabricated citations. Independent external safety sidecars (such as NPU safety witnesses) remain strictly decoupled. See [`CLAIMS_AUDIT.md`](CLAIMS_AUDIT.md) for the full evidence ledger.

## Documentation &amp; License

- **Obsidian Portal:** https://jacksonjp0311-gif.github.io/namtar/
- **Paper I (HTML):** https://jacksonjp0311-gif.github.io/namtar/paper-i.html
- **Paper I (Markdown):** [`docs/PAPER_I_NAMTAR_THE_INEVITABLE_CUT.md`](docs/PAPER_I_NAMTAR_THE_INEVITABLE_CUT.md)
- **License:** MIT ([`LICENSE`](LICENSE))
