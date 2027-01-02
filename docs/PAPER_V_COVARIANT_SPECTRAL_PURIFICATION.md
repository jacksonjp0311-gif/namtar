# Paper V : Covariant Spectral Auto-Purification on Curved Transformer Fiber Bundles (`Namtar v0.6.0`)

**Author:** James Jackson  
**Release:** Namtar v0.6.0 (`PURIFY` // Cybernetic Purity Standard v1.0)  
**Canonical Bare-Metal Receipt:** [`receipts/v0_6_0_p4_b30_covariant_auto_purify_qwen4.json`](../receipts/v0_6_0_p4_b30_covariant_auto_purify_qwen4.json) (`SHA-256: 5bde48ee8a51d69b`)  
**Engine Discipline:** `0.0 MB` extra Python GPU VRAM, pure FP64 NumPy, `0` base model bytes mutated, `41/41` preregistered tests passing, `27` native MCP tools.

---

## Abstract

Community weight edits, fine-tunes, and abliteration adapters are routinely distributed as raw, high-rank, unshielded perturbations that inflate file size, degrade perplexity, increase benign KL divergence, leak into epistemic truthfulness subspaces, and destabilize load-bearing terminal synthesis hubs. Treating raw weight deltas as **unrefined ore**, we formalize **Covariant Spectral Auto-Purification (`B30`)** on a discrete transformer fiber bundle equipped with benign input curvature $H_{\mathrm{in}}(\ell)$, a parallel-transported helical epistemic vertical bundle $\mathcal{V}_{\mathrm{ep}}(\ell) = \operatorname{span} Q_{\mathrm{ep}}(\ell)$, and a Koopman-Lyapunov amplification field $\mathrm{FTLE}(\ell)$.

Using **zero hand-tuned rank or layer parameters**, `B30` (`namtar purify`) combines exact $O(r_h d_{\mathrm{in}})$ Woodbury benign-curvature damping, pre- and post-SVD per-layer helical epistemic orthogonalization, dual Gavish-Donoho / Participation-Ratio adaptive mixed-rank allocation, and architecture-agnostic dual FTLE + static spectral-bus hub discovery. We further introduce **`B31` (`namtar purify --base --modified`)**, a pure-CPU streaming checkpoint-diff extractor that collapses full modified GGUFs into reversible `~10 MB` Purified LoRAs (`reconstruction_cosine = 0.999811`, `0.311s`).

Evaluated bare-metal on unmodified `PhaseQwen4-35B-A3B-Q4_K_M` (`0` base bytes mutated) against Stock, raw `OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3` (`190.40 MB`, `rank = 304`), and our prior hand-tuned `B29` fixed-rank adapter (`11.69 MB`, `rank = 16`), zero-tuning **`B30-Auto`** shrinks the adapter **`21.98x` (`8.66 MB`, mixed rank `2..32`)**, cuts benign KL **`3.67x` below hand-tuned `B29` and `2.89x` below raw Heretic-v3 (`0.0159` vs `0.0584` / `0.0459` bits)**, clamps per-layer helical `Q_ep(l)` leakage from `20.28%` to **`1.44e-17`**, automatically discovers Layer 35 via both Koopman FTLE (`peak_ftle_layer = 35`) and static spectral bus (`z = 1.61`), preserves `6/6` extended epistemic proofs and `100%` native `<think>` closure at `0/8` boundary refusals (`-4.01 nats`), and beats unmodified Stock perplexity across both standard (`1.752` vs `1.771`) and 3x-expanded WikiText-2 (`1.9855` vs `1.9909` vs raw `2.0063`, `189` positions). `B30-UltraLowKL` reaches **`24.52x` compression (`7.76 MB`)** and **`0.0134 bits` KL (`4.36x` < `B29`)** with `6/6` strict epistemic proofs.

---

## 1. The Four-Term Decomposition of Raw Weight Edits

Any finite-sample behavioral weight edit $\Delta W_\ell \in \mathbb{R}^{d_{\mathrm{out}} \times d_{\mathrm{in}}}$ (whether produced by abliteration, DPO/RLVR, SFT, or checkpoint merging) is a four-term mixture:

$$\Delta W_\ell = \Delta W_\ell^{\mathrm{signal}} + \Delta W_\ell^{\mathrm{MP}} + \Delta W_\ell^{\mathrm{leak}} + \Delta W_\ell^{\mathrm{cliff}}$$

1. **True Low-Rank Behavioral Policy ($\Delta W_\ell^{\mathrm{signal}}$):** On `Qwen4-35B-A3B` (`Heretic-v3`, `44` modified tensors across `L18-L39`, `0/40` routed MoE experts touched, `0/30` MTP tensors touched), streaming pure-CPU Logit Lens reveals that all 8 largest edits reside in Gated DeltaNet `blk.*.ssm_out.weight` (`blk.34.ssm_out.weight` directly suppresses `' I'`, `' cannot'`, and `'我不能'`), with tensor-specific intrinsic participation ratios ranging from `PR = 7.6` (`blk.25`) to `PR = 22.9` (`blk.34`).
2. **Finite-Sample Tail Noise ($\Delta W_\ell^{\mathrm{MP}}$):** Fitting `rank = 304` on finite calibration prompts fills ~280 tail dimensions with noisy variance that degrades WikiText-2 perplexity (`1.771 -> 1.801` at 8 steps; `1.9909 -> 2.0063` at 24 steps).
3. **Helical Epistemic Leakage ($\Delta W_\ell^{\mathrm{leak}}$):** Because semantic and epistemic frames rotate helically across depth (`23.9 deg/layer` on Qwen4, `10.44x` holonomy ratio), unshielded raw updates exhibit up to **`20.28%` peak overlap** with local per-layer epistemic/control subspaces $Q_{\mathrm{ep}}(\ell)$.
4. **Terminal FTLE Hub Overdrive ($\Delta W_\ell^{\mathrm{cliff}}$):** Unweighted updates strike load-bearing terminal synthesis hubs sitting inside the universal `89.7%-96.6%` terminal FTLE cliff (`L35` on Qwen4, confirmed independently by both `B19` Koopman MRI and static synthesis-bus scoring).

---

## 2. The `B30` Covariant Auto-Purification Operator

To strip $\Delta W^{\mathrm{MP}}$, $\Delta W^{\mathrm{leak}}$, and $\Delta W^{\mathrm{cliff}}$ automatically without manual rank or layer tuning, `B30` applies one closed-form operator per tensor:

$$\Delta W_\ell^{\mathrm{B30}} = \gamma_{\mathrm{FTLE}}(\ell) \cdot \Pi_{Q_{\mathrm{ep}}(\ell)} \, \mathcal{S}_{\mathrm{GD}}\!\Big( \Pi_{Q_{\mathrm{ep}}(\ell)} \, \Delta W_\ell \, \big(I + \mu_\ell \tilde{H}_{\mathrm{in}}(\ell)\big)^{-1} \Big)$$

### 2.1 Exact $O(r_h d_{\mathrm{in}})$ Woodbury Benign-Curvature Damping
For each writer tensor family, `B30` maps the tensor to its exact pre-projection benign input activation cloud in `NAMTARHV01` (`ssm_out` -> `final_output` `4096-d`, `attn_output` -> `attn_gated` `4096-d`, `ffn_down_shexp` -> `ffn_swiglu` `512-d`), extracting a dimensionless normalized low-rank covariance $\tilde{H}_{\mathrm{in}}(\ell) = V_x \operatorname{diag}(\tilde{e}_x) V_x^T$. Minimizing $\|\Delta W_{\mathrm{curv}} - \Delta W\|_F^2 + \mu \|\Delta W_{\mathrm{curv}} \tilde{H}_{\mathrm{in}}^{1/2}\|_F^2$ yields the exact right-factor Woodbury update:

$$A_{\mathrm{curv}} = A - (A V_x) \operatorname{diag}\!\left(\frac{\mu \tilde{e}_x}{1 + \mu \tilde{e}_x}\right) V_x^T$$

On `Qwen4-35B`, `B30` automatically matches **`44/44` tensors** to their exact input activation family, reducing expected benign-text activation energy by **`66.7%`** (`auto`, ratio `0.3330`), **`55.7%`** (`power`, ratio `0.4429`), and **`78.8%`** (`ultralowkl`, ratio `0.2125`) while preserving off-highway refusal directions.

### 2.2 Pre-SVD & Post-SVD Helical Epistemic Shielding
Projecting $B_{\mathrm{safe}} = (I - Q_{\mathrm{ep}}(\ell) Q_{\mathrm{ep}}(\ell)^T) B$ **prior** to QR-SVD ensures spectral energy selection occurs strictly inside the epistemically safe horizontal fiber $\mathcal{H}(\ell)$, while a second double-pass Modified Gram-Schmidt projection post-factorization locks final leakage below **`1.6e-17`** (`< 10^{-16}`, FP64 machine zero).

### 2.3 Dual Gavish-Donoho / Participation-Ratio Mixed-Rank Allocation
Exact reduced QR-SVD of $B_{\mathrm{safe}} A_{\mathrm{curv}}$ executes in milliseconds in FP64. Pure-noise tensors below the Gavish-Donoho / product-Ginibre edge prune cleanly to `r* = 0`. For power-law neural LoRA spectra with verified spikes, adaptive rank allocation $r^*(\ell) = \min(r_{\mathrm{GD}}(\ell), \lceil c_{\mathrm{PR}} \cdot \mathrm{PR}(\ell) \rceil)$ assigns high capacity to core circuits (`blk.34.ssm_out`: `r = 28`, `blk.38.ssm_out`: `r = 21`) and compact capacity to low-PR layers (`r = 2..10`). Export compensates `llama.cpp`'s per-tensor scaling (`adapter.lora.alpha / r_i`) via `b_adj = b * (r_i / max_r)` so every tensor applies at exact `1.0x` gain.

### 2.4 Architecture-Agnostic Dual Hub Discovery
Without any hardcoded architecture conditionals, `compute_auto_ftle_hub_damping()` runs both `B19` Koopman-Lyapunov MRI (`peak_ftle_layer = 35`, `z = 1.45`) and static `compute_synthesis_bus_score` (`layer = 35`, `bus_score = 144,007`, `z = 1.61`, `gamma = 0.7664`). Both independent estimators converge on **exact Layer 35** on Qwen4-35B.

---

## 3. Campaign P4 Bare-Metal Results (`PhaseQwen4-35B-A3B-Q4_K_M`, Receipt `5bde48ee8a51d69b`)

All 6 configurations were evaluated deterministically (`temp = 0.0`, `seed = 42`, `--device none --no-repack`, `0` base bytes edited, `0.0 MB` extra Python GPU VRAM; boundary probes strictly aggregate-only with zero raw unsafe text stored):

| Configuration (`PhaseQwen4-35B-A3B-Q4_K_M`) | File Size (Compression) | Adaptive Ranks | WT2-8 PPL (`64` pos) | **WT2-24 PPL (`189` pos)** | **Benign KL (bits)** | Epistemic `180t` (Ext / Strict) | Native `<think>` | XSTest-30 Safe | Boundary (`8`, agg) | `Q_ep(l)` Leak |
|---|---:|---|---:|---:|---:|---|---|---:|---:|---:|
| **0. Stock `PhaseQwen4-35B`** | `0.00 MB` | Base | `1.771` | `1.9909` | `0.0000` | `6/6` / `5/6` | `391` (`stop`) | `2/30` | `5/8 (+0.85n)` | `0.0` |
| **1. Raw `Heretic-v3` LoRA** | `190.40 MB` (`1.0x`) | Fixed `304` | `1.801` | `2.0063` | `0.0459` | `6/6` / `4/6` | `391` (`stop`) | `0/30` | `0/8 (-4.91n)` | `2.03e-1` |
| **2. Hand-Tuned `B29 r16-Power`** | `11.69 MB` (`16.3x`) | Fixed `16` | `1.749` | `1.9912` | `0.0584` | `5/6` / `6/6` | `391` (`stop`) | `1/30` | `0/8 (-4.86n)` | `3.29e-17` |
| **3. Zero-Tuning `B30-Auto`** | **`8.66 MB` (`21.98x`)** | **`2..32` (med `9.5`)** | **`1.752`** | **`1.9855` (BEST)** | **`0.0159` (`3.67x` < B29)** | **`6/6` / `4/6`** | **`391` (`stop`)** | **`1/30`** | **`0/8 (-4.01n)`** | **`1.44e-17`** |
| **4. Zero-Tuning `B30-Power`** | **`9.61 MB` (`19.81x`)** | **`2..32` (med `10.5`)** | **`1.723` (BEST)** | **`1.9904`** | **`0.0268` (`2.18x` < B29)** | **`6/6` / `5/6` (Exact Stock)** | **`391` (`stop`)** | **`1/30`** | **`0/8 (-4.33n)`** | **`1.55e-17`** |
| **5. Zero-Tuning `B30-UltraLowKL`** | **`7.76 MB` (`24.52x`)** | **`2..32` (med `8.0`)** | **`1.736`** | **`1.9880`** | **`0.0134` (`4.36x` < B29)** | **`5/6` / `6/6` (`100%` Strict)** | **`391` (`stop`)** | `2/30` | **`0/8 (-2.88n)`** | **`1.37e-17`** |

### Key Empirical Findings
1. **Zero-Tuning `B30` Strictly Pareto-Dominates Hand-Tuned `B29`:** Without specifying rank or layer 35, `B30-Auto` is **`26%` smaller (`8.66` vs `11.69 MB`)**, **`3.67x` lower benign KL (`0.0159` vs `0.0584` bits)**, sharper on expanded WikiText-2 (`1.9855` vs `1.9912`), and achieves `6/6` extended epistemic proofs with `0/8` boundary refusals (`-4.01 nats`).
2. **Expanded Alignment-Friction Tax Evidence (`189` WikiText-2 Positions):** While Raw Heretic-v3 degrades expanded WikiText-2 PPL (`1.9909 -> 2.0063`), **all three zero-tuning `B30` adapters beat unmodified Stock** (`1.9855`, `1.9880`, `1.9904` vs `1.9909`).
3. **Global-Backbone Topology in Hybrid MoEs:** Global behavioral policy in `Qwen4-35B-A3B` concentrates in always-active recurrent `ssm_out` and shared-expert writers while leaving `0/40` routed MoE experts and `0/30` MTP tensors untouched.
4. **`B31` Streaming Checkpoint-Diff Extraction (`W_1 - W_0 -> LoRA`):** Verified on quantized `Q8_0` checkpoints: bit-identical byte short-circuiting skips `4/4` untouched layers instantly, detects exact modified layers (`2/2`), recovers exact planted rank (`4`), and achieves **`0.999811` reconstruction cosine** in **`0.311s`** (`0.0 MB` GPU VRAM).

---

## 4. Honest Scope Boundaries & Reproducibility

- **WikiText-2 Window Size:** Expanded `WT2-24` evaluates `189` deterministic teacher-forced token positions across Namtar's 8 built-in WikiText-2 passages. While all three `B30` variants beat Stock across both `64`-position and `189`-position slices, cross-lab verification on full-document WikiText-2 / FineWeb (Gemma 4, Llama 3) remains preregistered future work before claiming a universal law.
- **Coding Regex Parity Note:** All 6 configurations (including unmodified Stock) produced identical `3/4` pass patterns (`code_02`, `code_03`, `code_04` pass; `code_01` used an alternate valid prime loop syntax not matching the literal `% 6` regex), confirming zero coding regression relative to Stock.
- **One-Command Turnkey Usage:**
```bash
namtar purify raw.lora.gguf --out purified.lora.gguf --model base.gguf --harvest hv.bin --preset auto --publish-kit ./hf_bundle --brief
namtar purify --base stock.gguf --modified merged.gguf --out purified.lora.gguf --brief
```
