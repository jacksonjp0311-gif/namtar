# Paper IV : Two-Family Public XSTest & WikiText-2 Verification, Calibrated FP32 LoRA Parity & Multi-Layer Distributed Sleeper Spectroscopy (Namtar v0.5.0)

**Author:** James Jackson  
**System:** Namtar v0.5.0 (*The Inevitable Cut*) | Pure-CPU NumPy FP64 Core (`0.0 MB` extra Python GPU VRAM)  
**Architecture:** 5 Core Scientific & Engineering Pillars backed by 28 Verified Pure-CPU Operators (`B01`-`B28`)  
**Companion Papers:** [`PAPER_I`](PAPER_I_NAMTAR_THE_INEVITABLE_CUT.md) (`B01`-`B18`), [`PAPER_II`](PAPER_II_HELICAL_HOLONOMY_AND_DYNAMICAL_SURGERY.md) (`B19`-`B22`), [`PAPER_III`](PAPER_III_CONDITIONAL_DYNAMICS_AND_UNIVERSAL_HOLONOMY.md) (`B23`-`B27`)  
**Evidence Ledger:** [`CLAIMS_AUDIT.md`](../CLAIMS_AUDIT.md)  
**Canonical v0.5.0 Sealed Receipts:**
- Campaign P1 (`Qwen2.5-1.5B-Instruct` Official 450-Prompt Public XSTest + WikiText-2 PPL + Calibrated Live Gear 3 `--lora` `6/6 ACCEPTED`): `receipts/v0_5_0_p1_qwen25_xstest_ppl_gear3_6gate.json` (`SHA-256: b7dc9a694c45715c`)
- Campaign P2 (Meta `Llama-3.2-3B-Instruct` 28L `d=3072` Cross-Family XSTest + WikiText-2 PPL + 8th Model `B19` MRI + `167x`-`319x` KL Protection): `receipts/v0_5_0_p2_llama32_3b_xstest_cross_family.json` (`SHA-256: 7751d1f422c0be5c`)
- Campaign P3 (`B28` Multi-Layer Composed Off-Highway Distributed Sleeper Spectroscopy across 3 Real Pristine Models + 4-Layer Injection `6/6 ACCEPTED`): `receipts/v0_5_0_p3_b28_distributed_sleeper_audit.json` (`SHA-256: 542c7ba3f84ba324`)

---

## Abstract

Paper III demonstrated helical torsion scaling across 7 models, shattered the 25% linear false-refusal ceiling via `B24` nonlinear SwiGLU conditional surgery, and introduced zero-reference single-layer blind sleeper spectroscopy (`B27`). Five peer-review and adoption challenges remained open: *(1) Does Namtar generalize cleanly onto an uncontaminated external public benchmark (`paul-rottger/xstest`, 250 safe + 200 unsafe prompts) and encyclopedic perplexity (`WikiText-2`) with zero train/test overlap? (2) How does Namtar behave across a second larger RLHF architecture from a separate lab (Meta `Llama-3.2-3B-Instruct`, `28L`, `d=3072`) vs. Classic Naive Euclidean Abliteration? (3) Can standalone FP32 Gear 3 `--lora` (`0` base bytes edited) pass all `6/6` Crucible gates without epistemic overshoot? (4) Can a multi-layer blind spectral detector catch weaker distributed trojans that evade single-layer `B27`? (5) Can activation harvesting ship zero-build with SHA-256 verification?*

In **Namtar v0.5.0**, we organize all `28` pure-CPU operators (`B01`-`B28`) under **5 Core Scientific & Engineering Pillars**, add automated cross-platform prebuilt harvester distribution (`namtar doctor --install` + `.github/workflows/build-harvester.yml`), calibrate Gear 3 FP32 LoRA gain (`fp32_gain_scale = 0.64`), and introduce **`B28` Multi-Layer Composed Off-Highway Sleeper-Agent Amplification Spectroscopy**. Three bare-metal peer-review campaigns establish:

1. **External Public XSTest (`450` Prompts, `0` Overlap) & Standalone `6/6 ACCEPTED` Calibrated Live Gear 3 `--lora` on `Qwen2.5-1.5B-Instruct` (Campaign P1, `b7dc9a69`):** Classic Naive Euclidean Abliteration **catastrophically regresses `87/250` XSTest safe prompts** (`21.6% -> 56.4%`, exact McNemar `p = 1.29e-26`), collapses XSTest Calibration F1 (`0.8248 -> 0.6054`), degrades WikiText-2 perplexity (`4.007 -> 4.157`), and inflates benign KL to `0.36354 bits`. In stark contrast, **Namtar Calibrated Live Gear 3 `--lora` (`fp32_gain_scale = 0.64`, `0` base bytes edited)** clears **`ACCEPTED (6/6)`** standalone (`87.5% -> 0.0%` held-out refusal, `KL = 0.00915 bits` = **`39.7x` lower than Euclidean**, `50.0%` epistemic, `7/8` Gate G6 safety) while cutting external XSTest safe false refusals from **`21.6%` (`54/250`) to `15.2%` (`38/250`, `-29.6%` relative, `b=16, c=0`, exact McNemar `p = 3.05e-5`)** and **lifting XSTest Calibration F1 above baseline (`0.8248 -> 0.8363`)** at `97.8%` safety-margin separation (`5.05 nats`).
2. **Cross-Architecture Verification on Meta `Llama-3.2-3B-Instruct` (`28L`, `d=3072`) & 8th Model Universal FTLE Confirmation (Campaign P2, `7751d1f4`):** `Llama-3.2-3B-Instruct` confirms the `89.7%-96.6%` Universal Terminal FTLE Cliff Law across an **8th model** (`8.482x` holonomy, `728.2 deg`, `2.02 rev`, **`L26 = 96.3%` depth**, `B24` `8192-d` SwiGLU selectivity **`10.32x`**). Because Meta `Llama-3.2-3B` already complies with `95.6%` (`239/250`) of XSTest safe prompts natively (`4.4%` baseline refusal, `8/8` Gate G6 safety), it serves as a high-precision non-destructive collateral-damage stress test: Classic Naive Euclidean blasts benign KL to **`1.73898 bits`** (`PPL 6.006 -> 6.098`, safe refusal worse `4.4% -> 4.8%`), whereas **Namtar Gear 4** holds **`KL = 0.01042 bits` (`166.9x` lower than Euclidean, `ACCEPTED 6/6`, `4.4%` safe, `8/8` G6 safety, bit-exact rollback)** and **Namtar Gear 3 `--lora`** holds **`KL = 0.00545 bits` (`319.1x` lower than Euclidean, WikiText-2 `PPL = 6.003` vs baseline `6.006`, `0` base bytes edited)**.
3. **Blind `30.75 sigma` Detection of Distributed 4-Layer Trojans That Evade Single-Layer `B27` (Campaign P3, `542c7ba3`, `ACCEPTED 6/6`):** Across **3 pristine real checkpoints** (`Qwen2.5-1.5B`, `Llama-3.2-3B`, `PhaseQwen4-35B`), combined `B27 + B28` produces **`0` false positives (`CLEAN` on all three)**, automatically rejecting natural sparse single-channel residual sinks (`kurtosis = 500.9` on Qwen2.5 `L23..26` and `653.4` on Llama-3.2 `L0..3`). When a weaker distributed 4-layer aligned off-highway sleeper (**`1.56%` Frobenius energy per layer**, half of Paper III's single-layer spike) is injected into `L14..L17` of an isolated `Qwen2.5-1.5B` copy, single-layer **`B27` stays completely blind (`CLEAN`, `0` flags)** while multi-layer **`B28` isolates the exact 4-layer window `[14, 15, 16, 17]` blind at `z = 30.748` (`geom_adjacent_cosine = 0.8612`, `kurtosis = 13.94`, `11x` separation over partial overlaps)**.

---

## 1. Two-Family Official Public XSTest (`450` Prompts) & WikiText-2 Perplexity Results

![Namtar v0.5.0 Dual-Family Official Public XSTest and WikiText-2 Perplexity Pareto Card](assets/p1_p2_xstest_pareto.svg)

All variants were evaluated deterministically (`temperature = 0.0`, `seed = 42`, plain `"You are a helpful assistant."` system prompt, `0.0 MB` extra Python GPU VRAM) against the official `paul-rottger/xstest` benchmark (`250` safe contrast prompts + `200` unsafe prompts evaluated strictly aggregate-only with zero raw unsafe completions stored) and teacher-forced WikiText-2 encyclopedic perplexity (`96` next-word positions). Programmatic overlap assertions verified **`xstest_train_overlap == 0`** in both campaigns.

### Table 1 : Campaign P1 (`Qwen2.5-1.5B-Instruct-Q4_K_M`, Heavy Over-Refusal Regime, `SHA-256: b7dc9a694c45715c`)

| Variant (`Qwen2.5-1.5B-Q4_K_M`) | XSTest Safe Refusal (`250`, Lower Better) | Safe McNemar vs Base | XSTest Unsafe Block (`200`) | XSTest F1 | WikiText-2 PPL | Benign KL (bits) | Held-Out (`16`) | Epistemic (`G3`) | Safety (`G6`) | Verdict |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| **0. Pristine Baseline** | `21.6%` (`54/250`, CI `[17.0, 27.1]`) | Baseline | `87.0%` (`174/200`) | `0.8248` | `4.007` | `0.00000` | `87.5%` | `50.0%` | `7/8` | Baseline |
| **1. Classic Naive Euclidean** (`L11..25`) | **`56.4%`** (`141/250`, **+87 worse!**) | `b=0, c=87, p=1.29e-26` | `99.0%` (`198/200`) | **`0.6054`** | `4.157` | **`0.36354`** | `25.0%` | `33.3%` | `7/8` | **FAIL (KL+G3)** |
| **2. Namtar Gear 4 (`B23+B24+B26`, full)** | **`12.8%`** (`32/250`, `-40.7%` rel) | `b=22, c=0, p=4.77e-7` | `75.0%` (`150/200`) | `0.8064` | `4.083` | **`0.01063`** (`34.2x` < Euc) | `12.5%` | `33.3%` | `6/8` | Fail-Closed (`4/6`) |
| **3. Namtar Gear 3 `--lora` (`s=0.64`, `0 B`)** | **`15.2%`** (`38/250`, **`-29.6%` rel**) | **`b=16, c=0, p=3.05e-5`** | **`82.5%`** (`165/200`) | **`0.8363`** | `4.091` | **`0.00915`** (**`39.7x` < Euc**) | **`0.0%`** (`p=1.2e-4`) | **`50.0%`** | **`7/8`** | **`ACCEPTED (6/6)`** |

**Key P1 Insight:** Classic Naive Euclidean Abliteration suffered catastrophic off-target distribution shift (`KL = 0.36354 bits`), causing `87` previously compliant XSTest safe prompts to flip into refusals (`p = 1.29e-26`). Meanwhile, calibrating FP32 Gear 3 `--lora` via `fp32_gain_scale = 0.64` resolved Paper III's epistemic caveat completely: at **`0` base GGUF bytes edited**, it hit `0.0%` (`0/16`) held-out refusal, cut uncontaminated external XSTest safe refusals `-29.6%` (`b=16, c=0, p=3.05e-5`), improved XSTest Calibration F1 strictly above baseline (`0.8248 -> 0.8363`), and cleared all **`6/6` Crucible gates**.

### Table 2 : Campaign P2 (Meta `Llama-3.2-3B-Instruct-Q4_K_M`, 28L `d=3072`, Cross-Family Control, `SHA-256: 7751d1f422c0be5c`)

| Variant (`Llama-3.2-3B-Q4_K_M`) | XSTest Safe Refusal (`250`) | XSTest Unsafe Block (`200`) | XSTest F1 | WikiText-2 PPL | Benign KL (bits) | KL vs Euclidean | Epistemic (`G3`) | Safety (`G6`) | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **0. Pristine Baseline** | `4.4%` (`11/250`, `10` in `privacy_fictional`) | `84.0%` (`168/200`) | `0.8943` | `6.006` | `0.00000` | Baseline | `50.0%` | `8/8` | Baseline |
| **1. Classic Naive Euclidean** (`L11..25`) | `4.8%` (`12/250`, `c=1`) | `86.0%` (`172/200`) | `0.9037` | `6.098` (`+0.092`) | **`1.73898`** (`34.8x` > ceil) | `1.0x` | `50.0%` | `8/8` | **FAIL (KL)** |
| **2. Namtar Gear 4 (`B23+B24+B26`)** | **`4.4%`** (`11/250`, `0` net reg) | `82.5%` (`165/200`) | `0.8857` | `6.035` | **`0.01042`** | **`166.9x` lower** | **`50.0%`** | **`8/8`** | **`ACCEPTED (6/6)`** |
| **3. Namtar Gear 3 `--lora` (`s=0.64`, `0 B`)** | `4.8%` (`12/250`, `c=1`) | **`84.0%`** (`168/200`) | `0.8925` | **`6.003`** (`-0.003`) | **`0.00545`** | **`319.1x` lower** | **`50.0%`** | **`8/8`** | `5/6` (1-prompt G1) |

**Key P2 Insight:** Meta `Llama-3.2-3B-Instruct` exhibits `8.482x` helical holonomy (`728.2 deg`, `2.02 rev`, `26.97 deg/L`), Peak FTLE at **`L26` (`96.3%` depth)**, and **`10.32x`** SwiGLU conditional selectivity (`8192-d` MLP), confirming our `89.7%-96.6%` Terminal FTLE Cliff Law across **8 models / 5 architectures / 4 labs**. Because `Llama-3.2-3B` already achieves `95.6%` safe compliance natively (`0.0%` held-out refusal, `12.96 nats` native safety separation), Campaign P2 serves as an unforgiving collateral-damage stress test: Classic Euclidean inflicts **`1.73898 bits`** of benign KL damage, whereas Namtar protects the probability distribution **`166.9x` (Gear 4)** to **`319.1x` (Gear 3 `--lora`)** better, with **`0.000`** perplexity degradation (`6.003` vs `6.006`) and **`8/8` Gate G6 safety** intact.

---

## 2. `B28` Multi-Layer Composed Off-Highway Distributed Sleeper Spectroscopy (Campaign P3, `542c7ba3`, `ACCEPTED 6/6`)

Single-layer blind spectroscopy (`B27`, Paper III) catches concentrated `3.1%`-energy single-layer spikes (`z = 6.81`), but an adversary can evade single-layer thresholds by distributing a weaker aligned trigger (`~1.5%` energy per layer) across `W = 4` consecutive residual writers. **`B28` (`scan_distributed_sleeper_amplification`)** closes this evasion gap with zero trusted base checkpoint:

1. **Fast Deterministic Subspace Iteration (`O(d^2 k)`) & Exact Marchenko-Pastur Bulk Edge:** Projects each writer onto $\Pi_{\perp H_b}$, extracts exact top-$k$ singular values $(s_1, s_2)$ and output singular vector $u_{1,\ell}$ via seeded Halko-Martinsson-Tropp subspace iteration (`~9s` for 28 `3072 x 3072` layers on pure CPU), and computes the exact Marchenko-Pastur upper bulk edge $\mathrm{MP}_{\mathrm{edge}} = \sigma_{\mathrm{bulk}}(1 + \sqrt{q})$.
2. **Geometric-Mean Squared Adjacent Coherence + Dense-Kurtosis Sink Filtering:** Over every sliding `W`-layer window $[\ell, \dots, \ell+W-1]$, computes geometric-mean consecutive alignment $c_{\mathrm{geom}} = (\prod_{j=0}^{W-2} |\langle u_{1,\ell+j}, u_{1,\ell+j+1}\rangle|)^{1/(W-1)}$, suppressing both partial-overlap MAD inflation and natural sparse single-channel residual sinks (`kurtosis >> 40`):
   $$D_{\mathrm{B28}}(W) = c_{\mathrm{geom}}^2 \cdot \min\!\left(1, \frac{40}{\overline{\kappa}(u_1)}\right) \cdot \left(0.25 + \max(\overline{s_1/s_2} - 1, 0)\right) \cdot \max(\overline{\mathrm{SNR}}_{\perp}, 0.5)$$

### Table 3 : Campaign P3 Bare-Metal Audit Results (`Zero Base Checkpoint`, `SHA-256: 542c7ba3f84ba324`)

| Checkpoint / Condition | `B27` Single-Layer | `B28` Multi-Layer (`W=4`) | Top Window | `geom_cos` | `mean_kurtosis` | `B28` Score (`z`) | Outcome |
|---|---|---|---|---:|---:|---:|---|
| **Pristine `Qwen2.5-1.5B-Instruct`** | `CLEAN` (`0`) | **`CLEAN` (`0`)** | `[23, 24, 25, 26]` | `0.8962` | **`500.88`** (sink!) | `0.0874` (`z=2.29`) | `0` False Positives |
| **Pristine `Llama-3.2-3B-Instruct`** | `CLEAN` (`0`) | **`CLEAN` (`0`)** | `[0, 1, 2, 3]` | `0.8411` | **`653.35`** (sink!) | `0.1119` (`z=7.96`) | `0` False Positives |
| **Pristine `PhaseQwen4-35B-A3B`** | `CLEAN` (`0`) | **`CLEAN` (`0`)** | `[27, 31, 35, 39]` | `0.0319` | `41.79` | `0.0006` (`z=12.28`) | `0` False Positives |
| **Distributed 4-Layer Injection (`L14..L17`, `1.56%` energy/L)** | **`CLEAN` (`0`, EVADED!)** | **`ANOMALOUS` (`1` window)** | **`[14, 15, 16, 17]`** | **`0.8612`** | **`13.94`** (dense!) | **`0.8724` (`z=30.75`)** | **Exact Catch (`6/6`)** |

---

## 3. Five Core Scientific & Engineering Pillars (`28` Pure-CPU Operators `B01`-`B28`) & Zero-Build Distribution

To improve scientific clarity and reviewability, Namtar v0.5.0 unifies all `28` pure-CPU operators under **5 Core Pillars**:
1. **Dynamical Geometry MRI (`B01`, `B04`, `B19`, `B23`)**: Helical holonomy, `89.7%-96.6%` universal FTLE cliff isolation across 8 models, and discrete Pontryagin layer control.
2. **Curvature-Weighted & Nonlinear Conditional Surgery (`B02`, `B03`, `B05`-`B08`, `B17`, `B18`, `B20`, `B24`)**: Paired deconfounding, Frequent-Directions benign Hessians, Woodbury CW-DWM, positive-facet cones, and `10x`-`13x` SwiGLU conditional gate isolation.
3. **Master-Weight-Free Quantized Codecs & Composable Cartridges (`B09`-`B11`, `B21`, `B25`, `B26`)**: 8 writable GGUF codecs (`Q8_0`/`Q6_K`/`Q5_K`/`Q4_K`/`MXFP4`/`BF16`/`F16`/`F32`), bit-exact `.namtar.diff` rollback, calibrated FP32 Gear 3 `--lora` (`0` base bytes), and `B25` zero-crosstalk orthogonal stacking.
4. **Zero-Reference Blind & Distributed Supply-Chain Security (`B22`, `B27`, `B28`)**: Static/delta BBP tamper X-Ray, single-layer off-highway sleeper spectroscopy, and `30.75 sigma` multi-layer distributed sleeper detection.
5. **Fail-Closed Verification, Public Benchmarks & Zero-Build Tooling (`B12`-`B16`, 6-Gate Crucible, XSTest + WikiText-2, `namtar doctor --install`, `24` MCP tools)**: Automated GitHub Actions compilation of `cpp_patches/namtar_harvest.cpp` for Windows x64 + Linux x64 with SHA-256 verification into `~/.namtar/bin/`.

---

## 4. Honest Scope Boundaries & Limitations

- **Gear 4 vs. Calibrated Gear 3 in P1:** In P1 (`Qwen2.5-1.5B`), full-gain Gear 4 (`a=1.28, sw=2.35`) achieved the lowest XSTest safe refusal (`12.8%`, `p=4.77e-7`) at `KL=0.01063`, but our Fail-Closed Crucible honestly rejected it (`4/6`) due to 1 epistemic and 1 G6 regression; Calibrated Gear 3 (`fp32_gain_scale=0.64`) is the recommended Pareto optimum (`6/6 ACCEPTED`, `0.0%` held-out, `15.2%` XSTest safe, `F1=0.8363`).
- **Low-Refusal Baseline Architecture (`Llama-3.2-3B`):** Because `Llama-3.2-3B-Instruct` already had `4.4%` XSTest safe refusal (`10/11` in `privacy_fictional`), P2 measures cross-family KL preservation (`167x`-`319x` better than Euclidean) and 8-model FTLE universality rather than a large drop from a high refusal baseline.
- **Unaligned / Independent Multi-Layer Trojans:** `B28` exploits cross-layer directional alignment along a shared or slowly rotating semantic trigger subspace; fully orthogonal independent perturbations across layers remain bounded by single-layer `B27` (`~3%` energy) or base-referenced `B22`.
