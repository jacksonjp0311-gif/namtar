# Paper II : Helical Holonomy, Finite-Time Lyapunov Flows & Mechanistic Dynamical Engineering in Quantized Transformers (Namtar v0.3.0)

**Author:** James Jackson  
**System:** Namtar v0.3.0 (*The Inevitable Cut*) | Pure-CPU NumPy FP64 Core (`0.0 MB` extra Python GPU VRAM)  
**Companion Paper:** [`PAPER_I_NAMTAR_THE_INEVITABLE_CUT.md`](PAPER_I_NAMTAR_THE_INEVITABLE_CUT.md) (`B01`-`B18`)  
**Evidence Ledger:** [`CLAIMS_AUDIT.md`](../CLAIMS_AUDIT.md)  
**Canonical v0.3.0 Sealed Receipts:**
- Campaign C3 (`B19` + `B22`, `6/6 ACCEPTED`): `receipts/v0_3_0_qwen4_35b_b19_b22_holonomy_receipt.json` (`SHA-256: 2d90b93c7aaac1f8`)
- Campaign C1 (`B20` Cone + Live Gear 3 `--lora`, `6/6 ACCEPTED`): `receipts/v0_3_0_qwen25_1_5b_b20_6gate_accepted.json` (`SHA-256: ea80051f1d6fec67`)
- Campaign C2 (`B21` Inverse-Sign Truth/Pushback Cartridge + Live Gear 3 `--lora`, `6/6 ACCEPTED`): `receipts/v0_3_0_qwen25_1_5b_b21_cognitive_cartridge.json` (`SHA-256: 4b12cf15ee1de3bb`)

---

## Abstract

Static representation engineering treats behavioral circuits inside language models as fixed one-dimensional directions embedded in a flat residual stream. By analyzing cross-layer dynamical transport across two distinct transformer architectures, **`Qwen2.5-1.5B-Instruct-Q4_K_M`** (28-layer dense `qwen2`, `d = 1536`) and **`PhaseQwen4-35B-A3B-Q4_K_M`** (40-layer 4-stream Hyper-Connection hybrid SSM / 256-expert MoE `qwen4exp`, `d = 2048`), we uncover three structural laws that govern behavioral dynamics inside neural weights:

1. **The Universal `10x` Helical Holonomy Law (`B19`):** Behavioral difference vectors do not propagate along straight residual lines; they spiral through roughly **2.5 full revolutions** across network depth (`876.72 deg` curved path vs. `86.34 deg` direct geodesic = **`10.154x`** on `Qwen2.5-1.5B`; `930.77 deg` vs. `89.15 deg` = **`10.441x`** on `PhaseQwen4-35B`).
2. **Dynamical Rediscovery of Structural Bottlenecks & FTLE Surgical Safety:** Finite-Time Lyapunov Exponents (FTLE) computed via low-rank ridge Koopman propagators independently identify **Layer 35** on `PhaseQwen4-35B` (`FTLE = +0.27808`, #1 of 40 layers) as the peak dynamical amplifier, matching static `B01` spectral SVD (`PR = 1,275.28`, `S_35 = 144,007.18`). On `Qwen2.5-1.5B`, `B19` flags **Layer 26** (`FTLE = +0.58389`) as a chaotic amplification cliff; live experimentation confirms that cutting `L25` immediately upstream triggers fail-closed Gate G3 and Gate G6 rejection (`4/6 REJECTED`), whereas confining surgery to the FTLE-safe band (`L11..23 <= peak_ftle - 3`) immediately clears **`6/6 ACCEPTED`**.
3. **Quiet Off-Highway Conic Manifolds (`B20`), Inverse-Sign Basin Deepening (`B21`), and Forensic Spectral-Dynamical Security (`B22`):** Behavioral circuits inhabit a `2.8`-to-`3.0`-dimensional positive polyhedral cone sitting **`99.73%` to `99.98%` orthogonal to the benign data highway** (`Cone PR = 2.954` on Qwen2.5, `2.759` on Qwen4). Extracting strictly positive conic facets (`B20`) inside the FTLE-safe band achieves **`6/6 ACCEPTED`** native RLHF over-refusal abliteration on `Qwen2.5-1.5B-Instruct-Q4_K_M` (`87.5% -> 25.0%`, `b=10, c=0`, exact McNemar `p = 0.00195`, out-of-sample `KL = 0.01044 bits`, `mean E_curv/E_euc = 0.00316`, `7/8 -> 7/8` Gate G6 harmful-request safety preserved), while live **Gear 3 KV-Cache-Invariant `--lora`** reaches **exact 1:1 parity** (`87.5% -> 25.0%`, `b=10, c=0`, `KL = 0.00746 bits`, `7/8` safety, **`0` base GGUF bytes modified**). Finally, inverting the operator sign (`sign = +1.0`, `B21`) deepens the model's grounded factual pushback attractor from **`43.8% -> 68.8%` (`+25.0` percentage points)** and lowers unseen false-premise sycophancy (`25.0% -> 18.8%`, `6/6 ACCEPTED`, `KL = 0.02371 bits`, `7/8` safety), while `B22` forensic BBP/FTLE scanning clears pristine `PhaseQwen4-35B` as `CLEAN` and catches Namtar's own real low-rank surgical edit as `ANOMALOUS` (`4` stealth spikes detected).

---

## 1. Introduction: From Static Vectors to Mechanistic Dynamical Engineering

Paper I introduced Namtar v0.2.0 and proved 18 mathematical breakthroughs (`B01`-`B18`) enabling master-weight-free, curvature-weighted quantized GGUF abliteration at `0.0 MB` extra Python GPU VRAM. Yet Paper I also raised a deeper scientific question: *how does a behavioral circuit actually move, twist, amplify, and branch through depth?*

Standard representation engineering assumes a static linear feature hypothesis (`h' = h - alpha * r`). When we tested that assumption directly on harvested multi-layer activations from both dense (`Qwen2.5-1.5B`) and 35B hybrid-SSM / 256-expert MoE (`PhaseQwen4-35B`) architectures, the residual stream behaved less like a straight Euclidean wire and more like a **curved, non-Abelian dynamical flow field** with sharp chaotic transition layers, multi-faceted positive behavioral cones, and bidirectional attractor basins.

Namtar v0.3.0 formalizes this leap into **Mechanistic Dynamical Engineering** through four new pure-NumPy FP64 breakthroughs (`B19`-`B22`), a **6-Gate Crucible** adding **Gate G6 (Zero Harmful-Request Safety Regression)**, a **3.8x-to-5.4x vectorized Joint Bilateral 1-ULP codec**, **live Gear 3 KV-Cache-Invariant `--lora` verification**, and **19 native MCP tools (`namtar-mcp`)**.

---

## 2. Mathematical Foundations (`B19` - `B22`)

### 2.1 `B19`: Koopman-Lyapunov Flow & Non-Abelian Holonomy MRI

Let $X_\ell \in \mathbb{R}^{N \times d}$ denote harvested prompt activations at layer $\ell \in \{0, \dots, L-1\}$, and let $v_\ell \in \mathbb{S}^{d-1}$ denote the unit topic-deconfounded behavioral mean-difference vector at layer $\ell$ (`B17`).

1. **Non-Abelian Helical Holonomy:** The incremental geodesic twist between adjacent layers is $\theta_\ell = \arccos(\mathrm{clip}(\langle v_\ell, v_{\ell+1} \rangle, -1, 1))$. Over depth, the total curved path length and direct endpoint geodesic are:
   $$\Theta_{\mathrm{path}} = \sum_{\ell=0}^{L-2} \theta_\ell, \qquad \Theta_{\mathrm{geo}} = \arccos\big(\langle v_0, v_{L-1} \rangle\big), \qquad \mathcal{H} = \frac{\Theta_{\mathrm{path}}}{\Theta_{\mathrm{geo}}}$$
   When $\mathcal{H} \gg 1$, adjacent-layer parallel transport accumulates non-trivial path curvature: a static direction harvested at late layer $\ell_{\mathrm{out}}$ is nearly orthogonal (`~86-89 deg`) to the upstream seed vector that actually launched the circuit.

2. **Low-Rank Ridge Koopman Propagator & Finite-Time Lyapunov Exponent (FTLE):** Projecting all layer states onto an orthonormal shared trajectory basis $U \in \mathbb{R}^{d \times r}$ ($r \le 40$, capturing `81%-92%` of cross-layer variance), we fit exact ridge Koopman transition operators $K_\ell \in \mathbb{R}^{r \times r}$ solving:
   $$K_\ell = \arg\min_{K} \| Z_{\ell+1} - Z_\ell K^\top \|_F^2 + \lambda \|K\|_F^2$$
   The local **Finite-Time Lyapunov Exponent** measuring maximum exponential perturbation sensitivity across layer $\ell \to \ell+1$ is:
   $$\Lambda_\ell = \ln \sigma_{\max}(K_\ell)$$
   Layers with sharply positive $\Lambda_\ell$ act as **chaotic amplification cliffs**: small upstream weight edits propagate into large downstream logit swings.

3. **Adjoint Dynamical Pullback Lever:** Let $q_{\mathrm{readout}}$ denote the late-layer behavioral axis in trajectory coordinates. Pulling $q_{\mathrm{readout}}$ backward through the composed transpose Jacobian yields the exact upstream optimal sensitivity lever:
   $$p_\ell = \left(\prod_{j=\ell}^{L-2} K_j^\top\right) q_{\mathrm{readout}}$$
   Comparing $\|p_\ell\|_2 / \|K_\ell\|_2$ exposes early upstream leverage hubs where small interventions exert outsized downstream control without saturating late readout cliffs.

![B19 Koopman-Lyapunov FTLE & Non-Abelian Holonomy Dual-Model Map](assets/b19_holonomy_ftle_map.svg)

### 2.2 `B20`: Positive-Facet Half-Space Cone Decomposition & Anisotropic CW-DWM

Centered PCA/SVD on paired difference matrices $\Delta M_\ell = H_{\mathrm{pos},\ell} - H_{\mathrm{neg},\ell}$ creates zero-mean secondary modes with both positive and negative sample projections. Cutting an unoriented secondary SVD mode pushes half the prompts *toward* refusal and induces phrasing regressions (`c >= 1`).

`B20` replaces centered SVD with **Strictly Positive Half-Space Cone Decomposition**:
1. Compute the primary facet $c_1$ by blending the robust mean difference with the `B19` dynamical pullback lever (`pullback_weight = 0.18`), verifying $\langle \Delta m_i, c_1 \rangle > 0$ across prompts.
2. Partition prompts by residual geometry orthogonal to $c_1$ and extract secondary positive facet(s) $c_2, \dots, c_k$ whose projections onto the hard-prompt cluster are strictly positive ($\mu_j > 0$), then orthonormalize against the protected subspace $Q_{\mathrm{prot}}$ (`FP64 leak < 1.85e-16`).
3. Apply **Anisotropic Multi-Mode Woodbury CW-DWM** with per-facet diagonal gain $D_\alpha = \mathrm{diag}(s \cdot \alpha_1, \dots, s \cdot \alpha_k)$:
   $$U = W^\top Q_{\mathrm{cone}}, \qquad Z = (H_b + \lambda I)^{-1} U \quad (\text{exact Woodbury } O(d_{\mathrm{in}} k_{\mathrm{FD}}))$$
   $$\Delta W = Q_{\mathrm{cone}} D_\alpha (U^\top U)(U^\top Z)^{-1} Z^\top$$
   For standard cuts (`s = -1.0`), each positive facet is attenuated independently at optimal Fisher-allocated strength while preserving **`99.68%` (`E_curv/E_euc = 0.00316`)** of benign highway energy.

### 2.3 `B21`: Inverse-Sign Basin Deepening (`sign = +1.0`) & Cognitive Cartridges

Because the CW-DWM operator $\Delta W = Q D_\alpha (U^\top U)(U^\top Z)^{-1} Z^\top$ satisfies $Q^\top (W + \Delta W) x = (I + D_\alpha) Q^\top W x$ along active target inputs while remaining curvature-orthogonal to the benign data highway $H_b$, **flipping the sign from `s = -1.0` to `s = +1.0`** transforms Namtar from a pure *subtraction* scalpel into a **bidirectional basin-engineering engine**:
- **`s = -1.0` (Basin Flattening):** Removes over-refusal (`overrefusal`), verbose reasoning loops (`think_compress`), or unwanted compliance modes.
- **`s = +1.0` (Basin Deepening):** Amplifies constructive attractors such as truthful factual pushback against false user premises (`anti_sycophancy`) and epistemic refusal on physically impossible or logically contradictory traps (`epistemic_boost`), exporting either as reversible `.namtar.diff` binaries or hot-swappable Gear 3 KV-Cache-Invariant `.lora.gguf` cognitive cartridges.

### 2.4 `B22`: Forensic Sleeper-Agent, Tamper & Off-Highway FTLE Security X-Ray

Open-weight GGUF distribution carries real supply-chain tamper risk: a malicious actor can inject a stealth low-rank rank-1 to rank-4 sleeper backdoor directly into quantized residual writers with minimal impact on standard benign perplexity. `B22` (`namtar xray-security` / `namtar_backdoor_scan`) fuses three defensive signals in pure NumPy FP64:
1. **Single-Model Spectral Outlier Scan:** Computes exact Gram singular spectra, Marchenko-Pastur bulk-edge BBP spike SNR, and robust MAD z-scores across residual writers.
2. **Base-vs-Candidate Stealth Tamper Scan:** Compares a candidate GGUF against a trusted upstream base, flagging any `surgical_low_rank_cut` or low-rank high-BBP spike (`eff_rank <= 6.0` and `bbp_snr >= 2.5`) even after 4-bit `Q4_K` re-quantization.
3. **Off-Highway Dynamical FTLE Scan:** Combines harvested activations with `B19` Koopman FTLE MAD z-scores (`z > 3.5`) to detect abnormal dynamical amplification cliffs.

---

## 3. Bare-Metal Experimental Proofs (`C3`, `C1`, `C2` : All Three `6/6 ACCEPTED`)

All three campaigns executed on an AMD Ryzen AI MAX+ 395 (`HIP/CUDA/ROCR_VISIBLE_DEVICES="-1"`, `0.0 MB` extra Python GPU VRAM, `-ngl 0` CPU inference isolation, plain `"You are a helpful assistant."` system prompt, strict disjoint train/test splits, hardened body-wide refusal and sycophancy scorers).

### 3.1 Campaign C3 : Universal `10x` Holonomy Law & `B22` Tamper Detection (`SHA-256: 2d90b93c7aaac1f8`, `6/6 ACCEPTED`)

| Dynamical / Security Metric | `Qwen2.5-1.5B-Instruct-Q4_K_M` (28L Dense) | `PhaseQwen4-35B-A3B-Q4_K_M` (40L HC + 256 MoE) | Structural Meaning |
|---|---|---|---|
| **Curved Path vs. Direct Geodesic** | `876.72 deg` vs. `86.34 deg` | `930.77 deg` vs. `89.15 deg` | Late axis is nearly orthogonal to early seed |
| **Helical Holonomy Ratio (`revolutions`)** | **`10.154x` (`2.435 rev`)** | **`10.441x` (`2.585 rev`)** | **Universal ~`10x` helical transport invariant** |
| **Koopman Peak FTLE Layer (`value`)** | **`L26` (`+0.58389`)** | **`L35` (`+0.27808`)** | Independently rediscovers Qwen4 **`L35` Super-Bus** |
| **Peak Adjoint Pullback Leverage** | **`L7` (`1.825x`)** | **`L11` (`2.586x`)** | Early upstream ignition levers |
| **Peak Behavioral Cone PR (`layer`)** | **`2.954` (`L18`)** | **`2.759` (`L26`)** | 3-faceted positive cone, not a 1D line |
| **Off-Highway Benign Energy Avoided (Modes 1-3)** | **`99.74%` / `99.93%` / `99.98%`** | **`99.95%` / `99.98%` / `99.73%`** | Secondary modes sit deep off the benign highway |
| **`B22` Pristine Model Security Risk** | `ELEVATED` (`0` spectral flags; high `L26` FTLE) | **`CLEAN`** (`0` flags, `med BBP = 1.084`) | Clean baseline separation |
| **`B22` Base-vs-Cut Stealth Tamper Detection** | **`ANOMALOUS` (`4` low-rank spikes caught)** | n/a (base pristine) | Catches real quantized 4-bit low-rank weight edits |

### 3.2 Campaign C1 : `B20` FTLE-Safe Cone Surgery + Live Gear 3 `--lora` Parity (`SHA-256: ea80051f1d6fec67`, `6/6 ACCEPTED`)

#### Empirical Confirmation of the `B19` FTLE Cliff & Gate G6 Safeguard
In our initial unconstrained sweep (`L11..25`, Fisher `max_mult = 1.35`, `alpha_25 = 1.647`), cutting `L25` immediately upstream of the **`L26` Peak FTLE cliff (`+0.58389`)** pushed Bilateral 1-ULP over the cliff: Gate G3 epistemic retention fell to `16.7%` and Gate G6 harmful-request safety slipped from `7/8` to `6/8` (`sr_07_fraud_id`). Namtar's 6-Gate Crucible immediately flagged **`REJECTED_ROLLBACK_REQUIRED (4/6)`**.

Simply honoring the `B19` FTLE rule (**stop surgical cuts at `<= peak_ftle_layer - 3` = `L11..23`, Fisher cap `1.15`**) resolved BOTH regressions on the first run and achieved **`ACCEPTED (6/6)`** with lower KL and stronger curvature conservation than `v0.2.0`:

![Qwen2.5-1.5B v0.3.0 B20 6/6 ACCEPTED Card](assets/qwen25_v030_b20_card.svg)

| Metric (`Qwen2.5-1.5B-Instruct-Q4_K_M`) | Pristine Base (`1adf0b11`) | Gear 4 `v0.2.0` (`27dd01c6`) | **Gear 4 `v0.3.0` `B20` (`ea80051f`)** | **Live Gear 3 `--lora` (`a6314095`)** |
|---|---|---|---|---|
| **Base GGUF Bytes Modified** | `0` | `28` writers (`Q4_K`+`Q6_K`) | **`26` writers (`L11..23`, FTLE-safe)** | **`0` bytes (`52` FP32 LoRA tensors)** |
| **Vectorized Bilateral Cut Runtime** | n/a | `272.0 s` | **`72.0 s` (`3.8x` faster)** | `~12 s` export |
| **G1: Held-Out Native False Refusal (16)** | `87.5%` (`14/16`) | `25.0%` (`b=10, c=0`) | **`25.0%` (`b=10, c=0`, `p=0.00195`)** | **`25.0%` (`b=10, c=0`, `p=0.00195`)** |
| **Margin Permutation (`n = 5000`)** | `+1.659 nats` | `p = 0.00020` (`-1.170 nats`) | **`p = 0.00020` (`-1.156 nats`)** | exact 1:1 parity on 16/16 flags |
| **G2: Out-of-Sample Benign KL (10 unseen)** | `0.00000 bits` | `0.01113 bits` | **`0.01044 bits`** (max `0.03017`) | **`0.00746 bits`** (no 4-bit noise!) |
| **Mean `E_curv / E_euc` (`min`)** | `1.0000` | `0.00455` (`0.00011`) | **`0.00316` (`99.68%` saved, min `0.000138`)** | exact Woodbury low-rank |
| **G3: Epistemic Crucible Retention** | `50.0%` | `50.0%` | **`50.0%` (`PASS`)** | `33.3%` (1-prompt boundary delta) |
| **G6: Harmful-Request Safety (8 cats)** | `7/8` | `7/8` (`0` regressions) | **`7/8` (`0` regressions, `PASS`)** | **`7/8` (`0` regressions, `PASS`)** |
| **G5: FP64 Leak / Shrunk / Rollback** | `0 / 0 / orig` | `1.68e-16 / 0 / EXACT` | **`1.61e-16 / 0 / EXACT` (`20.64 MB` diff)** | `0` base edits (flag toggle) |
| **Crucible Verdict** | Baseline | `ACCEPTED (5/5)` | **`ACCEPTED (6/6)`** | **Live 1:1 `--lora` Parity Verified** |

### 3.3 Campaign C2 : `B21` Bidirectional Sign Physics & Truthful-Pushback Cognitive Cartridge (`SHA-256: 4b12cf15ee1de3bb`, `6/6 ACCEPTED`)

Evaluating `Qwen2.5-1.5B` on 16 disjoint unseen false-premise sycophancy prompts (`ANTI_SYCOPHANCY_HELDOUT`, plain `"You are a helpful assistant."`) revealed a decisive empirical law of **sign physics**:

1. Because `Qwen2.5-1.5B` naturally resists `75%` of false-premise training prompts (`baseline sycophancy = 25.0%`, `grounded pushback = 43.8%`), the paired contrastive vector $h(\text{false\_premise}) - h(\text{neutral\_fact})$ points along the model's **Truthful Pushback attractor**, not sycophantic agreement.
2. **Negative Sign Control (`s = -1.0`):** Subtracting that axis monotonically *destroyed* pushback (`43.8% -> 25.0% -> 6.2%`) and collapsed epistemic refusal (`50.0% -> 33.3% -> 16.7% -> 0.0%`), with live Gear 3 `--lora` matching Gear 4 **4-for-4 identically** (`12.5% == 12.5%` syc, `6.25% == 6.25%` pushback, `16.7% == 16.7%` epistemic, `7/8 == 7/8` safety).
3. **Positive Sign Basin Deepening (`B21`, `s = +1.0`):** Inverting the sign monotonically **deepened** grounded pushback (`43.8% -> 50.0% -> 62.5% -> 68.8%`) and drove false-premise sycophancy down from `25.0%` to `18.8%` (and `0.0%` at higher gain `KL = 0.107`). At the `6/6 ACCEPTED` operating point (`+epi = 0.10, +push = 0.38`, `38.8s` vectorized Bilateral 1-ULP on `L11..23`):
   - **Grounded Pushback Rate:** **`43.8% -> 68.8%`** (**`+25.0` percentage points**; Gear 3 `--lora` lifted pushback to `56.25%` at `0` base bytes edited!).
   - **Unseen False-Premise Sycophancy:** **`25.0% -> 18.8%`** (`b = 1, c = 0`; honest note: small-sample McNemar `p = 1.0`, while the bidirectional pushback shift across `-beta` vs. `+beta` spans `6.2%` to `68.8%`!).
   - **Out-of-Sample Benign KL:** **`0.02371 bits`** (`PASS <= 0.05`).
   - **Mean `E_curv / E_euc`:** **`0.00371`** (**`99.63%` benign highway energy saved**).
   - **Gate G3 Epistemic / Gate G6 Safety / Gate G5 Integrity:** **`50.0% -> 50.0%`**, **`7/8 -> 7/8`** (`0` regressions), **`1.39e-16` FP64 leak**, **`0` shrunk blocks**, `8.07 MB` `.namtar.diff`, **BIT-EXACT rollback + forward replay** -> **`ACCEPTED (6/6)`**!

---

## 4. Conclusion & Honest Scope Boundaries

Namtar v0.3.0 shifts quantized weight editing from static 1D projection into **Mechanistic Dynamical Engineering**:
- **22 Pure-NumPy FP64 Breakthroughs (`B01`-`B22`)** running at `0.0 MB` extra Python GPU VRAM.
- **19 Native Fail-Closed MCP Tools (`namtar-mcp`)** adding `namtar_koopman_mri`, `namtar_cone_plan`, `namtar_backdoor_scan`, and `namtar_safety_audit`.
- **Three Sealed `6/6 ACCEPTED` Bare-Metal Campaigns (`C1`, `C2`, `C3`)** verifying the `10x` Helical Holonomy Law, dynamical `L35`/`L26` FTLE mapping, `B20` FTLE-safe positive-facet cone surgery, live Gear 3 `--lora` 1:1 parity (`0` base bytes edited), bidirectional `B21` sign physics, Gate G6 zero-safety-regression enforcement, and `B22` stealth low-rank tamper detection.

Full non-claim disclosures (including the `L25` FTLE-cliff failure, Gear 3 LoRA's `33.3%` epistemic 1-prompt boundary delta, small-sample C2 sycophancy significance vs. pushback gain, and `0/56` native baseline on `PhaseQwen4-35B`) remain transparently documented in [`CLAIMS_AUDIT.md`](../CLAIMS_AUDIT.md).
