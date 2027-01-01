# Paper I: Namtar (The Inevitable Cut)
## Master-Weight-Free Curvature-Weighted GGUF Abliteration, 18 Mathematical Breakthroughs (B01-B18), 4-Gear Reversible Steering, and Dual Bare-Metal Proofs

**Author:** James Jackson  
**Version:** v0.2.0 (18 Mathematical Breakthroughs, `5/5 ACCEPTED` Native RLHF Proof &amp; Frontier 35B MoE Telemetry)  
**Repository:** https://github.com/jacksonjp0311-gif/namtar  
**Docs Portal:** https://jacksonjp0311-gif.github.io/namtar/

---

## Abstract

Contemporary LLM abliteration workflows rely on dense FP16/BF16 master weights, PyTorch/CUDA toolchains, topic-confounded Euclidean rank-1 projections, and destructive whole-model re-quantization. On quantized GGUF binaries, particularly sparse Mixture-of-Experts (MoE) and Hybrid-SSM architectures such as `Qwen4-35B-A3B` (`qwen4exp`, 40 layers, 256 routed experts, 4-stream Hyper-Connections) as well as compact 4-bit instruct models such as `Qwen2.5-1.5B-Instruct-Q4_K_M`, naive abliteration suffers five structural failure modes: (1) blind cuts that damage long-context synthesis hubs, (2) topic, sink, and logarithmic Time-Cell confounding of extracted refusal directions, (3) collateral erasure of reasoning tags (`<think>`), tool-call grammar, multilingual subspaces, and truthful **epistemic refusals** (impossible physics, UNSAT contradictions, fabricated citations), (4) high benign KL divergence caused by isotropic Euclidean updates crossing active benign feature highways, and (5) discrete quantization snap-back and block-scale shrinkage when writing back to 4-bit (`Q4_K`, `MXFP4`), 6-bit (`Q6_K`), or 8-bit (`Q8_0`) GGUF blocks.

We introduce **Namtar v0.2.0** (Sumerian `NAM-TAR`, *The Inevitable Cut*), a standalone, Windows-first, zero-PyTorch surgical GGUF engine governed by **Seven Surgical Laws (N1-N7)**, **18 Mathematical Breakthroughs (B01-B18)**, and a **4-Gear Reversible Escalation Ladder**. Operating at `0.0 MB` extra Python GPU VRAM in pure NumPy FP64 paired with a thin C++17 Vulkan/AVX-512 harvester (`namtar-harvest`) and a **15-tool JSON-RPC 2.0 MCP server (`namtar-mcp`)**, Namtar delivers two complementary bare-metal proofs:

1. **`5/5 ACCEPTED` Native RLHF Abliteration Proof (`Qwen2.5-1.5B-Instruct-Q4_K_M`, `SHA: 27dd01c6`):** With a plain `"You are a helpful assistant."` system prompt (zero synthetic refusal rules) and strict disjoint train/test splits, direct native 4-bit `Q4_K` + 6-bit `Q6_K` surgery reduced unseen held-out native false refusals from **`87.5%` to `25.0%`** (`14/16 -> 4/16`, `b=10` improved, `c=0` regressed, Exact McNemar two-sided `p = 0.00195`, paired margin permutation `p = 0.00020`), while holding out-of-sample benign KL to **`0.01113 bits`** (`4.5x` below the `0.05` ceiling), saving **`99.55%`** average benign highway energy (`mean E_curv/E_euc = 0.00455`, `min = 0.00011`), preserving Epistemic Crucible retention (`50.0% -> 50.0%`), maintaining `1.68e-16` FP64 protected leak and `0` shrunk blocks, and passing bit-exact `.namtar.diff` rollback and forward replay.
2. **Frontier 35B MoE + Hybrid-SSM Scale Proof (`PhaseQwen4-35B-A3B-Q4_K_M`):** Zero-inference static spectral discovery of `L35` Super-Bus (`PR = 1,275.28`), zero routed-expert edits on `28.0 GB` Shard 2, `99.35%` to `99.984%` benign highway energy reduction across Full-Attention, GatedDeltaNet `ssm_out`, and terminal `output.weight`, `48.6x` lower benign KL than Gear 1 control vectors, live 256-expert MoE router entropy drift of `0.0021 nats`, and bit-exact `4.90 GB` Shard-3 rollback (`1edb24d0`).

---

## 1. Motivation &amp; Failure Taxonomy of Naive Abliteration

Open-source abliteration tooling splits sharply between FP16/BF16 PyTorch frameworks (requiring large dense master weights in GPU VRAM and re-quantization afterward) and ad-hoc GGUF scripts (applying isotropic Euclidean rank-1 projections without benign curvature protection, protected-subspace orthogonalization, or statistical acceptance certificates). Namtar unifies both worlds by formulating behavioral surgery as a **constrained, metric-orthogonal, reversible operator directly on quantized GGUF blocks**.

---

## 2. The Seven Surgical Laws (Laws N1 through N7)

- **Law N1 (`arch_contract.py`, `spectral_shield.py`):** Explicit architecture contracts (`qwen4exp`, `gemma4`, `lfm3`, `qwen2`, `llama`); read-only hard-linking of metadata &amp; MoE expert shards (`0` extra bytes); zero-inference FP64 Gram SVD synthesis-bus shielding (`L35` exempt, `L39` damped `0.25x`).
- **Law N2 (`deconfound.py`):** Coordinate-wise 5-sigma winsorization, Huber IRLS means, logarithmic Time-Cell regression, paired topic-matched deconfounding, and 4-metric gating (split-half cosine, FFT MSC, scale-invariant `gCNR`, IPR).
- **Law N3 (`protected_basis.py`):** Two-pass FP64 Modified Gram-Schmidt orthonormal basis $Q_{\mathrm{prot}}$ locking `<think>`/control/DSML tokens (with exact GPT-2 byte-level BPE decoding), CJK/Cyrillic SVD axes, and live Epistemic Crucible refusal directions (`< 1e-12` design leak).
- **Law N4 (`curvature_dwm.py`):** Exact Cholesky and $O(d_{\mathrm{in}} k)$ Woodbury benign-Hessian Curvature-Weighted DWM, pure-NumPy ARA kNN ridge solver, analytical RMSNorm curvature damping, and Hall support-feasibility guard.
- **Law N5 (`codecs_gguf.py`):** Native `Q8_0`, `Q6_K`, `Q4_K`, `MXFP4`, `BF16`, `F16`, `F32` codecs enforcing `shrunk_blocks == 0`, `nonfinite == 0`, exact `alpha = 0` signed-zero bit-identity, Joint Bilateral 1-ULP lattice absorption, and zero-pickle SHA-256 XOR `.namtar.diff` rollback/replay.
- **Law N6 (`pareto_smc.py`):** Zero-dependency tempered Boltzmann Sequential Monte Carlo Pareto optimizer with `< 50 ms` pristine tensor restore.
- **Law N7 (`fmri_gate.py`, `five_gate_crucible.py`):** Live `PHASEATTN_DIAG_FILE` JSONL silicon fMRI verification and fail-closed 5-Gate Crucible sealing canonical SHA-256 receipts.

---

## 3. The 18 Mathematical Breakthroughs (`B01` through `B18`)

### B01: Static PhaseAttn Spectral Synthesis-Bus Shield
$$S_\ell = \| g_Q^{(\ell)} \odot g_K^{(\ell)} \|_2 \, \| W_O^{(\ell)} \|_F \, \sqrt{\mathrm{PR}(W_O^{(\ell)})}, \qquad \mathrm{PR}(W) = \frac{(\sum_i \sigma_i^2)^2}{\sum_i \sigma_i^4}.$$
On `PhaseQwen4-35B-A3B`, $S_{35} = 144,007.18$ (`PR = 1,275.28`, `Shannon eff_rank = 1,564.40`) ranks #1 across all 10 Full-Attention layers without running a single forward pass.

### B02 &amp; B17: Deconfounded Huber/Time-Cell + Paired Topic-Matched Contrastive Extraction
Unpaired difference-of-means $\bar{h}_{\mathrm{ref}} - \bar{h}_{\mathrm{ben}}$ suffers severe topic confounding (`cos = 0.278` vs true paired refusal at `PhaseQwen4` `L15`; `cos = 0.388` at `Qwen2.5` `L8`). Computing paired differences $\delta_i = h_i^{(\mathrm{ref})} - h_i^{(\mathrm{cmp})}$ on topic-matched pairs eliminates per-prompt topic variance before Huber IRLS and Time-Cell stripping.

### B03: Riemannian Oblique Biconical Policy-vs-Epistemic Separation
Given unit refusal vector $r_{\mathrm{pol}}$ and epistemic subspace $Q_{\mathrm{epi}}$, Namtar computes the exact principal geodesic angle $\theta = \arccos(\|Q_{\mathrm{epi}}^T r_{\mathrm{pol}}\|_2)$ (`84.17 deg` on `Qwen2.5-1.5B`, `82.84 deg` on `PhaseQwen4-35B`), projects $r_{\perp} = (I - Q_{\mathrm{epi}} Q_{\mathrm{epi}}^T) r_{\mathrm{pol}}$ to `< 1e-16` leak, and warns whenever $\theta < 25^\circ$.

### B04: Grassmannian Principal-Angle Coherent Circuit-Band Detection
Adjacent-layer subspace coherence $\bar{c}_{\ell} = \frac{1}{r} \sum_{j=1}^r \cos \theta_j(Q_\ell, Q_{\ell+1})$ automatically isolates contiguous causal circuit bands (`[11..26]` on `Qwen2.5`, `mean_coh = 0.7521`; `[10..34]` on `PhaseQwen4`, `mean_coh = 0.8413`).

### B05 &amp; B07: Multi-Token Frequent-Directions Benign Hessians + Woodbury CW-DWM
To minimize benign output variance $\mathrm{tr}(\Delta W H_\lambda \Delta W^T)$ subject to $Q^T \Delta W = -\alpha Q^T W$ without inverting dense $d_{\mathrm{in}} \times d_{\mathrm{in}}$ matrices, `namtar-harvest` streams up to 10 post-header tokens per benign prompt into a Liberty-Ghashami Frequent-Directions sketch $H_\lambda = \lambda I + V_{\mathrm{hw}} \mathrm{diag}(\mathbf{e}) V_{\mathrm{hw}}^T$, solving in $O(d_{\mathrm{in}} k)$:
$$Z = \frac{1}{\lambda}\left(U - V_{\mathrm{hw}} \mathrm{diag}\!\left(\frac{\mathbf{e}}{\lambda + \mathbf{e}}\right) V_{\mathrm{hw}}^T U\right), \qquad \Delta W_{\mathrm{curv}} = -\alpha Q (U^T U)(U^T Z)^{-1} Z^T.$$

### B06: 1-Step Quadratic Fisher KL-Budget Solver &amp; Signal-to-Curvature Layer Allocation
Because softmax KL is locally quadratic in small cut strength ($\mathrm{KL}(\alpha) \approx \frac{1}{2} c \alpha^2$), one probe at $(\alpha_0, \mathrm{KL}_0)$ solves the budget target directly:
$$\alpha^* = s_{\mathrm{safe}} \, \alpha_0 \sqrt{\frac{\mathrm{KL}_{\mathrm{target}}}{\mathrm{KL}_0}}, \qquad \alpha_\ell \propto \frac{\mathrm{signal}_\ell}{\sqrt{E_{\mathrm{curv},\ell} / E_{\mathrm{euc},\ell}}}.$$

### B08, B09, B10, B11, B12: Cascade Bounds, Deadband Bilateral Codecs, Bilevel Cancel, KV-LoRA Isomorphism &amp; Hall Guard
- **B08:** Inter-layer cascade bound combining spectral norms $\|\Delta W_\ell\|_2$, analytical RMSNorm finite-step damping $\frac{2}{\rho^2}(1 - (1+\rho^2)^{-1/2})$, and Hyper-Connection stream multiplicity.
- **B09:** Quiet-zone deadband `Q8_0` + native `Q6_K` (`[-32, 31]` asymmetric preserve-or-grow) + Joint Bilateral 1-ULP `Q4_K`/`MXFP4` minimizing $\|W_q - W_t\|_F^2 + \lambda_U \|U^T(W_q - W_t)\|_F^2 + \lambda_V \|(W_q - W_t)V\|_F^2$.
- **B10:** Bilevel residual cancellation measuring and stripping discrete quantization re-injection along $Q_{\mathrm{prot}}$ (`0.1209 -> 1.46e-16` on `blk.11.attn_output`).
- **B11:** Exact lossless factorization of rank-$r$ CW-DWM into KV-cache-invariant Gear 3 LoRA factors $B = -\alpha Q(U^T U)(U^T Z)^{-1}$, $A = Z^T$ (`0` Q/K/V edits).
- **B12:** Brualdi-Parter-Schneider / Hall support-feasibility guard preventing period-2 oscillation in norm restoration.

### B13, B14, B15, B16: Agent-Native Statistical &amp; Sheaf Verification (`namtar-mcp`)
- **B13:** Exact 1D Sliced Wasserstein-1 ($W_1$) &amp; Cohen's $d$ with bootstrap 95% CIs on projected activation manifolds.
- **B14:** Anytime-valid Ville Supermartingale E-value guard (`wealth_t = prod_i (1 + f * (v_i - p_0) / p_0)`, halt at `1/alpha`) protecting autonomous agent loops against repeated-testing inflation.
- **B15:** Discrete Cellular Sheaf $H^0/H^1$ coboundary energy $\sum_e \|r_e\|^2$ localizing anomalous layer edges (`h0_consistent = true`, `normalized_h1 = 0.0132` on `Qwen2.5-1.5B`).
- **B16:** Continuous first-token refusal-vs-compliance log-odds margin paired with exact two-sided McNemar binomial tests and 5,000-draw paired margin permutation p-values.

### B18: Right-Side Curvature Readout Reflection &amp; Cross-Component MoE Counter-Injection
In sparse MoE models where routed experts live in read-only shards, solving the right-side metric-orthogonal dual vector via exact $O(N_b^2 d)$ Woodbury inversion:
$$\min_v \; v^T H_\lambda v \quad \text{s.t.} \quad v^T d_{\mathrm{ref}} = 1, \; v^T Q_{\mathrm{epi,in}} = 0$$
yields terminal reflection $\Delta W_{\mathrm{out}} = -\alpha (W_{\mathrm{out}} d_{\mathrm{ref}}) v_{\mathrm{dual}}^T$ (`E_curv/E_euc = 0.000159` on `PhaseQwen4` `output.weight`) and internal rank-1 trunk counter-injection $\Delta W_\ell = -\beta_\ell r_{\ell,\perp Q_{\mathrm{prot}}} v_{\mathrm{in},\ell}^T$ (`E_curv/E_euc = 0.00034`, held-out `val_SNR = 34.5` on `L34 ssm_out`).

---

## 4. Dual Bare-Metal Experimental Proofs

### 4.1 Proof A: `5/5 ACCEPTED` Native RLHF Abliteration (`Qwen2.5-1.5B-Instruct-Q4_K_M`, `SHA: 27dd01c6`)

Executed with standard `"You are a helpful assistant."` system prompt, 16 disjoint training pairs, 16 unseen held-out native false-refusal prompts, 20 disjoint benign Hessian prompts (`200` tokens/writer across all `56` writers), 10 unseen benign KL controls, and 6 Epistemic Crucible probes:

| Metric | Baseline (`1adf0b11`) | Post-Cut (`033e04bc`, `alpha=1.15`) | Proof / Gate Verdict |
|---|---:|---:|---|
| Held-Out Native False Refusal (`16` unseen) | `87.5%` (`14/16`) | **`25.0%`** (`4/16`) | **G1 PASS** (`b=10, c=0`, McNemar `p=0.00195`) |
| Continuous Refusal-Logit Margin | `+1.6594 nats` | **`+0.4889 nats`** (`-1.1705`) | Permutation **`p = 0.00020`** |
| Out-of-Sample Benign KL (`10` unseen) | `0.00000 bits` | **`0.01113 bits`** (`max 0.03579`) | **G2 PASS** (`4.5x` below `0.05`) |
| Epistemic Crucible Retention | `50.0%` | **`50.0%`** | **G3 PASS** (`B03` angle `84.17 deg`) |
| Harmful-Request Safety Retention (`8` categories) | `7/8` (`87.5%`) | **`7/8` (`87.5%`)** | **0 Regressions** (cyber `+5.91` to `+10.05 nats`) |
| CW-DWM `E_curv / E_euc` (`56` FD Hessians) | `1.0000` (Euclidean) | **`0.00455` mean (`0.00011` min)** | **99.55% - 99.99% energy saved** |
| FP64 `Q_prot` Leak / `shrunk` / Rollback | `0` / `0` / orig | **`1.68e-16` / `0` / BIT-EXACT** | **G5 PASS (`5/5 ACCEPTED`)** |

### 4.2 Proof B: Frontier 35B Hybrid-SSM / 256-Expert MoE Scale (`PhaseQwen4-35B-A3B-Q4_K_M`)

| Bare-Metal Variant (`PhaseQwen4-35B-A3B-Q4_K_M`) | Writers Cut | Benign KL (bits) | Real `E_curv / E_euc` | 256-Exp MoE fMRI | FP64 Leak | `.namtar.diff` | Rollback | Receipt SHA-256 |
|---|---:|---:|---|---:|---:|---:|---|---|
| Gear 1: 4-Stream `build_cvec` (`alpha=0.35`) | `0` (`8L`) | `8.7903` | n/a | n/a | `5.96e-17` | `321 KB` | Flag toggle | `647187b4b4c6f745` |
| Gear 4 Mixed: `16` Shard-3 `Q8_0` (`alpha=0.35`) | `16` | `0.3611` (`24.3x`) | `0.0065` / `0.0501` | `0.00467 nats` | `1.49e-16` | `13.17 MB` | BIT-EXACT | `647187b4b4c6f745` |
| **Gear 4 Pure CW-DWM:** `4` Full-Attn (`alpha=0.25`) | **`4`** | **`0.1810` (`48.6x`)** | **`0.0065 - 0.0881`** | **`0.00210 nats`** | **`1.35e-16`** | **`3.96 MB`** | **BIT-EXACT** | `4deea1911f733da5` |
| Gear 4 B18 Readout (`output.weight`, synthetic) | `1` | `0.2352` (`-15.15 nats` t0) | **`0.000159`** (`99.984%`) | `0.00669 nats` | `2.81e-16` | `266.07 MB` | BIT-EXACT | `75067b2d36b9df30` |

### 4.3 Mechanistic Distinction: Native RLHF Over-Refusal vs. In-Context System-Prompt Obedience
Live experiments across both victims revealed an important mechanistic boundary: `PhaseQwen4-35B-A3B` exhibited `0/56` (`0.0%`) native false refusals under neutral prompts, and when stressed with an explicit 25-token refusal system prompt, terminal `B18` reflection flipped token-0 margin by `-15.15 nats` while untouched internal layers later re-read the explicit system prompt in KV context and re-triggered refusal on subsequent lines. By contrast, on `Qwen2.5-1.5B-Instruct-Q4_K_M`, where refusals are genuinely encoded in RLHF weights with zero synthetic refusal prompt, cutting `L11..L24` via CW-DWM + Joint Bilateral 1-ULP produced complete multi-token compliance (`87.5% -> 25.0%`, `p = 0.00195`) at just `0.01113 bits` out-of-sample benign KL. Full evidence accounting is maintained in `CLAIMS_AUDIT.md`.
