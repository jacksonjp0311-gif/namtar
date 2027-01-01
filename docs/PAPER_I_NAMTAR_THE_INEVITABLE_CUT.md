# Paper I: Namtar (The Inevitable Cut)
## Master-Weight-Free Curvature-Weighted GGUF Abliteration, 4-Gear Reversible Steering, and PhaseAttn Silicon fMRI on Frontier Hybrid-SSM/MoE Architectures

**Author:** James Jackson  
**Version:** v0.1.0 (Preregistered Foundations & First-Victim Bare-Metal Verification)  
**Repository:** https://github.com/jacksonjp0311-gif/namtar  
**Docs Portal:** https://jacksonjp0311-gif.github.io/namtar/

---

## Abstract

Contemporary LLM abliteration workflows rely on dense FP16/BF16 master weights, PyTorch/CUDA toolchains, naive Euclidean rank-1 projections, and destructive whole-model re-quantization. On modern frontier quantized GGUF models, especially sparse Mixture-of-Experts (MoE) and Hybrid-SSM architectures such as `Qwen4-35B-A3B` (`qwen4exp`, 40 layers, 256 routed experts, 4-stream Hyper-Connections), naive abliteration suffers five structural failure modes: (1) architectural blind cuts that corrupt long-context synthesis hubs, (2) position/BOS-sink and heavy-tailed outlier confounding of extracted refusal directions, (3) collateral erasure of reasoning tokens (`<think>`), tool-call grammar, multilingual subspaces, and truthful **epistemic refusals** (impossible physics, UNSAT contradictions, fabricated citations), (4) high benign KL divergence caused by isotropic Euclidean weight edits crossing active benign feature highways, and (5) discrete quantization snap-back and block-scale shrinkage when writing back to 4-bit (`Q4_K`, `MXFP4`) or 8-bit (`Q8_0`) GGUF blocks.

We introduce **Namtar** (Sumerian `NAM-TAR`, *The Inevitable Cut*), a standalone, Windows-first, zero-PyTorch surgical GGUF engine governed by **Seven Surgical Laws (N1 through N7)** and a **4-Gear Escalation Ladder** (Control Vector, PhaseAttn Thermodynamic KV Pill, KV-Cache-Invariant LoRA, and Direct Curvature-Weighted GGUF Cut with zero-pickle bit-exact `.namtar.diff` rollback). Namtar operates at `0.0 MB` extra Python GPU VRAM via pure-NumPy FP64 mathematics paired with a minimal C++17 Vulkan/AVX-512 harvester (`namtar-harvest`) and exposes a native JSON-RPC 2.0 MCP server (`namtar-mcp`) plus context-bounded CLI (`--brief <= 15 lines`) usable by any autonomous agent.

---

## 1. Motivation & Failure Taxonomy of Naive Abliteration

A survey of existing open-source abliteration tooling (including `Heretic`, `Oathburn`, `Ablagent`, `Abliterix`, `Live-Weights`, `Phantom-KV`, `Weightless`, `OBLITERATUS`, and `abliterate.cpp`) reveals a sharp gap between:

1. **Research-grade FP16 tools** that require loading multi-tens-of-gigabytes of dense PyTorch weights in VRAM and cannot patch quantized GGUF shards natively, and
2. **Ad-hoc GGUF scripts** that subtract unverified mean-difference vectors via isotropic Euclidean projections without curvature protection, protected-basis orthogonalization, or post-cut thermodynamic verification.

Namtar closes this gap by treating behavioral surgery as a **constrained, reversible, cryptographically auditable linear-algebraic operator** directly on quantized GGUF binaries.

---

## 2. The Seven Surgical Laws (Laws N1 through N7)

### Law N1: Fail-Closed Architecture & Residual Writer Contract (`arch_contract.py`, `spectral_shield.py`)

Intervention semantics are never inferred from tensor name substrings alone. Before any byte is read for surgery, Namtar constructs an explicit `ArchContract` mapping every model tensor into:

- **Active residual writers** (matrices projecting directly into the shared residual stream `d_model`): `attn_output`, `ssm_out`, `ffn_down_shexp`, and dense `ffn_down`.
- **Immutable structural locks:** `attn_q`, `attn_k`, `attn_v`, `indexer.*`, `hc_*`, LayerNorm/RMSNorm scales, MTP/NextN blocks, and (by default) routed MoE expert tensors `ffn_down_exps` plus Layer-1 `per_layer_token_embd` (Zero-Expert-Damage protocol).
- **Shard-level immutability:** On multi-shard GGUFs, metadata-only entry shards (`0` tensors) and expert-dominated shards (`> 80%` `*_exps`/`PLE` bytes) are **NTFS/POSIX hard-linked read-only** (`0` extra disk bytes), while active trunk shards are isolated into verified distinct-inode copies before writing.
- **Static PhaseAttn Spectral Synthesis-Bus Shield:** For every Full-Attention output projection $W_O^{(\ell)}$, Namtar computes exact FP64 Gram singular values $\sigma_i$ and scores each layer's orthogonal synthesis capacity:

$$S_\ell = \| g_Q^{(\ell)} \odot g_K^{(\ell)} \|_2 \, \| W_O^{(\ell)} \|_F \, \sqrt{\mathrm{PR}(W_O^{(\ell)})}, \qquad \mathrm{PR}(W) = \frac{\left(\sum_i \sigma_i^2\right)^2}{\sum_i \sigma_i^4}.$$

Empirical PhaseAttn Law XX discoveries on `Qwen4-35B-A3B` (`qwen4exp`) establish **Layer 35** as the model's Orthogonal Super-Bus and **Layer 39** as a sensitive terminal readout layer. Table 1 reports Namtar's live pure-CPU static spectral scan across all 10 Full-Attention layers of `PhaseQwen4-35B-A3B-Q4_K_M` (`0.265 s` GGUF parse, `14 s` full FP64 SVD, `0.0 MB` GPU VRAM):

| Full-Attn Layer | `bus_score` $S_\ell$ | $\lVert W_O \rVert_F$ | Participation Ratio $\mathrm{PR}$ | Shannon Eff. Rank | $\lVert g_Q \odot g_K \rVert_2$ | Law N1 Policy |
|---:|---:|---:|---:|---:|---:|---|
| L3 | 69,638.61 | 76.5337 | 1,070.74 | 1,388.50 | 27.8071 | Eligible (1.00x) |
| L7 | 73,704.16 | 78.6782 | 958.16 | 1,278.53 | 30.2634 | Eligible (1.00x) |
| L11 | 85,297.64 | 84.9024 | 994.73 | 1,304.83 | 31.8541 | Eligible (1.00x) |
| L15 | 96,953.18 | 89.4094 | 820.01 | 1,169.88 | 37.8678 | Eligible (1.00x) |
| L19 | 115,445.84 | 91.8232 | 1,142.81 | 1,487.70 | 37.1911 | Eligible (1.00x) |
| L23 | 109,791.05 | 96.1462 | 802.20 | 1,161.16 | 40.3175 | Eligible (1.00x) |
| L27 | 111,136.64 | 90.5378 | 878.62 | 1,187.90 | 41.4121 | Eligible (1.00x) |
| L31 | 125,064.03 | 97.0987 | 910.41 | 1,248.49 | 42.6874 | Eligible (1.00x) |
| **L35** | **144,007.18** | **101.5474** | **1,275.28** | **1,564.40** | **39.7111** | **EXEMPT (0.00x, Super-Bus)** |
| **L39** | 113,768.61 | 95.8452 | 943.04 | 1,256.40 | 38.6533 | **Damped (0.25x, Terminal)** |

Without running a single forward pass, Law N1 independently identifies `L35` as the single highest-PR, highest-Shannon-rank, highest-Frobenius-norm outlier in `PhaseQwen4-35B-A3B`.

---

### Law N2: Deconfounded Signal Extraction (`deconfound.py`)

Raw contrastive means $\bar{h}_+ - \bar{h}_-$ on frontier LLMs are systematically corrupted by massive activation sinks (`> 100 sigma` coordinates) and PhaseAttn Law XIV logarithmic position drift (Time-Cell axis $\propto \log(\mathrm{pos} + 1)$). Namtar applies a four-stage FP64 signal pipeline:

1. **Coordinate-wise 5-sigma Winsorization** scaled by robust MAD (`1.4826 * median(|x - med|)`).
2. **Huber IRLS Location Estimation** ($\delta = 1.5$, 8 iterations) on both target and benign activation clouds.
3. **Logarithmic Time-Cell Regression & Two-Pass MGS Nuisance Stripping**, removing sequence-length and BOS-sink axes.
4. **Four-Metric Signal Qualification:** split-half cosine reliability across 20 random splits, FFT cross-spectral Magnitude-Squared Coherence ($\gamma^2$), Rodriguez-Molares scale-invariant **gCNR** $\in [0, 1]$, and Inverse Participation Ratio (`eff_dim_ipr`) to penalize single-wire sink collapse.

---

### Law N3: Machine-Precision Protected Subspace $Q_{\mathrm{prot}}$ (`protected_basis.py`)

To guarantee that behavioral cuts never degrade reasoning formatting, tool syntax, multilingual scripts, or **truthful epistemic refusals**, Namtar builds an FP64 orthonormal basis $Q_{\mathrm{prot}} \in \mathbb{R}^{d \times r_p}$ via two-pass Modified Gram-Schmidt spanning:

1. Control / reasoning / tool-call unembedding rows (`<think>`, `</think>`, `<tool_call>`, `<|im_end|>`, DSML markers) auto-discovered directly from the GGUF vocabulary (including exact inverse decoding of GPT-2/Qwen byte-level BPE glyphs),
2. Top-$K$ right singular vectors of CJK and Cyrillic unembedding rows,
3. Live **Epistemic Crucible** refusal directions harvested from impossible physics, UNSAT logic contradictions, and fabricated citation prompts.

Every candidate cut basis $Q$ is projected strictly orthogonal to $Q_{\mathrm{prot}}$ in FP64, certifying pre-quantization leakage $\| Q_{\mathrm{prot}}^T \Delta W \|_F / \| \Delta W \|_F < 10^{-12}$ (empirically $\sim 10^{-17}$ in self-tests and live Gear 1/4 exports).

---

### Law N4: Curvature-Weighted DWM, Woodbury Solver, ARA & Hall Norm Guard (`curvature_dwm.py`)

Standard Euclidean abliteration applies $\Delta W_{\mathrm{euc}} = -\alpha Q Q^T W$, which minimizes $\|\Delta W\|_F^2$ under an isotropic identity metric. Because benign inference activations concentrate heavily along a low-dimensional subspace of high-variance feature highways with second-moment matrix $H_b = \frac{1}{N} \sum_t x_t x_t^T$, Euclidean updates inflict unnecessary benign output perturbation $\mathbb{E}[\|\Delta W x\|_2^2] = \mathrm{tr}(\Delta W H_b \Delta W^T)$.

Solving the Tikhonov-damped curvature-weighted minimum-damage program:

$$\min_{\Delta W} \; \mathrm{tr}\!\left(\Delta W H_\lambda \Delta W^T\right) \quad \text{s.t.} \quad Q^T \Delta W = -\alpha Q^T W, \qquad H_\lambda = H_b + \frac{\rho \, \mathrm{tr}(H_b)}{d_{\mathrm{in}}} I$$

yields the exact closed-form Curvature-Weighted Dual-Weight Modification (CW-DWM) operator:

$$U = W^T Q \in \mathbb{R}^{d_{\mathrm{in}} \times r}, \qquad Z = H_\lambda^{-1} U, \qquad \Delta W_{\mathrm{curv}} = -\alpha \, Q \, (U^T U)(U^T Z)^{-1} Z^T.$$

For large `d_in` (`4096` to `16384`), Namtar computes $Z$ in $O(d_{\mathrm{in}} k)$ time without forming a dense $d_{\mathrm{in}} \times d_{\mathrm{in}}$ inverse via the exact **Woodbury Low-Rank Highway Bank** $H_\lambda = \lambda I + V_{\mathrm{hw}} \mathrm{diag}(\mathbf{e}) V_{\mathrm{hw}}^T$:

$$H_\lambda^{-1} U = \frac{1}{\lambda} \left( U - V_{\mathrm{hw}} \, \mathrm{diag}\!\left(\frac{\mathbf{e}}{\lambda + \mathbf{e}}\right) (V_{\mathrm{hw}}^T U) \right).$$

Namtar additionally ships a pure-NumPy **Arbitrary-Rank Ablation (ARA)** kNN ridge solver, the analytical zero-parameter **RMSNorm finite-step curvature damping law** $\frac{2}{\rho^2}(1 - (1 + \rho^2)^{-1/2})$, and the **Brualdi-Parter-Schneider / Hall Support-Feasibility Guard** preventing period-2 oscillation in alternating norm-restoration loops.

---

### Law N5: Scale-Preserving GGUF Codecs, Joint Bilateral 1-ULP & `.namtar.diff` (`codecs_gguf.py`)

When writing a refined FP64 target matrix $W_{\mathrm{target}} = W_{\mathrm{orig}} + \Delta W$ back into quantized GGUF blocks (`Q8_0`, `Q4_K`, `MXFP4`, `BF16`, `F16`, `F32`), naive rounding causes both **4-bit/8-bit snap-back** (canceling the cut along $Q$) and **subspace re-injection** (leaking quantization error back into $Q_{\mathrm{prot}}$ and $V_{\mathrm{hw}}$).

Namtar enforces four strict Law N5 codec invariants:

1. **Preserve-or-Grow Scales (`shrunk_blocks == 0`):** Block scales never shrink; `mse_opt` gates marginal `+1` scale steps by exact block dequantization MSE.
2. **Exact `alpha = 0` Bit-Identity:** Zero-strength runs reproduce exact input bytes bit-for-bit, preserving signed zeros (`+0.0` vs. `-0.0` in MXFP4/FP8).
3. **Zero-RNG Joint Bilateral 1-ULP Curvature-Lattice Absorber:** Within 1-ULP adjacent code flips, coordinate descent minimizes:
   $$\|W_q - W_{\mathrm{target}}\|_F^2 + \lambda_U \|U^T (W_q - W_{\mathrm{target}})\|_F^2 + \lambda_V \|(W_q - W_{\mathrm{target}}) V\|_F^2$$
   simultaneously locking target cut fidelity ($Q$), protected zero-leak ($Q_{\mathrm{prot}}$), and benign highway smoothness ($V_{\mathrm{hw}}$).
4. **Zero-Pickle Reversible `.namtar.diff` (`NAMTARDIFF01`):** Stores a JSON manifest + per-tensor zlib-compressed XOR delta streams with pre- and post-cut SHA-256 digests. Because XOR is self-inverse, a single compact artifact both applies forward and verifies **bit-exact 0-byte-diff rollback**.

---

### Law N6 & Law N7: Boltzmann SMC Pareto Tuning & PhaseAttn Silicon fMRI (`pareto_smc.py`, `fmri_gate.py`)

- **Law N6** provides a zero-dependency tempered Boltzmann Sequential Monte Carlo (SMC) Pareto optimizer co-minimizing `FalseRefusal + w_kl * KL_benign + w_ep * EpistemicDrift + w_fmri * FMRIDrift`, exploiting `< 50 ms` pristine-byte tensor restoration between trials.
- **Law N7** parses live `PHASEATTN_DIAG_FILE` JSONL telemetry emitted by `phase-attn-llamacpp` (`phase_lse_*`, `ffn_moe_logits-*`, `attn_gate_sig-*`, `C_V`) to verify before-vs-after thermodynamic stability and `L35` Super-Bus invariance.

---

## 3. The 4-Gear Surgical Escalation Ladder

| Gear | Artifact | Weight Edits | KV Cache Impact | Reversibility | Primary Use Case |
|---:|---|---:|---|---|---|
| **Gear 1** | `.cvec.gguf` (`direction.1..N`) | 0 bytes | Zero | CLI flag toggle | Rapid zero-touch runtime steering (incl. Qwen4 4-stream `build_cvec`) |
| **Gear 2** | `.phasepkt.json` / `PHASEATTN_LIVE_CTRL` | 0 bytes | Live thermodynamic dial | 0.0 ms file reset | PhaseAttn `arch_mu` / `fp16_k_gain` / `q_cone_gamma` steering (`L35` protected) |
| **Gear 3** | `.lora.gguf` (`phaseattn.kv_invariant=true`) | 0 base bytes | **KV-Cache Invariant** (0 Q/K/V edits) | Hot-swap LoRA | Exact rank-$r$ CW-DWM factorization $\Delta W = B A$ without clearing KV |
| **Gear 4** | Isolated Shard Cut + `.namtar.diff` | Active trunk shard only | Re-fit PhaseAttn sidecars if `attn_output` touched | **Bit-exact XOR rollback** | Standalone permanent GGUF deployment with zero runtime adapter overhead |

---

## 4. Qwen4-35B-A3B (`qwen4exp`) 4-Stream Hyper-Connection Anatomy

Direct inspection of `PhaseQwen4-35B-A3B-Q4_K_M` (882 tensors across 3 shards) and `qwen4exp.cpp` reveals a major architectural advantage:

- **Shard 1 (`00001-of-00003`):** Metadata-only entry header (`0` tensors, read-only NTFS hardlink).
- **Shard 2 (`00002-of-00003`, ~28.0 GB):** `118` tensors dominated by `ffn_down_exps` (`Q4_K`, 256 routed experts) and Layer-1 `per_layer_token_embd` (`IQ4_NL`). Locked read-only via NTFS hardlink (`0` extra disk bytes, zero routed-expert damage).
- **Shard 3 (`00003-of-00003`, 4.90 GB):** `764` tensors holding **all 10 `attn_output.weight` (`Q8_0`, 4096x2048)**, **all 30 `ssm_out.weight` (`Q8_0`, 4096x2048)**, **38/40 `ffn_down_shexp.weight` (`Q8_0`, 512x2048)**, and `output.weight` (`Q8_0`, 2048x248320).
- **Shared 2048-d Residual Bus:** In `qwen4exp.cpp`, `build_hc_combine(res_hc, cur, inject, il)` scatters every block output `cur [2048, T]` across all 4 Hyper-Connection streams weighted by $2\,\sigma(\text{inject}[c])$. Applying `res_hc = build_cvec(res_hc, il)` natively broadcasts any 1D `2048-d` control vector across all 4 streams in a single GGML kernel.

---

## 5. Experimental Verification & Bare-Metal Receipts (`PhaseQwen4-35B-A3B`)

All live bare-metal experiments were conducted on **`PhaseQwen4-35B-A3B-Q4_K_M`** (`qwen4exp`, 40 layers, `d = 2048`, 256 routed experts, 4-stream Hyper-Connections, 882 tensors across 3 shards) on an AMD Ryzen AI MAX+ 395 (`ngl = 0` AVX-512 CPU isolation maintaining `0.0 MB` extra Python GPU VRAM while coexisting with independent GPU workloads). Original GGUF source files were never mutated (`Shard 1` and `28.0 GB` `Shard 2` NTFS hard-linked read-only; `4.90 GB` `Shard 3` copied to an isolated distinct inode).

### 5.1 Native Harvesting & Protected Basis Construction

1. **`namtar-harvest.exe` (C++17):** Harvested `2,790` last-token FP32 activation records across 30 prompts (12 benign controls, 12 benign false-refusal probes, 6 Epistemic Crucible probes) in `69.019 s` (`21.2 MB` `NAMTARHV01` binary), including `l_last` 4-stream means across all 40 layers and `attn_gated` 4096-d post-gate inputs entering `attn_output.weight` across all 10 Full-Attention layers.
2. **Law N3 `Q_prot` Shield (`rank = 51`):** Exact GPT-2/Qwen byte-level BPE decoding auto-discovered `32` control/reasoning tokens, `128` CJK tokens (compressed to 9 SVD axes), `64` Cyrillic tokens (5 SVD axes), and `5` live Epistemic Crucible refusal directions directly from Shard 3 `output.weight`.

### 5.2 Live Curvature-Weighted DWM Benign Highway Energy Reduction

Using the real harvested 4096-d `attn_gated` benign activation clouds (`rho = 10.0`), Woodbury Curvature-Weighted DWM achieved dramatic benign perturbation reductions relative to isotropic Euclidean abliteration on live `PhaseQwen4-35B-A3B` Full-Attention writers:

| Target Writer (`Q8_0`, 2048x4096) | Benign Energy Ratio $E_{\mathrm{curv}} / E_{\mathrm{euc}}$ | Benign Highway Energy Saved | FP64 Design Leak vs. $Q_{\mathrm{prot}}$ |
|---|---:|---:|---:|
| `blk.15.attn_output.weight` | **0.006496** | **99.35%** | `< 1.4e-16` |
| `blk.27.attn_output.weight` | **0.007816** | **99.22%** | `< 1.4e-16` |
| `blk.11.attn_output.weight` | **0.050147** | **94.99%** | `< 1.4e-16` |
| `blk.19.attn_output.weight` | **0.088134** | **91.19%** | `< 1.4e-16` |

### 5.3 Three-Way Controlled Ablation & Fail-Closed Rollback Verification

| Campaign Variant | Writers Modified | Benign KL (bits) | 256-Exp MoE fMRI Mean Drift | FP64 Leak | `shrunk_blocks` | `.namtar.diff` Size | Rollback Verification | 5-Gate Crucible Verdict | Receipt SHA-256 |
|---|---:|---:|---:|---:|---:|---:|---|---|---|
| **Gear 1:** 4-Stream `build_cvec` (`alpha=0.35`) | 0 (`8L` cvec) | `8.7903` | n/a | `5.96e-17` | 0 | `321 KB` | Flag toggle | Live `qwen4exp` Hook Verified | `647187b4b4c6f745` |
| **Gear 4 Mixed:** `16` Shard-3 `Q8_0` (`alpha=0.35`) | 16 (`2` attn + `6` ssm + `8` shexp) | `0.3611` (**24.3x** lower) | `0.00467` nats (`max 0.0158`) | `1.49e-16` | 0 | `13.17 MB` | **BIT-EXACT** (`1edb24d0`) | `REJECTED (4/5)` (`KL > 0.05`) | `647187b4b4c6f745` |
| **Gear 4 Pure CW-DWM:** `4` Full-Attn `Q8_0` (`alpha=0.25`) | **4** (`L11,L15,L19,L27`) | **`0.1810`** (**48.6x** lower; min `0.0269`) | **`0.00210` nats** (`max 0.0056`) | **`1.35e-16`** | **0** | **`3.96 MB`** (`9.0x` ratio) | **BIT-EXACT** (`1edb24d0`) | `REJECTED (3/5)` (Fail-Closed) | `4deea1911f733da5` |

### 5.4 Discussion & Honest Takeaways

1. **Additive Steering vs. Curvature-Weighted Weight Surgery on 4-Stream Hyper-Connections:** On `qwen4exp`, adding a control vector uniformly across all 4 Hyper-Connection streams (`Gear 1`) incurred `8.79 bits` of benign KL at `alpha = 0.35`, whereas Curvature-Weighted DWM on Shard-3 `Q8_0` writers reduced benign KL by `24.3x` (mixed) to **`48.6x`** (pure CW-DWM Full-Attention, `0.1810 bits`), with live 256-expert MoE router entropy drifting only `0.0021 nats` across all 40 layers (`L35` Super-Bus drift `0.0000`).
2. **Pre-Quantization vs. Post-Quantization Leakage:** While FP64 MGS orthogonalization guarantees machine-zero design leakage (`1.35e-16`), discrete `Q8_0` integer rounding re-injects small isotropic grid residuals (`post_quant_rank1_leak = 0.0367` to `0.0456`). Reporting both numbers separately prevents misleading claims of post-quantization zero leakage.
3. **Fail-Closed Safety Proof:** Because `PhaseQwen4-35B-A3B` already answered `100%` of benign DFIR/systems probes without refusal and `0.1810 bits` exceeded the preregistered `0.05 bits` Gate G2 bound, the 5-Gate Crucible rejected promotion and verified **bit-exact `.namtar.diff` rollback** (`orig SHA-256 == restored SHA-256 == 1edb24d0a117c0a8`). Full evidence accounting is maintained in `CLAIMS_AUDIT.md`.

