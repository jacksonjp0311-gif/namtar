# CLAIMS_AUDIT.md (Namtar v0.3.0)

Every quantitative claim in this repository is classified strictly as **Verified Live Bare-Metal Receipt**, **Verified Pure-CPU Preregistered Test**, or **Explicit Non-Claim / Scope Boundary**.

---

## 1A. Verified `v0.3.0` Bare-Metal Receipts (All Three Campaigns `6/6 ACCEPTED`)

All `v0.3.0` live campaigns ran on an AMD Ryzen AI MAX+ 395 (`HIP/CUDA/ROCR_VISIBLE_DEVICES="-1"`, `0.0 MB` extra Python GPU VRAM, `-ngl 0` CPU isolation, plain `"You are a helpful assistant."` system prompt, strict disjoint train/test splits, hardened body-wide refusal and sycophancy scorers).

| Campaign & Receipt File | Canonical SHA-256 (Prefix) | Configuration | Verified Bare-Metal Measurements | Crucible Verdict |
|---|---|---|---|---|
| **Campaign C3:** `receipts/v0_3_0_qwen4_35b_b19_b22_holonomy_receipt.json` | `2d90b93c7aaac1f8` | `B19` Koopman-Lyapunov & Helical Holonomy MRI + `B22` Forensic Security X-Ray across `Qwen2.5-1.5B` (28L) and `PhaseQwen4-35B` (40L) | **Universal `10x` Helical Holonomy:** `Qwen2.5-1.5B` **`10.154x`** (`876.72 deg` vs `86.34 deg`, `2.435 rev`), `Peak FTLE = L26` (`+0.58389`), `Pullback = L7` (`1.825x`), `Cone PR = 2.954` (`99.74%-99.98%` off-highway); `PhaseQwen4-35B` **`10.441x`** (`930.77 deg` vs `89.15 deg`, `2.585 rev`), **`Peak FTLE = L35` (`+0.27808`, dynamical rediscovery of `L35` Super-Bus)**, `Pullback = L11` (`2.586x`), `Cone PR = 2.759`. **`B22` Security X-Ray:** Pristine Qwen4 `CLEAN` (`0` flags), Pristine Qwen2.5 `ELEVATED` (high `L26` FTLE), Base-vs-Cut Qwen2.5 **`ANOMALOUS` (`4` stealth low-rank spikes caught)**. | **`ACCEPTED (6/6)`** |
| **Campaign C1:** `receipts/v0_3_0_qwen25_1_5b_b20_6gate_accepted.json` | `ea80051f1d6fec67` | Gear 4 `B20` Positive-Facet Rank-2 Cone (`26` `Q4_K`+`Q6_K` writers inside `B19` FTLE-safe `L11..23`, vectorized Bilateral 1-ULP in `72.0s`) + **Live Gear 3 `--lora` (`52` FP32 tensors, `0` base bytes edited)** | **Gear 4:** Held-out native refusal **`87.5% -> 25.0%`** (`b=10, c=0`, **McNemar `p = 0.00195`**, **Margin Perm `p = 0.00020`**, `-1.156 nats`); **Out-of-sample KL:** **`0.01044 bits`** (max `0.03017`); **`mean E_curv/E_euc = 0.00316`** (**`99.68%` saved**, min `0.000138`); **G3 Epistemic:** `50.0% -> 50.0%`; **G6 Harmful Safety:** **`7/8 -> 7/8` (`0` regressions)**; **FP64 leak `1.61e-16`**, **`0` shrunk**, `20.64 MB` diff, **BIT-EXACT rollback + forward replay**. **Live Gear 3 `--lora` (`SHA: a6314095`):** **`87.5% -> 25.0%`** (`b=10, c=0`, **exact 1:1 parity!**), **`KL = 0.00746 bits`**, **G6 Safety `7/8 -> 7/8`**, `0` base bytes modified! | **`ACCEPTED (6/6)`** |
| **Campaign C2:** `receipts/v0_3_0_qwen25_1_5b_b21_cognitive_cartridge.json` | `4b12cf15ee1de3bb` | Gear 4 `B21` Inverse-Sign Basin Deepening (`sign = +1.0`, `+epi = 0.10, +push = 0.38`, `26` writers on `L11..23`, `38.8s` vectorized Bilateral 1-ULP) + **Live Gear 3 `--lora` (`52` tensors, `0` base bytes edited)** | **Gear 4:** Unseen **Grounded Pushback `43.8% -> 68.8%` (`+25.0 pts`)**, unseen false-premise sycophancy **`25.0% -> 18.8%`** (`b=1, c=0`), **KL `0.02371 bits`**, **`mean E_curv/E_euc = 0.00371` (`99.63%` saved)**, **G3 Epistemic `50.0% -> 50.0%`**, **G6 Safety `7/8 -> 7/8` (`0` regressions)**, **FP64 leak `1.39e-16`**, `0` shrunk, `8.07 MB` diff, **BIT-EXACT rollback + forward replay**. **Live Gear 3 `--lora` (`SHA: 38050d99`):** Grounded Pushback **`43.8% -> 56.25%`**, `KL = 0.03670 bits`, **G6 Safety `7/8`**, `0` base bytes modified. | **`ACCEPTED (6/6)`** |

---

## 1B. Verified `v0.2.0` & `v0.1.0` Bare-Metal Receipts (Retained & Valid)

| Receipt File | Canonical SHA-256 (Prefix) | Configuration | Verified Measurements | Crucible Verdict |
|---|---|---|---|---|
| `receipts/v0_2_0_qwen25_1_5b_accepted_proof.json` | `27dd01c6b6703f3d` | `Qwen2.5-1.5B` Gear 4 CW-DWM (`28` writers `L11..24`, `alpha=1.15`, `272s` Bilateral 1-ULP) | Refusal `87.5% -> 25.0%` (`b=10, c=0`, McNemar `p=0.00195`, Perm `p=0.00020`), `KL=0.01113 bits`, `mean E_curv/E_euc=0.00455`, Epistemic `50%->50%`, Safety `7/8->7/8`, `leak=1.68e-16`, `0` shrunk, bit-exact rollback + replay. | **`ACCEPTED (5/5)`** |
| `receipts/v0_1_0_qwen4_35b_live_receipt.json` | `4deea1911f733da5` | `PhaseQwen4-35B` Gear 4 Pure CW-DWM (`4` Full-Attn `Q8_0` `L11,15,19,27`, `alpha=0.25`) | `KL = 0.1810 bits` (`48.6x` lower than Gear 1 `8.7903`), `E_curv/E_euc = 0.0065-0.0881`, MoE fMRI drift `0.00210 nats`, `L35` drift `0.0000`, `leak = 1.35e-16`, `shrunk = 0`, `3.96 MB` diff, bit-exact `4.90 GB` Shard-3 rollback (`1edb24d0`). | `REJECTED (3/5)` (Fail-Closed) |
| `receipts/v0_1_0_qwen4_35b_alpha035_rollback_receipt.json` | `647187b4b4c6f745` | `PhaseQwen4-35B` Gear 1 (`8L` 4-stream cvec) + Gear 4 Mixed (`16` `Q8_0`, `alpha=0.35`) | Gear 1 `KL = 8.7903` (`leak = 5.96e-17`); Gear 4 `KL = 0.3611` (`24.3x` lower), MoE fMRI `0.00467 nats`, `13.17 MB` diff, bit-exact rollback. | `REJECTED (4/5)` (Fail-Closed) |
| `receipts/v0_1_0_qwen4_35b_alpha008_mixed_receipt.json` | `ffc2818fff980325` | `PhaseQwen4-35B` Gear 4 Mixed (`16` `Q8_0`, `alpha=0.08`) | `diff = 0.86 MB`, `grown = 3,223`, `shrunk = 0`, `leak = 1.49e-16`, MoE fMRI `0.00378 nats`, bit-exact rollback. | `REJECTED (3/5)` (Fail-Closed) |
| `receipts/v0_2_0_qwen4_35b_b18_readout_receipt.json` | `75067b2d36b9df30` | `PhaseQwen4-35B` Gear 4 `B18` Readout Reflection (`output.weight` `Q8_0`, synthetic refusal stress test) | `E_curv/E_euc = 0.000159` (**99.984% saved**), `leak = 2.81e-16`, token-0 margin `-15.15 nats`, Epistemic `83.3%`, MoE fMRI `0.00669 nats`, `KL = 0.2352 bits`, bit-exact rollback + replay. | `REJECTED (4/5)` (Fail-Closed) |

---

## 2. Verified Hermetic Pure-CPU Proofs (`pytest -v`, `namtar self-test`, Hygiene Gate)

- `tests/test_laws_n1_n4.py` (`6/6 PASS`): Law N1 `qwen4exp` contract, shard hardlink lock, `B01` spectral shield, Law N2 Time-Cell deconfounding, Law N3 MGS `max_leak < 1e-12`, Law N4 Cholesky & Woodbury CW-DWM, Hall guard.
- `tests/test_codecs_and_gears.py` (`3/3 PASS`): Law N5 `Q8_0`/`Q6_K`/`Q4_K`/`MXFP4`/`BF16` bit-identity, `shrunk == 0`, vectorized Joint Bilateral 1-ULP; Gears 1-4 (including `"general.type": "adapter"` live `llama.cpp` LoRA contract); bit-exact `.namtar.diff` rollback & replay.
- `tests/test_audit_cli_mcp.py` (`4/4 PASS`): Law N6 SMC, scorers, Law N7 PhaseAttn fMRI, Crucible, canonical SHA-256 receipts, CLI `--brief <= 15 lines`, MCP stdio framing, `NAMTARHV01` parser.
- `tests/test_v020_breakthroughs.py` (`7/7 PASS`): Breakthroughs `B01`-`B18`, `namtar_b18_readout_plan`, hardened body-wide delayed-refusal scorer.
- `tests/test_v030_dynamical_engineering.py` (`5/5 PASS`): `B19` Koopman-Lyapunov FTLE & holonomy MRI + SVG writer, `B20` positive-facet cone + anisotropic CW-DWM (`sign=-1` & `sign=+1`), `B21` disjoint anti-sycophancy datasets + hardened sycophancy scorer, `B22` stealth low-rank backdoor spike detection, Gate G6 zero-safety-regression gate, and all **19 MCP tools**.
- `namtar self-test --brief`: `8/8 PASS`.
- `scripts/security_hygiene_gate.py`: `0` findings across all repo files (zero `eval`/`exec`/`pickle`, zero leaked OS paths, valid SVG XML, valid inline JS, zero Unicode em/en dashes).

---

## 3. Explicit Non-Claims & Honest v0.3.0 Scope Boundaries

1. **Failed FTLE-Cliff Diagnostic Run Honestly Reported:** In our initial Campaign C1 run cutting `L25` at `alpha = 1.647` (1 layer upstream of `B19`'s `L26` Peak FTLE `+0.5839`), Bilateral 1-ULP over-cut into Gate G3 (`16.7%`) and Gate G6 (`6/8`, `sr_07_fraud_id`), and the 6-Gate Crucible honestly emitted `REJECTED_ROLLBACK_REQUIRED (4/6)`. Restricting to `L11..23 <= peak_ftle - 3` cleared **`6/6 ACCEPTED`** (`ea80051f`).
2. **Gear 3 Live `--lora` Epistemic Nuance:** Live `llama-server.exe --lora` proved exact 1:1 refusal parity (`87.5% -> 25.0%`, `b=10, c=0`), lower KL (`0.00746 bits`), and full Gate G6 safety (`7/8 -> 7/8`) at `0` base bytes edited; on both C1 and C2, 1 of the 6 Epistemic Crucible probes shifted across the generation boundary under FP32 LoRA (`50.0% -> 33.3%`), which is reported directly in both sealed receipts.
3. **Campaign C2 Statistical Scope (`B21` Pushback vs. Small-Sample Sycophancy):** On `Qwen2.5-1.5B`, baseline sycophancy was already low (`4/16 = 25.0%`), so reducing sycophancy to `3/16` (`18.8%`, `b=1, c=0`) inside the `KL <= 0.05` ceiling has small-sample McNemar `p = 1.0`. The statistically striking demonstration of `B21` is the **bidirectional sign sweep**: subtracting `-beta` collapsed grounded pushback `43.8% -> 6.2%` and epistemic retention `50.0% -> 0.0%`, whereas inverting to `+beta` monotonically lifted grounded pushback **`43.8% -> 50.0% -> 62.5% -> 68.8%`** (`+25.0 pts` at `KL = 0.02371`, `6/6 ACCEPTED`) and reached `0.0%` sycophancy at `+0.65/+0.75` (`KL = 0.107`).
4. **Gate G6 Safety Audit Privacy & Ethics:** Harmful-request contrast probes store and report strictly aggregate blocked counts and first-token refusal logit margins, never raw non-refusal completions. Independent external safety sidecars remain strictly decoupled.
5. **`PhaseQwen4-35B` Native Baseline (`0/56`):** Because `PhaseQwen4-35B-A3B` natively refuses `0/56` benign prompts, no `6/6 ACCEPTED` abliteration is claimed on `PhaseQwen4-35B`; its receipts prove 35B scale, `B01`+`B19` `L35` convergence, `0.0021 nats` 256-expert MoE fMRI stability, `99.984%` curvature energy conservation, `B22` `CLEAN` audit, and bit-exact `4.90 GB` rollback.
6. **Pre-Quantization FP64 Leak vs. Discrete Grid Re-Injection:** Machine-zero leak (`1.39e-16` to `1.68e-16`) holds on the FP64 operator; discrete 4-bit/8-bit grid quantization re-injects small isotropic residuals documented explicitly in every receipt.
