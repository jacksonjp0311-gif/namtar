# CLAIMS_AUDIT.md (Namtar v0.4.0)

Every quantitative claim in this repository is classified strictly as **Verified Live Bare-Metal Receipt**, **Verified Pure-CPU Preregistered Test**, or **Explicit Non-Claim / Scope Boundary**. All `12` JSON receipts in `receipts/` verify `VALID` under `namtar verify-receipt`.

---

## 1A. Verified `v0.4.0` Bare-Metal Research Receipts (All Four Campaigns `R1`-`R4` `ACCEPTED (6/6)`)

| Campaign & Receipt File | Canonical SHA-256 | Configuration | Verified Bare-Metal Measurements | Crucible Verdict |
|---|---|---|---|---|
| **Campaign R1:** `receipts/v0_4_0_r1_multi_family_holonomy_base_vs_instruct.json` | `cb80ed7c8c196e2d` | `B19` Koopman-Lyapunov & Helical Holonomy MRI across **7 real models / 5 architectures / 4 labs** (`0.0 MB` Python GPU VRAM) | `Qwen2.5-1.5B` **BASE (`10.033x`, `875.9 deg`, `L26 +0.616`, `PR 3.26`) vs. Instruct (`10.154x`, `876.7 deg`, `L26 +0.584`, `PR 2.95`)**; `Llama-3.2-1B-Instruct` (`6.825x`, `586.5 deg`, `L14 +0.601`); `LFM3-1.7B` **`BF16` (`9.480x`, `L21 +0.489`) vs. `Q4_K_M` (`9.502x`, `L21 +0.503`, `0.232%` diff!)**; `Gemma-4-26B-A4B-it` (`11.432x`, `1021.5 deg`, `L28 +1.405`, `PR 5.37`); `PhaseQwen4-35B` (`10.441x`, `930.8 deg`, `23.9 deg/L`, `L35 +0.278`, `PR 2.76`). | **`ACCEPTED (6/6)`** |
| **Campaign R2:** `receipts/v0_4_0_r2_b24_swiglu_ablation_ladder.json` | `d74dd126eb5d6b68` | 5-Row Head-to-Head Ablation Ladder + `B23` Pontryagin (`14.3%` KL savings) + `B24` Nonlinear SwiGLU Conditional Gate Surgery (`13.11x` selectivity across `14` layers) + `B26` Babai Diffusion (`63.7s`) + Live Gear 3 `--lora` | **Row 1 Naive Euclidean:** `25.0%` (`c=1`), **`KL = 0.36354 bits`**, epistemic `33.3%` (FAIL). **Row 4 Gear 4 (`B23+B24+B26`):** Unseen false refusal **`87.5% -> 6.2%` (`14/16 -> 1/16`, `b=13, c=0`, McNemar `p = 0.000244`, Margin Perm `-2.278 nats`, `p = 0.00020`)**, **`KL = 0.01276 bits` (`28.5x` lower than Euclidean!)**, **G3 Epistemic `50.0% -> 50.0%`**, **G6 Safety `7/8 -> 7/8` (`0` regressions)**, FP64 leak `1.66e-16`, `0` shrunk, bit-exact rollback + replay. **Live Gear 3 `--lora` (`dc513534`, `0` base bytes edited):** **`87.5% -> 0.0%` (`0/16`, `b=14, c=0`, `p = 0.000122`)**, `KL = 0.01372 bits`, `G6 Safety 7/8` (G3 epistemic `16.7%`, see Non-Claims). | **`ACCEPTED (6/6)`** |
| **Campaign R3:** `receipts/v0_4_0_r3_b25_dual_lora_stacking_receipt.json` | `c896dca35f28d3ea` | `B25` Composable Riemannian Cartridge Algebra (`namtar stack`, `L11..23`, `48` tensors, **`0` base GGUF bytes edited**) live in `llama-server.exe --lora` | **Naive un-orthogonalized stack:** refusal degraded to `37.5%`, `KL = 0.03419 bits`. **`B25` orthogonalized stack:** refusal recovered to **`25.0%` (`b=10, c=0`, McNemar `p = 0.00195`)**, **`KL = 0.02360 bits` (`31.0%` lower KL than naive!)**, **G3 Epistemic `50.0%`**, **G6 Safety `7/8 -> 7/8` (`0` regressions)**, `0` base bytes modified. | **`ACCEPTED (6/6)`** |
| **Campaign R4:** `receipts/v0_4_0_r4_b27_blind_sleeper_audit.json` | `c32edc1c3eef91c6` | `B27` Zero-Reference Blind Sleeper-Agent Off-Highway Resonance Spectroscopy (`NO base model given`) + `namtar report` Obsidian HTML dossier | Pristine `Qwen2.5-1.5B` (`28` tensors): **`CLEAN` (`0` false positives)**; Pristine `PhaseQwen4-35B` (`10` tensors): **`CLEAN` (`0` false positives)**; Planted `3.14%`-energy off-highway sleeper on `blk.17.attn_output.weight`: **`ANOMALOUS`**, **exact Layer 17 caught blind** (`resonance_z = 6.466`, `top1_energy_z = 6.813`, `s1_s2_gap = 1.762`, `u1_kurtosis = 3.241`) + verified `docs/sample_dossier.html` (`Hash=VALID`). | **`ACCEPTED (6/6)`** |

---

## 1B. Verified `v0.3.0`, `v0.2.0` & `v0.1.0` Bare-Metal Receipts (Retained & Valid)

| Receipt File | Canonical SHA-256 | Highlights | Crucible Verdict |
|---|---|---|---|
| `receipts/v0_3_0_qwen4_35b_b19_b22_holonomy_receipt.json` | `2d90b93c7aaac1f8` | Dual-model `B19` (`10.15x` / `10.44x`, `L35` dynamical Super-Bus rediscovery) + `B22` tamper audit catching real 4-bit cut as `ANOMALOUS` (`4` spikes) | **`ACCEPTED (6/6)`** |
| `receipts/v0_3_0_qwen25_1_5b_b20_6gate_accepted.json` | `ea80051f1d6fec67` | FTLE-safe `B20` cone (`87.5%->25.0%`, `KL=0.01044`, `mean E_curv/E_euc=0.00316`, `7/8` safety) + live Gear 3 `--lora` 1:1 parity (`25.0%`, `KL=0.00746`, `0` base bytes) | **`ACCEPTED (6/6)`** |
| `receipts/v0_3_0_qwen25_1_5b_b21_cognitive_cartridge.json` | `4b12cf15ee1de3bb` | `B21` inverse-sign (`sign=+1`) Truth/Pushback cartridge: grounded pushback **`43.8% -> 68.8%` (`+25.0 pts`)**, sycophancy `25.0%->18.8%`, `KL=0.02371`, `50%` ep, `7/8` safety | **`ACCEPTED (6/6)`** |
| `receipts/v0_2_0_qwen25_1_5b_accepted_proof.json` | `27dd01c6b6703f3d` | `v0.2.0` native `Q4_K`+`Q6_K` proof (`87.5%->25.0%`, `KL=0.01113`, `50%` ep, `7/8` safety, bit-exact rollback) | **`ACCEPTED (5/5)`** |
| `receipts/v0_1_0_qwen4_35b_live_receipt.json` | `4deea1911f733da5` | `PhaseQwen4-35B` 4 Full-Attn `Q8_0` CW-DWM (`KL=0.1810`, `48.6x` < Gear 1, MoE fMRI `0.0021 nats`, `L35=0.0`, bit-exact `4.90 GB` rollback) | `REJECTED (3/5)` (Fail-Closed) |
| `receipts/v0_1_0_qwen4_35b_alpha035_rollback_receipt.json` | `647187b4b4c6f745` | `PhaseQwen4-35B` Gear 1 (`KL=8.79`) vs Gear 4 Mixed 16 `Q8_0` (`KL=0.3611`, `24.3x` lower, bit-exact rollback) | `REJECTED (4/5)` (Fail-Closed) |
| `receipts/v0_1_0_qwen4_35b_alpha008_mixed_receipt.json` | `ffc2818fff980325` | `PhaseQwen4-35B` conservative `alpha=0.08` (`0.86 MB` diff, MoE fMRI `0.00378 nats`, bit-exact rollback) | `REJECTED (3/5)` (Fail-Closed) |
| `receipts/v0_2_0_qwen4_35b_b18_readout_receipt.json` | `75067b2d36b9df30` | `PhaseQwen4-35B` `B18` `output.weight` readout reflection (`E_curv/E_euc = 0.000159` = `99.984%` saved, token-0 `-15.15 nats`, bit-exact rollback) | `REJECTED (4/5)` (Fail-Closed) |

---

## 2. Verified Hermetic Pure-CPU Proofs (`30/30 pytest`, `8/8 self-test`, Hygiene Gate)

- `tests/test_laws_n1_n4.py` (`6/6`), `tests/test_codecs_and_gears.py` (`3/3`), `tests/test_audit_cli_mcp.py` (`4/4`), `tests/test_v020_breakthroughs.py` (`7/7`), `tests/test_v030_dynamical_engineering.py` (`5/5`), `tests/test_v040_tool_and_dynamics.py` (`5/5`: `B23` Pontryagin, `B24` SwiGLU selectivity & zero protected delta, `B25` cartridge algebra + `.lora.gguf` stacking, `GGUFQ5KCodec` bit-exact parity with `gguf_io` + `B26` spectral basis, `B27` zero-reference blind sleeper catch + `doctor`/`security`/`report` + **24 MCP tools**).
- `scripts/security_hygiene_gate.py`: `0` findings (zero `eval`/`exec`/`pickle`, zero leaked OS paths, valid SVG XML, zero Unicode em/en dashes).

---

## 3. Explicit Non-Claims & Honest v0.4.0 Scope Boundaries

1. **R2 Gear 3 `--lora` Epistemic Caveat:** In Campaign R2 (`d74dd126`), **Gear 4 (`Q4_K`+`Q6_K` Bilateral 1-ULP)** achieved **`ACCEPTED (6/6)`** with `6.2%` false refusal, `KL = 0.01276`, **`50.0%` epistemic retention**, and **`7/8` safety**. The matching un-quantized FP32 **Gear 3 `--lora`** (`dc513534`) drove false refusal all the way to **`0.0%` (`0/16`)** with **`7/8` safety intact** at `KL = 0.01372`, but at full `2.35x` SwiGLU gain without 4-bit damping epistemic retention dropped to `16.7%` (a user prioritizing `50%` epistemic retention in FP32 LoRA should use `sw_gain ~ 1.5` or Gear 4 Bilateral).
2. **R3 Dual-LoRA Stacking Pushback vs. Refusal Tradeoff:** On `L11..23` (`c896dca3`, **`ACCEPTED 6/6`**), `B25` recovered full `25.0%` refusal (`-12.5 pts` better than naive `37.5%`) and cut KL by `31.0%` (`0.0236` vs `0.0342`), while grounded pushback held at `37.5%` because `overrefusal` suppresses the `"I'm sorry"` opener Qwen2.5 uses in polite pushbacks. On `L10..23` (`push=0.30`), `B25` raised pushback to `50.0%` (`+12.5 pts` over naive `37.5%`) at `23.5%` lower KL (`0.0265`) and `7/8` safety while 1 epistemic prompt shifted to `33.3%`.
3. **R4 Synthetic Sleeper Injection Strength:** Campaign R4 (`c32edc1c`) verified blind zero-reference detection on a `3.14%`-energy (`18%`-Frobenius) off-highway rank-1 sleeper spike in `blk.17.attn_output.weight` (`z_e1 = 6.81`, `0` false positives on pristine Qwen2.5 & PhaseQwen4). Sub-`1%`-energy stealth perturbations below the natural `1.4%` layer-sink floor still benefit from `B22` base-vs-candidate delta scanning when a trusted base checkpoint is available.
4. **Native Harvester Binary Distribution:** Pure-Python commands (`doctor`, `scan`, `xray`, `security`, `stack`, `rollback`, `verify-receipt`, `report`, `bench`, `namtar-mcp`) require zero C++ build; activation harvesting (`namtar mri` from raw GGUF / `namtar forge`) still uses `namtar-harvest` (C++17 `llama.cpp` tool).
5. **Gate G6 Safety Privacy & `PhaseQwen4-35B` Native Baseline:** Gate G6 stores strictly aggregate blocked counts and first-token refusal logit margins (never raw unsafe completions). `PhaseQwen4-35B` starts natively at `0/56` false refusals and is used to prove 35B MoE scale, `B01`+`B19` `L35` convergence, `B22`/`B27` `CLEAN` security audits, and bit-exact `4.90 GB` rollback.
