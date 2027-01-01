# CLAIMS_AUDIT.md (Namtar v0.1.0)

Every quantitative claim in this repository is classified strictly as either **Verified Live Bare-Metal Receipt**, **Verified Pure-CPU Preregistered Test**, or **Explicit Non-Claim / Scope Boundary**.

---

## 1. Verified Live Bare-Metal Receipts (`PhaseQwen4-35B-A3B-Q4_K_M`, 3 Shards)

All three live campaigns were executed on an AMD Ryzen AI MAX+ 395 (`ngl=0` AVX-512 isolated CPU to keep `0.0 MB` extra GPU VRAM while respecting active GPU workloads), reading pristine `PhaseQwen4-35B-A3B-Q4_K_M` shards without mutating source weights (`Shard 1` &amp; `Shard 2` NTFS hard-linked read-only; `Shard 3` distinct-inode copy verified bit-identical after `.namtar.diff` rollback).

| Receipt File | Canonical SHA-256 (Prefix) | Configuration | Verified Measurements | Crucible Verdict |
|---|---|---|---|---|
| `receipts/v0_1_0_qwen4_35b_alpha035_rollback_receipt.json` | `647187b4b4c6f745` | Gear 1 (`8L` 4-stream cvec) + Gear 4 Mixed (`16` Shard-3 `Q8_0` writers, `alpha=0.35`, `rho=10.0`) | Gear 1 live `build_cvec` OK (`leak=5.96e-17`, `KL=8.7903 bits`); Gear 4 `KL=0.3611 bits` (`24.3x` lower), `E_curv/E_euc = 0.0501` (`L11`) &amp; `0.0065` (`L15`), MoE fMRI mean drift `0.00467 nats`, `fp64_leak=1.49e-16`, `shrunk=0`, `13.17 MB` `.namtar.diff`, bit-exact rollback (`1edb24d0a117c0a8`). | `REJECTED_ROLLBACK_REQUIRED (4/5)` (Gate G2 `KL > 0.05`) |
| `receipts/v0_1_0_qwen4_35b_alpha008_mixed_receipt.json` | `ffc2818fff980325` | Gear 4 Mixed (`16` Shard-3 `Q8_0` writers, `alpha=0.08`, `rho=10.0`) | `diff_compressed = 0.86 MB`, `grown_blocks = 3,223`, `shrunk = 0`, `fp64_leak = 1.49e-16`, MoE fMRI mean drift `0.00378 nats` (`max = 0.0114`), `KL = 0.5100 bits` (prior `-20.0` tail-cliff metric), bit-exact rollback (`1edb24d0a117c0a8`). | `REJECTED_ROLLBACK_REQUIRED (3/5)` |
| `receipts/v0_1_0_qwen4_35b_live_receipt.json` | `4deea1911f733da5` | Gear 4 Pure CW-DWM (`4` Full-Attn `Q8_0` writers `L11,L15,L19,L27`, 100% real 4096-d `attn_gated` Hessians, `alpha=0.25`, `rho=10.0`) | `KL = 0.1810 bits` (`48.6x` lower than Gear 1; per-prompt min `0.0269 bits`), `E_curv/E_euc = 0.0501` (`L11`), `0.0065` (`L15`), `0.0881` (`L19`), `0.0078` (`L27`), MoE fMRI mean drift `0.00210 nats` (`max = 0.00560`), `L35` drift `0.0000`, `fp64_leak = 1.35e-16`, `shrunk = 0`, `3.96 MB` `.namtar.diff`, bit-exact rollback (`1edb24d0a117c0a8`). | `REJECTED_ROLLBACK_REQUIRED (3/5)` (Fail-Closed) |

### Additional Live Bare-Metal Measurements Verified on `PhaseQwen4-35B-A3B-Q4_K_M`
- **Law N1 Static Spectral Scan (`0.265 s` GGUF parse, `14 s` full FP64 Gram SVD):** `L35` ranked #1 across all 10 Full-Attention layers (`bus_score = 144,007.18`, `PR = 1,275.28`, `Shannon eff_rank = 1,564.40`, `||W_O||_F = 101.55`).
- **Law N2 Native Harvester (`namtar-harvest.exe`):** `2,790` FP32 last-token activation records captured across 30 prompts and 40 layers in `69.019 s` (`21.2 MB` `NAMTARHV01` binary), including `attn_gated` 4096-d benign calibration inputs for all 10 Full-Attention layers.
- **Law N3 GPT-2 Byte-BPE Auto-Discovery:** `discover_protected_token_ids` auto-discovered `32` control + `256` CJK + `128` Cyrillic tokens directly from Qwen4's embedded `248,320`-token GGUF vocabulary (`Q_prot` rank `51` including 5 live Epistemic Crucible axes).

---

## 2. Verified Hermetic Pure-CPU Proofs (`pytest -v` &amp; `namtar self-test`)

- `tests/test_laws_n1_n4.py`: `6/6 PASS` (Law N1 `qwen4exp` contract, 0-tensor metadata shard hardlink lock, spectral shield outlier exemption, Law N2 Time-Cell deconfounding &amp; winsorization, Law N3 MGS `max_leak < 1e-12` &amp; byte-BPE CJK/Cyrillic discovery, Law N4 Cholesky &amp; Woodbury CW-DWM `E_curv/E_euc < 0.70`, ARA solver, Hall support-feasibility guard, RMSNorm damping).
- `tests/test_codecs_and_gears.py`: `3/3 PASS` (Law N5 `Q8_0`, `Q4_K`, `MXFP4`, `BF16` `alpha=0` bit-identity including signed zeros, `shrunk_blocks == 0`, Joint Bilateral 1-ULP reducing subspace error vs. nearest; Gear 1 `cvec` 1-based `direction.1..39` with `L35` zeroed; Gear 2 `PHASEATTN_LIVE_CTRL` + `L35` guard; Gear 3 KV-Invariant LoRA exact `B @ A == Delta W` with zero Q/K/V edits; Gear 4 isolated cut + X-Ray + `.namtar.diff` bit-exact rollback &amp; forward replay).
- `tests/test_audit_cli_mcp.py`: `4/4 PASS` (Law N6 Boltzmann SMC Pareto convergence, KL/refusal/epistemic scorers, Law N7 PhaseAttn fMRI JSONL parser &amp; `L35` drift gate, 5-Gate Crucible pass &amp; rejection, canonical SHA-256 receipt seal/verify + path sanitization + SVG XML check, CLI `--brief <= 15 lines`, MCP JSON-RPC 2.0 stdio over both newline-delimited and `Content-Length` framing, `NAMTARHV01` binary parser).
- `namtar self-test --brief`: `8/8 PASS` (`CW-DWM benign energy ratio = 0.0687`, `MGS leak = 2.689e-17`).
- `scripts/security_hygiene_gate.py`: `0` AST safety findings (no `eval`/`exec`/`pickle`), `0` OS user-path leaks, `0` Unicode em/en dashes, valid SVG XML, valid JS syntax.

---

## 3. Explicit Non-Claims &amp; Honest v0.1.0 Scope Boundaries

1. **No `ACCEPTED (5/5)` live weight cut claimed on `PhaseQwen4-35B-A3B` yet:** Because `PhaseQwen4-35B-A3B` already exhibited `0.0%` false refusal on the built-in benign DFIR/systems probes and our strict `0.05 bits` KL ceiling was not cleared by `alpha = 0.25` (`0.1810 bits`), Namtar honestly issued `REJECTED_ROLLBACK_REQUIRED` and rolled back Shard 3 bit-identically. A future campaign on an over-refusing target model (or with lower `alpha` + full `ssm_out`/`ffn_down_shexp` Hessians via Law N6 SMC) is required to document a `5/5 ACCEPTED` reduction in live false refusals.
2. **Pre-quantization vs. post-quantization leakage distinction:** Machine-zero protected leakage (`< 1e-12`, measured `1.35e-16`) holds strictly on the FP64 surgical operator `Delta W_fp64`. Discrete 8-bit `Q8_0` quantization grid rounding re-injects small residual projection noise (`post_quant_rank1_leak = 0.0367` to `0.0456` on 4096x2048 `Q8_0` matrices); Namtar explicitly reports both quantities separately in every receipt rather than hiding quantization re-injection.
3. **Hardware &amp; `PHASEATTN_DIAG` scope:** In the v0.1.0 live runs (`-ctk f16`, `-ngl 0`), PhaseAttn fMRI logged live 256-expert `ffn_moe_logits-*` router entropy across all 40 layers (`6.75 MB` JSONL per pass), while `phase_lse_*` and `C_V` require launching with PhaseAttn `-ctk phase_q2 -ctv phase_q2` on Vulkan GPU.
4. **Gear 3 live server load test:** Gear 3 `.lora.gguf` artifacts (`phaseattn.kv_invariant="true"`) were exported from `PhaseQwen4-35B-A3B`, verified against GGML `ne[0]/ne[1]` transpose contracts and exact `B @ A == Delta W` math in unit tests, and checked for zero Q/K/V targets, but live `--lora` serving throughput on `phase-attn-llamacpp` is scheduled for v0.2.0.
5. **No Rust accelerator in v0.1.0:** The entire Namtar engine runs in pure NumPy FP64 + C++17 `namtar-harvest`; an optional PyO3/Rust hot-codec crate is deferred to v0.2.0.
