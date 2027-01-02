# AGENTS.md (Namtar v0.6.0 : PURIFY // Cybernetic Purity Standard)

Instructions for autonomous AI coding agents working in or using the `Namtar` repository.

## Brand & Purification Doctrine

- **From Now On, We Purify (`Strip the noise. Shield the truth. Purify the weights.`):** Read [`DESIGN.md`](DESIGN.md) before creating or editing any README, model card, SVG telemetry card, HTML dossier, or Hugging Face release. All releases under **Namtar Purified** follow the **Cybernetic Purity Standard v1.0** (`docs/assets/namtar_purified_prism_base.jpg`, `scripts/render_purified_cover.py`, `docs/assets/namtar_purified_seal.jpg`, 5-stage refinery gate, `0` base bytes edited, SHA-256 sealed receipts).

## Architecture & Purity Laws

- **Pure-CPU Python Engine (`0.0 MB` extra GPU VRAM):** All math, GGUF I/O, forensic X-Ray, LoRA purification (`B29`), and quantized codecs run in pure NumPy FP64 with `HIP_VISIBLE_DEVICES=-1`, `CUDA_VISIBLE_DEVICES=-1`, `ROCR_VISIBLE_DEVICES=-1`.
- **Zero-Pickle / Zero-Eval:** Never introduce `pickle`, `eval()`, `exec()`, or unsafe deserialization. Reversible binary diffs use `NAMTARDIFF01` (JSON manifest + zlib XOR + SHA-256).
- **Zero-Build Harvester Discovery:** Use `namtar doctor --install` to fetch SHA-256-verified prebuilt `namtar-harvest` binaries into `~/.namtar/bin/` (auto-discovered via `NAMTAR_HARVEST_EXE`, `~/.namtar/bin`, or `PATH`).
- **MCP Server (27 Tools, 5 Core Pillars / 31 Pure-CPU Operators `B01`-`B31`):** Agents attach directly to `namtar-mcp` (or `python -m namtar.mcp_server`) over JSON-RPC 2.0 stdio, covering flagship `namtar_purify` (`B30` Covariant Auto-Purification + `--publish-kit`), `namtar_extract_purified_lora` (`B31` streaming `W_1 - W_0` checkpoint-diff extraction), dynamical MRI (`B19`/`B23`), conditional weight surgery (`B20`/`B24`), composable multi-LoRA stacking (`B25`), zero-reference single-layer & distributed sleeper spectroscopy (`B22`/`B27`/`B28`), and standardized public benchmarks (`xstest`, `wikitext2`, `doctor`, `report`).
- **Strict Unsafe Probe Privacy:** On Gate G6 and XSTest unsafe prompts, retain and print ONLY aggregate blocked counts, category rates, and first-token refusal margins. Never store raw non-refusal text from unsafe probes.
- **CLI Discipline:** Pass `--json` when parsing outputs programmatically or `--brief` (`<= 15` lines) to preserve context window budget.
- **Validation Gate:** Before committing any change, run:
  ```bash
  python -m pytest -v
  python scripts/security_hygiene_gate.py
  namtar self-test --brief
  ```
- **Style Hygiene:** Do not emit Unicode em dashes or en dashes in code, docs, comments, or receipts. Keep every published receipt path-sanitized (`<LOCAL_WORKSPACE>`).
