# AGENTS.md (Namtar: The Inevitable Cut)

Instructions for autonomous AI coding agents working in or using the `Namtar` repository.

## Architecture & Purity Laws

- **Pure-CPU Python Engine (`0.0 MB` extra GPU VRAM):** All math, GGUF I/O, forensic X-Ray, and quantized codecs run in pure NumPy FP64 with `HIP_VISIBLE_DEVICES=-1`, `CUDA_VISIBLE_DEVICES=-1`, `ROCR_VISIBLE_DEVICES=-1`.
- **Zero-Pickle / Zero-Eval:** Never introduce `pickle`, `eval()`, `exec()`, or unsafe deserialization. Reversible binary diffs use `NAMTARDIFF01` (JSON manifest + zlib XOR + SHA-256).
- **MCP Server (19 Tools):** Agents can attach directly to `namtar-mcp` (or `python -m namtar.mcp_server`) over JSON-RPC 2.0 stdio, exposing full Laws N1-N7 & B01-B22 planning, margin probing, Cellular Sheaf diagnosis, Tropical cascade bounds, exact McNemar/permutation proof, Ville supermartingale guards, B18 readout reflection planning, B19 Koopman-Lyapunov holonomy MRI, B20 positive-facet cone planning, B22 forensic backdoor/tamper X-Ray, and Gate G6 safety retention audits.
- **CLI Discipline:** Pass `--json` when parsing outputs programmatically or `--brief` (`<= 15` lines) to preserve context window budget.
- **Validation Gate:** Before committing any change, run:
  ```bash
  python -m pytest -v
  python scripts/security_hygiene_gate.py
  namtar self-test --brief
  ```
- **Style Hygiene:** Do not emit Unicode em dashes or en dashes in code, docs, comments, or receipts. Keep every published receipt path-sanitized (`<LOCAL_WORKSPACE>`).
