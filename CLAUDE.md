# CLAUDE.md (Namtar: The Inevitable Cut // Cybernetic Purity Standard)

Read `AGENTS.md`, `DESIGN.md` (Cybernetic Purity brand & release standard: "From now on, we purify."), and `skills/namtar/SKILL.md` for full operating instructions.

Quick agent verification:
```bash
python -m pytest -v
python scripts/security_hygiene_gate.py
python -m namtar.cli self-test --brief
```

MCP Server registration (`stdio`, 27 tools including flagship `namtar_purify` and `namtar_extract_purified_lora`):
```json
{
  "mcpServers": {
    "namtar": {
      "command": "namtar-mcp",
      "args": []
    }
  }
}
```
