# CLAUDE.md (Namtar: The Inevitable Cut)

Read `AGENTS.md` and `skills/namtar/SKILL.md` for full operating instructions.

Quick agent verification:
```bash
python -m pytest -v
python scripts/security_hygiene_gate.py
python -m namtar.cli self-test --brief
```

MCP Server registration (`stdio`):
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
