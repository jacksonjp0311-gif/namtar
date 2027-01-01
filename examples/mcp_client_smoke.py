"""Minimal zero-dependency MCP JSON-RPC 2.0 client example for `namtar-mcp`.

Demonstrates how any agent framework or Python host spawns `python -m namtar.mcp_server`
over stdio, lists available tools, and invokes `namtar_self_test`.
"""

from __future__ import annotations

import json
import subprocess
import sys


def main() -> int:
    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "namtar_self_test", "arguments": {}},
        },
    ]
    wire = "\n".join(json.dumps(r) for r in requests) + "\n"
    proc = subprocess.run(
        [sys.executable, "-m", "namtar.mcp_server"],
        input=wire,
        capture_output=True,
        text=True,
        timeout=30,
    )
    if proc.returncode != 0:
        print(proc.stderr, file=sys.stderr)
        return proc.returncode

    responses = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    tools = [t["name"] for t in responses[1]["result"]["tools"]]
    result = json.loads(responses[2]["result"]["content"][0]["text"])
    print(f"MCP Server: {responses[0]['result']['serverInfo']}")
    print(f"Registered Tools ({len(tools)}): {', '.join(tools)}")
    print(f"Self-Test Passed: {result['passed']} ({result['checks_passed']}/{result['checks_total']})")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
