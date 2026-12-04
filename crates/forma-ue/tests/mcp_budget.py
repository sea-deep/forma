#!/usr/bin/env python3
"""Measure the advertised forma-ue tool list using o200k_base."""
import json
import subprocess
import sys

import tiktoken


def main():
    binary, = sys.argv[1:]
    request = {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
    call = subprocess.run(
        [binary, "--mcp"],
        input=json.dumps(request) + "\n",
        text=True,
        check=True,
        capture_output=True,
        timeout=10,
    )
    tools = json.loads(call.stdout)["result"]["tools"]
    assert {tool["name"] for tool in tools} == {"ue_export", "ue_verify", "ue_profiles"}
    serialized = json.dumps(tools, separators=(",", ":"), ensure_ascii=False)
    tokens = len(tiktoken.get_encoding("o200k_base").encode(serialized))
    if tokens > 350:
        raise SystemExit(f"forma-ue tool list uses {tokens} o200k_base tokens (limit 350)")
    print(f"forma-ue tool list uses {tokens}/350 o200k_base tokens")


if __name__ == "__main__":
    main()
