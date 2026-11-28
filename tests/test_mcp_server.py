"""Tests for the Calibrated Consensus MCP stdio server and exposed tools."""

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from verified_ai import mcp_server


def test_mcp_server_registers_all_tools() -> None:
    """MCPServer should register all four Local Scout & verification tools."""
    tools = asyncio.run(mcp_server.mcp.list_tools())
    names = {tool.name for tool in tools}
    assert {
        "locate_edit_targets",
        "ask_project",
        "verify_python_api",
        "run_python_check",
    } <= names


def test_mcp_tool_functions_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tool wrappers should work cleanly in zero-LLM AST, API inspector, and Sandbox modes."""
    (tmp_path / "mod.py").write_text(
        "def helper_fn(x: int) -> int:\n    return x * 2\n",
        encoding="utf-8",
    )

    locate_out = asyncio.run(
        mcp_server.locate_edit_targets(str(tmp_path), "helper_fn", mode="ast", top_k=3)
    )
    assert "mod.py#L1-L2" in locate_out
    assert "helper_fn" in locate_out

    api_out = mcp_server.verify_python_api("Hãy dùng os.path.safe_join(a, b)")
    assert "DOES NOT EXIST" in api_out

    sandbox_out = mcp_server.run_python_check(
        "def add(a: int, b: int) -> int:\n    return a + b\n",
        "assert add(2, 3) == 5",
    )
    assert "PASSED" in sandbox_out

    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:1")
    monkeypatch.setenv("CALIBRATED_REMOTE_URL", "")
    ask_out = asyncio.run(mcp_server.ask_project(str(tmp_path), "helper_fn", mode="fast"))
    assert "LLM backend offline" in ask_out
    assert "mod.py#L1-L2" in ask_out


def test_mcp_stdio_handshake_clean_jsonrpc() -> None:
    """Running `python -m verified_ai.mcp_server` over stdio should answer initialize+tools/list."""
    init_req = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": {"name": "pytest-client", "version": "0.1.0"},
        },
    }
    initialized_note = {"jsonrpc": "2.0", "method": "notifications/initialized"}
    list_req = {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    proc = subprocess.Popen(
        [sys.executable, "-m", "verified_ai.mcp_server"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    assert proc.stdin is not None and proc.stdout is not None
    try:
        proc.stdin.write(json.dumps(init_req) + "\n")
        proc.stdin.flush()
        init_line = proc.stdout.readline().strip()
        assert init_line, "Expected initialize JSON-RPC response on stdout"
        init_msg = json.loads(init_line)
        assert init_msg["id"] == 1 and "result" in init_msg

        proc.stdin.write(json.dumps(initialized_note) + "\n")
        proc.stdin.write(json.dumps(list_req) + "\n")
        proc.stdin.flush()
        list_line = proc.stdout.readline().strip()
        assert list_line, "Expected tools/list JSON-RPC response on stdout"
        list_msg = json.loads(list_line)
        assert list_msg["id"] == 2 and "result" in list_msg

        tool_names = {t["name"] for t in list_msg["result"]["tools"]}
        assert {
            "locate_edit_targets",
            "ask_project",
            "verify_python_api",
            "run_python_check",
        } <= tool_names
    finally:
        if proc.stdin:
            proc.stdin.close()
        proc.wait(timeout=10)
    assert proc.returncode == 0
