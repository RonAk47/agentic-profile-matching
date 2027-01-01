"""The MCP server as a real subprocess: handshake, JSON-RPC behaviour, clean streams."""

import json
import subprocess
import sys

import anyio
import pytest
from mcp import ClientSession, StdioServerParameters, types
from mcp.client.stdio import stdio_client

from matcher.config import StorageSettings
from matcher.filesystem_mcp_server import SERVER_NAME, create_server

COMMAND = ["-m", "matcher.filesystem_mcp_server"]
INITIALIZE = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": types.LATEST_PROTOCOL_VERSION,
        "capabilities": {},
        "clientInfo": {"name": "test", "version": "0"},
    },
}
INITIALIZED = {"jsonrpc": "2.0", "method": "notifications/initialized"}


@pytest.fixture
def data_dir(tmp_path):
    (tmp_path / "resumes").mkdir()
    return tmp_path


def exchange(data_dir, *messages, wanted):
    """Send messages (a str goes as is); return (`wanted` responses by id, stderr)."""
    process = subprocess.Popen(  # noqa: S603 - fixed command
        [sys.executable, *COMMAND],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env={"DATA_DIR": str(data_dir), "LOG_LEVEL": "DEBUG"},
    )
    try:
        for message in messages:
            line = message if isinstance(message, str) else json.dumps(message)
            process.stdin.write(line + "\n")
        process.stdin.flush()
        # Every stdout line must be JSON-RPC; json.loads fails on anything else.
        responses = [json.loads(process.stdout.readline()) for _ in range(wanted)]
        rest, stderr = process.communicate(timeout=20)
        assert rest == ""
        assert process.returncode == 0  # closing stdin is a clean shutdown
    finally:
        process.kill()
    return {r["id"]: r for r in responses}, stderr


def test_client_can_initialize_and_ping(data_dir):
    async def run():
        params = StdioServerParameters(
            command=sys.executable, args=COMMAND, env={"DATA_DIR": str(data_dir)}
        )
        with anyio.fail_after(30):
            async with stdio_client(params) as streams, ClientSession(*streams) as session:
                info = await session.initialize()
                await session.send_ping()
                return info

    info = anyio.run(run)
    assert info.serverInfo.name == SERVER_NAME
    assert info.serverInfo.version == "0.1.0"
    assert info.capabilities.tools is not None
    assert info.capabilities.resources is not None
    assert "untrusted" in info.instructions


def test_json_rpc_errors_and_private_logs(data_dir):
    bad_params = {
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": {"name": ["PRIVATE-TEXT"]},
    }
    ping = {"jsonrpc": "2.0", "id": 3, "method": "ping"}
    responses, stderr = exchange(data_dir, INITIALIZE, INITIALIZED, bad_params, ping, wanted=3)
    assert all(r["jsonrpc"] == "2.0" for r in responses.values())
    assert responses[2]["error"]["code"] == types.INVALID_PARAMS
    assert responses[3]["result"] == {}  # still serving after the bad request
    assert "event=mcp_request outcome=ok" in stderr
    assert "method=ping" in stderr
    assert "PRIVATE-TEXT" not in stderr


def test_missing_data_dir_fails_at_startup(tmp_path):
    settings = StorageSettings(_env_file=None, data_dir=tmp_path / "missing")
    with pytest.raises(FileNotFoundError):
        create_server(settings)


def test_server_settings_hold_no_llm_keys(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "not-a-real-key")
    settings = StorageSettings(_env_file=None)
    assert not [name for name in type(settings).model_fields if "key" in name]
    assert "not-a-real-key" not in repr(settings)
