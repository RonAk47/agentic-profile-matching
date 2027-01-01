"""The sync client against the real server subprocess, including crashes and timeouts."""

import os
import signal
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from pydantic import ValidationError

from matcher.mcp_client import (
    FILESYSTEM_SERVER,
    McpCallError,
    McpClient,
    McpUnavailableError,
    server_env,
)

M1_TOOLS = ["list_resumes", "read_resume", "search_files", "write_report"]


@pytest.fixture
def settings(make_settings, tmp_path):
    resumes = tmp_path / "data" / "resumes"
    resumes.mkdir(parents=True)
    (resumes / "asha.txt").write_text("Python developer with Kafka experience. " * 10)
    return make_settings()


@pytest.fixture
def client(settings):
    with McpClient(settings) as client:
        yield client


def server_pids() -> list[int]:
    command = ["pgrep", "-P", str(os.getpid()), "-f", FILESYSTEM_SERVER]
    found = subprocess.run(command, capture_output=True, text=True)  # noqa: S603 - fixed command
    return [int(pid) for pid in found.stdout.split()]


def test_tools_are_sync_and_return_text(client):
    tools = {t.name: t for t in client.tools(M1_TOOLS)}
    assert list(tools) == M1_TOOLS
    assert "asha" in tools["list_resumes"].invoke({})
    assert "Kafka" in tools["read_resume"].invoke({"candidate_id": "asha"})


def test_only_named_tools_are_returned(client, caplog):
    assert [t.name for t in client.tools(["list_resumes", "nope"])] == ["list_resumes"]
    assert "event=mcp_tools_missing names=nope" in caplog.text


def test_resources_can_be_read(client):
    assert "asha" in client.read_resource("resumes://index")


def test_server_errors_keep_their_code(client):
    with pytest.raises(McpCallError) as tool_error:
        client.call_tool("read_resume", {"candidate_id": "ghost"})
    with pytest.raises(McpCallError) as resource_error:
        client.read_resource("resumes://candidate/ghost")
    assert tool_error.value.code == resource_error.value.code == "not_found"


@pytest.mark.parametrize("arguments", [{"candidate_id": "ghost"}, {}, {"candidate_id": "../x"}])
def test_model_sees_tool_errors_as_text(client, arguments):
    [tool] = client.tools(["read_resume"])
    output = tool.invoke(arguments)
    assert isinstance(output, str) and output


def test_killed_server_fails_fast_then_reconnects(client):
    [tool] = client.tools(["list_resumes"])
    [pid] = server_pids()
    os.kill(pid, signal.SIGKILL)

    start = time.perf_counter()
    with pytest.raises(McpUnavailableError, match="stopped"):
        client.call_tool("list_resumes")
    assert time.perf_counter() - start < 5
    assert "asha" in tool.invoke({})
    assert server_pids() != [pid]


def test_discovery_replaces_a_hung_server(client, monkeypatch):
    client.tools(M1_TOOLS)
    [pid] = server_pids()
    os.kill(pid, signal.SIGSTOP)
    monkeypatch.setattr("matcher.mcp_client.DISCOVERY_TIMEOUT", 2.0)
    assert len(client.tools(M1_TOOLS)) == 4
    assert pid not in server_pids()


@pytest.mark.parametrize(
    "send",
    [lambda c: c.call_tool("list_resumes"), lambda c: c.read_resource("resumes://index")],
    ids=["tool", "resource"],
)
def test_call_to_a_hung_server_fails_and_the_next_one_works(settings, send):
    with McpClient(settings.model_copy(update={"mcp_call_timeout_seconds": 1.0})) as client:
        client.tools(M1_TOOLS)
        [pid] = server_pids()
        os.kill(pid, signal.SIGSTOP)
        with pytest.raises(McpUnavailableError, match="too long"):
            send(client)
        assert "asha" in send(client)
        assert pid not in server_pids()


def test_slow_call_times_out_and_the_session_survives(settings):
    # model_copy skips the check that the timeout is above the longest watch.
    with McpClient(settings.model_copy(update={"mcp_call_timeout_seconds": 1.0})) as client:
        client.tools(M1_TOOLS)
        with pytest.raises(McpUnavailableError, match="too long"):
            client.call_tool("watch_directory", {"timeout_seconds": 20})
        pids = server_pids()
        assert "asha" in client.call_tool("list_resumes")
        assert server_pids() == pids


def test_missing_data_dir_is_a_clear_startup_error(make_settings, tmp_path):
    settings = make_settings(data_dir=tmp_path / "missing")
    with (
        McpClient(settings) as client,
        pytest.raises(McpUnavailableError, match="did not start"),
    ):
        client.call_tool("list_resumes")
    assert server_pids() == []


def test_server_that_never_answers_the_handshake(settings):
    quick = settings.model_copy(update={"mcp_startup_timeout_seconds": 1.0})
    with McpClient(quick) as client:
        client._params.args = ["-c", "import time; time.sleep(60)"]
        start = time.perf_counter()
        with pytest.raises(McpUnavailableError, match="did not start"):
            client.call_tool("list_resumes")
        assert time.perf_counter() - start < 8


def test_concurrent_calls_share_one_server(client):
    with ThreadPoolExecutor(8) as pool:
        outputs = list(pool.map(lambda _: client.call_tool("list_resumes"), range(24)))
    assert all("asha" in output for output in outputs)
    assert len(server_pids()) == 1


def test_close_stops_the_server_and_is_final(settings):
    client = McpClient(settings)
    client.call_tool("list_resumes")
    client.close()
    client.close()
    assert server_pids() == []
    with pytest.raises(McpUnavailableError, match="closed"):
        client.call_tool("list_resumes")


def test_server_gets_storage_settings_but_no_keys(make_settings):
    settings = make_settings(
        google_api_key="secret-1", groq_api_key="secret-2", openrouter_api_key="secret-3"
    )
    env = server_env(settings)
    assert env["DATA_DIR"] == str(settings.data_dir.resolve())
    assert not [name for name in env if "KEY" in name]
    assert "secret" not in str(env)


def test_call_timeout_must_outlast_the_longest_watch(make_settings):
    with pytest.raises(ValidationError, match="MCP_CALL_TIMEOUT_SECONDS"):
        make_settings(mcp_call_timeout_seconds=30, watch_max_seconds=50)


def test_logs_hold_no_arguments_or_resume_text(client, caplog):
    caplog.set_level("INFO")
    client.call_tool("search_files", {"query": "Kafka"})
    client.read_resource("resumes://search/Kafka")
    assert "event=mcp_client_call" in caplog.text
    assert "Kafka" not in caplog.text
