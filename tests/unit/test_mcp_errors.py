"""The error contract: standard codes, no silent drops, nothing private in any message."""

import json

import pytest
from mcp import types

from matcher.filesystem_mcp_server import create_server
from matcher.mcp_runtime import describe_error
from matcher.mcp_stdio import RejectedLineError, check_line
from tests.unit.test_mcp_server import INITIALIZE, INITIALIZED, exchange

PING = {"jsonrpc": "2.0", "id": 99, "method": "ping"}


def request(method, params=None, request_id=2):
    return {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params or {}}


@pytest.fixture
def data_dir(tmp_path):
    (tmp_path / "resumes").mkdir()
    (tmp_path / "resumes" / "broken.pdf").write_bytes(b"not a pdf")
    return tmp_path


@pytest.mark.parametrize(
    ("line", "code", "request_id"),
    [
        ("{oops PRIVATE", -32700, None),
        ('{"jsonrpc": "2.0", "id": NaN, "method": "ping"}', -32700, None),
        ("[" * 200_000, -32700, None),
        ("[]", -32600, None),
        ('"ping"', -32600, None),
        ('{"jsonrpc": "1.0", "id": 5, "method": "ping"}', -32600, 5),
        ('{"jsonrpc": "2.0", "id": "a"}', -32600, "a"),
        ('{"jsonrpc": "2.0"}', -32600, None),
        ('{"jsonrpc": "2.0", "id": null, "method": "ping"}', -32600, None),
        ('{"jsonrpc": "2.0", "id": true, "method": "ping"}', -32600, None),
        ('{"jsonrpc": "2.0", "id": 1.5, "method": "ping"}', -32600, None),
        ('{"jsonrpc": "2.0", "id": 5, "method": "nope"}', -32601, 5),
        ('{"jsonrpc": "2.0", "id": 5, "method": "ping", "params": [1]}', -32602, 5),
    ],
)
def test_malformed_lines_are_rejected(line, code, request_id):
    with pytest.raises(RejectedLineError) as caught:
        check_line(line, {"ping"})
    response = json.loads(caught.value.response())
    assert caught.value.reply
    assert (response["jsonrpc"], response["id"]) == ("2.0", request_id)
    assert response["error"]["code"] == code
    assert "PRIVATE" not in response["error"]["message"]


@pytest.mark.parametrize(
    "line",
    [
        '{"jsonrpc": "2.0", "method": "notifications/x", "params": [1]}',
        '{"jsonrpc": "1.0", "method": "notifications/x"}',
        '{"jsonrpc": "2.0", "id": null, "error": {"code": 1, "message": "x"}}',
    ],
)
def test_bad_notifications_and_responses_are_never_answered(line):
    with pytest.raises(RejectedLineError) as caught:
        check_line(line, {"ping"})
    assert not caught.value.reply


@pytest.mark.parametrize(
    "message",
    [PING, INITIALIZED, {"jsonrpc": "2.0", "id": 1, "result": {}}],
)
def test_valid_messages_pass(message):
    check_line(json.dumps(message), {"ping"})


def test_server_answers_bad_lines_and_keeps_serving(data_dir):
    responses, stderr = exchange(
        data_dir,
        INITIALIZE,
        INITIALIZED,
        "{oops PRIVATE-TEXT",
        "",
        request("no/such/method", request_id=3),
        PING,
        wanted=4,
    )
    assert responses[None]["error"]["code"] == types.PARSE_ERROR
    assert responses[3]["error"]["code"] == types.METHOD_NOT_FOUND
    assert responses[99]["result"] == {}
    assert "event=mcp_rejected_line code=-32700" in stderr
    assert "PRIVATE-TEXT" not in stderr


def test_request_before_initialize_is_refused(data_dir):
    responses, _ = exchange(data_dir, request("tools/list"), INITIALIZE, wanted=2)
    assert responses[2]["error"]["code"] == types.INVALID_PARAMS
    assert "result" in responses[1]


def test_unknown_tool_is_a_protocol_error(data_dir):
    responses, _ = exchange(
        data_dir, INITIALIZE, INITIALIZED, request("tools/call", {"name": "rm_rf"}), wanted=2
    )
    assert responses[2]["error"]["code"] == types.INVALID_PARAMS
    assert responses[2]["error"]["data"] == {"error_code": "invalid_input"}


def test_no_error_reveals_the_data_directory(data_dir):
    def tool(name, **arguments):
        return ("tools/call", {"name": name, "arguments": arguments})

    calls = [
        tool("read_resume", candidate_id="../../etc/passwd"),
        tool("read_resume", candidate_id="/etc/passwd"),
        tool("read_resume", candidate_id="nobody"),
        tool("read_resume", candidate_id="broken"),
        tool("read_resume"),
        tool("write_report", filename="../x.md", content="x"),
        tool("search_files", query="x", max_results="many"),
        ("resources/read", {"uri": "resumes://candidate/..%2F..%2Fetc"}),
        ("resources/read", {"uri": "resumes://candidate/broken"}),
        ("resources/read", {"uri": "file:///etc/passwd"}),
    ]
    messages = [request(*call, request_id=i) for i, call in enumerate(calls, start=10)]
    responses, _ = exchange(data_dir, INITIALIZE, INITIALIZED, *messages, wanted=len(calls) + 1)
    for message in messages:
        response = responses[message["id"]]
        assert "error" in response or response["result"]["isError"], message
        assert str(data_dir) not in json.dumps(response)
        assert "Traceback" not in json.dumps(response)


def test_unexpected_failure_hides_its_message(caplog):
    code, message = describe_error(OSError(13, "denied", "/private/data/resumes/alice.pdf"))
    assert (code, message) == ("internal", "internal error; see the server log")
    assert "alice" not in caplog.text


def test_every_advertised_method_is_accepted(make_settings, tmp_path):
    methods = create_server(make_settings(data_dir=tmp_path)).methods
    assert {"initialize", "ping", "tools/list", "tools/call", "resources/read"} <= methods
