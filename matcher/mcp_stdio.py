"""stdio transport that answers malformed input as JSON-RPC 2.0 requires.

The SDK drops lines it cannot parse without sending an error response, which leaves a client
waiting for its timeout. This module checks each line first and hands the SDK only valid ones.
"""

from __future__ import annotations

import io
import json
import logging
import sys
from collections.abc import AsyncIterator, Collection
from contextlib import redirect_stdout
from typing import Any, NoReturn

import anyio
from mcp import types
from mcp.server.stdio import stdio_server

from matcher.mcp_runtime import McpServer

log = logging.getLogger(__name__)


class RejectedLineError(Exception):
    """A line that must not reach the SDK. `reply` is False where JSON-RPC forbids an answer."""

    def __init__(self, code: int, message: str, request_id: str | int | None, reply: bool = True):
        super().__init__(message)
        self.code = code
        self.request_id = request_id
        self.reply = reply

    def response(self) -> str:
        # Built by hand: the SDK's error model cannot hold the null id that JSON-RPC asks for.
        error = {"code": self.code, "message": str(self)}
        return json.dumps({"jsonrpc": "2.0", "id": self.request_id, "error": error})


def _reject_constant(_: str) -> NoReturn:
    raise ValueError("NaN and Infinity are not JSON")


def check_line(line: str, methods: Collection[str]) -> None:
    """Raise RejectedLineError unless `line` is a message the SDK will handle."""
    try:
        message: Any = json.loads(line, parse_constant=_reject_constant)
    except ValueError, RecursionError:
        raise RejectedLineError(types.PARSE_ERROR, "invalid JSON", None) from None
    if isinstance(message, list):
        raise RejectedLineError(types.INVALID_REQUEST, "batch requests are not supported", None)
    if not isinstance(message, dict):
        raise RejectedLineError(types.INVALID_REQUEST, "message must be an object", None)

    raw_id = message.get("id")
    id_ok = isinstance(raw_id, str | int) and not isinstance(raw_id, bool)
    request_id = raw_id if id_ok else None
    is_response = "method" not in message and ("result" in message or "error" in message)
    # Responses and notifications must never be answered, even when they are malformed.
    reply = not is_response and ("id" in message or "method" not in message)

    def reject(code: int, text: str) -> NoReturn:
        raise RejectedLineError(code, text, request_id, reply) from None

    if message.get("jsonrpc") != "2.0":
        reject(types.INVALID_REQUEST, 'jsonrpc must be "2.0"')
    if "id" in message and not id_ok:
        reject(types.INVALID_REQUEST, "id must be a string or an integer")
    if not is_response:
        if not isinstance(message.get("method"), str):
            reject(types.INVALID_REQUEST, "method must be a string")
        if "id" in message and message["method"] not in methods:
            reject(types.METHOD_NOT_FOUND, "method not found")
        if not isinstance(message.get("params", {}), dict):
            reject(types.INVALID_PARAMS, "params must be an object")
    try:
        types.JSONRPCMessage.model_validate_json(line)
    except ValueError:
        reject(types.INVALID_REQUEST, "invalid message")


class _LineWriter:
    """stdout shared by the SDK and our error replies, one whole write at a time."""

    def __init__(self, stream: io.TextIOWrapper) -> None:
        self._file = anyio.wrap_file(stream)
        self._lock = anyio.Lock()

    async def write(self, text: str) -> None:
        async with self._lock:
            await self._file.write(text)

    async def flush(self) -> None:
        async with self._lock:
            await self._file.flush()


async def _valid_lines(
    source: AsyncIterator[str], out: _LineWriter, methods: Collection[str]
) -> AsyncIterator[str]:
    async for line in source:
        if not line.strip():
            continue
        try:
            check_line(line, methods)
        except RejectedLineError as exc:
            # Never log the line: it may hold resume text.
            log.warning("event=mcp_rejected_line code=%d replied=%s", exc.code, exc.reply)
            if exc.reply:
                await out.write(exc.response() + "\n")
                await out.flush()
        else:
            yield line


async def serve_stdio(server: McpServer) -> None:
    """Serve until the client closes stdin."""
    lowlevel = server._mcp_server
    source = anyio.wrap_file(io.TextIOWrapper(sys.stdin.buffer, encoding="utf-8", errors="replace"))
    out = _LineWriter(io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8"))
    lines = _valid_lines(source, out, server.methods)
    # A stray print() in any dependency would corrupt the protocol stream; send it to stderr.
    with redirect_stdout(sys.stderr):
        # The SDK only iterates over stdin and only calls write and flush on stdout.
        async with stdio_server(stdin=lines, stdout=out) as (read, write):
            await lowlevel.run(read, write, lowlevel.create_initialization_options())
