"""Shared base for this project's MCP servers: error handling and request logging.

FastMCP 1.x has no middleware and no public access to the protocol server it wraps, so this
module and `mcp_stdio` use its private `_mcp_server` and managers. Nothing else should.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from enum import StrEnum
from importlib.metadata import version
from typing import Any

from mcp import types
from mcp.server.fastmcp import FastMCP
from mcp.shared.exceptions import McpError
from pydantic import AnyUrl, ValidationError

from matcher.loaders import LoaderError
from matcher.telemetry import observe
from matcher.tools.fs_tools import NotFoundError, SandboxError

log = logging.getLogger(__name__)

Handler = Callable[[Any], Awaitable[types.ServerResult]]


class ErrorCode(StrEnum):
    """Machine-readable reason, so clients never have to parse message text."""

    INVALID_INPUT = "invalid_input"
    NOT_FOUND = "not_found"
    UNREADABLE_DOCUMENT = "unreadable_document"
    INTERNAL = "internal"


RESOURCE_NOT_FOUND = -32002  # defined by the MCP specification; the SDK has no constant for it
_JSONRPC_CODES = {
    ErrorCode.INVALID_INPUT: types.INVALID_PARAMS,
    ErrorCode.NOT_FOUND: RESOURCE_NOT_FOUND,
    ErrorCode.UNREADABLE_DOCUMENT: types.INTERNAL_ERROR,
    ErrorCode.INTERNAL: types.INTERNAL_ERROR,
}


def protocol_error(code: ErrorCode, message: str) -> McpError:
    return McpError(
        types.ErrorData(code=_JSONRPC_CODES[code], message=message, data={"error_code": code.value})
    )


def describe_error(exc: BaseException) -> tuple[ErrorCode, str]:
    """Code and client-safe message for a failure.

    The SDK wraps our exceptions, so look through the chain for one we know. Anything else may
    carry absolute paths or document text in its message: log its type and say nothing more.
    """
    current: BaseException | None = exc
    root = exc
    while current is not None:
        root = current
        if isinstance(current, NotFoundError):
            return ErrorCode.NOT_FOUND, str(current)
        if isinstance(current, SandboxError):
            return ErrorCode.INVALID_INPUT, str(current)
        if isinstance(current, LoaderError):
            return ErrorCode.UNREADABLE_DOCUMENT, str(current)
        if isinstance(current, ValidationError):
            # Field and rule only: the rejected value may be private.
            problems = current.errors(include_input=False, include_url=False, include_context=False)
            return ErrorCode.INVALID_INPUT, "; ".join(
                f"{'.'.join(map(str, p['loc'])) or 'arguments'}: {p['msg']}" for p in problems
            )
        current = current.__cause__ or current.__context__
    log.error("event=mcp_internal_error type=%s", type(root).__name__)
    return ErrorCode.INTERNAL, "internal error; see the server log"


class McpServer(FastMCP):
    """FastMCP with logged requests and a consistent error contract."""

    def __init__(self, name: str, instructions: str) -> None:
        super().__init__(name, instructions=instructions)
        self._mcp_server.version = version("agentic-profile-matching")
        handlers = self._mcp_server.request_handlers
        # The SDK session answers `initialize` itself, so it has no handler here.
        self.methods = frozenset(
            {"initialize", *(t.model_fields["method"].default for t in handlers)}
        )
        for request_type, handler in list(handlers.items()):
            method = request_type.model_fields["method"].default
            handlers[request_type] = self._observed(method, handler)

    def _observed(self, method: str, handler: Handler) -> Handler:
        async def wrapper(request: Any) -> types.ServerResult:
            with observe("mcp_request", method=method) as observation:
                if isinstance(request, types.CallToolRequest):
                    self._require_tool(request.params.name)
                result = await handler(request)
                # Tool failures are returned to the model as results, not raised.
                if isinstance(result.root, types.CallToolResult) and result.root.isError:
                    observation.outcome = "tool_error"
                return result

        return wrapper

    def _require_tool(self, name: str) -> None:
        # Checked before the SDK's handler, which would turn this into a tool result.
        if self._tool_manager.get_tool(name) is None:
            raise protocol_error(ErrorCode.INVALID_INPUT, "unknown tool")

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        """Run a tool. Failures become results the model can read and recover from."""
        try:
            return await super().call_tool(name, arguments)
        except Exception as exc:
            code, message = describe_error(exc)
            return types.CallToolResult(
                content=[types.TextContent(type="text", text=message)],
                isError=True,
                _meta={"error_code": code.value},
            )

    async def read_resource(self, uri: AnyUrl | str) -> Any:
        """Read a resource. Failures become JSON-RPC errors, as the MCP specification asks."""
        manager = self._resource_manager
        known = any(str(r.uri) == str(uri) for r in manager.list_resources()) or any(
            t.matches(str(uri)) is not None for t in manager.list_templates()
        )
        if not known:
            raise protocol_error(ErrorCode.NOT_FOUND, "unknown resource")
        try:
            return await super().read_resource(uri)
        except Exception as exc:
            raise protocol_error(*describe_error(exc)) from exc
