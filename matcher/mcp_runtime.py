"""Shared base for our MCP servers: error handling and request logging."""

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
    INVALID_INPUT = "invalid_input"
    NOT_FOUND = "not_found"
    UNREADABLE_DOCUMENT = "unreadable_document"
    INTERNAL = "internal"


RESOURCE_NOT_FOUND = -32002  # from the MCP spec, missing in the SDK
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
    # The SDK wraps our exceptions, so walk the chain to find the real one.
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
            # Leave out the rejected value, it may be private.
            problems = current.errors(include_input=False, include_url=False, include_context=False)
            return ErrorCode.INVALID_INPUT, "; ".join(
                f"{'.'.join(map(str, p['loc'])) or 'arguments'}: {p['msg']}" for p in problems
            )
        current = current.__cause__ or current.__context__
    # Unknown errors can contain paths or resume text, so only the type is logged.
    log.error("event=mcp_internal_error type=%s", type(root).__name__)
    return ErrorCode.INTERNAL, "internal error; see the server log"


class McpServer(FastMCP):
    # FastMCP 1.x has no middleware, so this relies on a few private attributes.
    def __init__(self, name: str, instructions: str) -> None:
        super().__init__(name, instructions=instructions)
        self._mcp_server.version = version("agentic-profile-matching")
        handlers = self._mcp_server.request_handlers
        # The SDK handles `initialize` itself.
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
                if isinstance(result.root, types.CallToolResult) and result.root.isError:
                    observation.outcome = "tool_error"
                return result

        return wrapper

    def _require_tool(self, name: str) -> None:
        if self._tool_manager.get_tool(name) is None:
            raise protocol_error(ErrorCode.INVALID_INPUT, "unknown tool")

    def _reject_unknown_arguments(self, name: str, arguments: dict[str, Any]) -> None:
        # The SDK drops these silently, so a misspelt filter would look like it worked.
        tool = self._tool_manager.get_tool(name)
        allowed = tool.parameters.get("properties", {}) if tool else {}
        if set(arguments) - set(allowed):
            raise SandboxError(f"unknown argument; allowed: {', '.join(sorted(allowed)) or 'none'}")

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        # Tool failures go back as results so the model can recover.
        try:
            self._reject_unknown_arguments(name, arguments)
            return await super().call_tool(name, arguments)
        except Exception as exc:
            code, message = describe_error(exc)
            return types.CallToolResult(
                content=[types.TextContent(type="text", text=message)],
                isError=True,
                _meta={"error_code": code.value},
            )

    async def read_resource(self, uri: AnyUrl | str) -> Any:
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
