"""Sync client for an MCP server that runs as a child process over stdio."""

from __future__ import annotations

import asyncio
import atexit
import logging
import sys
import threading
from collections.abc import Awaitable, Callable, Collection
from concurrent.futures import Future
from datetime import timedelta
from typing import Any

import anyio
from langchain_core.tools import BaseTool, StructuredTool, ToolException
from langchain_mcp_adapters.tools import load_mcp_tools
from mcp import ClientSession, McpError, StdioServerParameters, types
from mcp.client.stdio import stdio_client

from matcher.config import PROJECT_ROOT, Settings, StorageSettings
from matcher.telemetry import observe

log = logging.getLogger(__name__)

FILESYSTEM_SERVER = "matcher.filesystem_mcp_server"
CANDIDATE_DB_SERVER = "matcher.candidate_db_mcp_server"
REQUEST_TIMEOUT = 408  # the SDK's code for a request that got no reply in time
DISCOVERY_TIMEOUT = 5.0
SHUTDOWN_TIMEOUT = 10.0
PING_TIMEOUT = 2.0
BACKSTOP = 5.0  # extra wait in case the SDK's own timeout does not fire


class McpClientError(Exception):
    pass


class McpUnavailableError(McpClientError):
    """The server could not be reached or did not reply in time."""


class McpCallError(McpClientError):
    """The server replied with an error."""

    def __init__(self, message: str, code: str | None = None):
        super().__init__(message)
        self.code = code


def server_env(settings: StorageSettings) -> dict[str, str]:
    # Only storage settings, so the server never receives the LLM keys.
    values = settings.model_dump(mode="json", include=set(StorageSettings.model_fields))
    values["data_dir"] = settings.data_dir.resolve()  # the server has its own cwd
    return {name.upper(): str(value) for name, value in values.items()}


class _Connection:
    # One task opens and closes the session, because anyio scopes can't change task.
    def __init__(self, params: StdioServerParameters, startup_timeout: float):
        self._params = params
        self._startup_timeout = startup_timeout
        self._stop = asyncio.Event()
        self.ready: Future[ClientSession] = Future()

    async def run(self) -> None:
        try:
            async with (
                stdio_client(self._params, errlog=sys.__stderr__) as (read, write),
                ClientSession(read, write) as session,
            ):
                with anyio.fail_after(self._startup_timeout):
                    await session.initialize()
                self.ready.set_result(session)
                await self._stop.wait()
        except Exception as exc:
            if self.ready.done():
                log.warning("event=mcp_client_disconnect error=%s", type(exc).__name__)
            else:
                self.ready.set_exception(exc)

    async def stop(self) -> None:
        self._stop.set()


class McpClient:
    """Connects on first use, and again after the server dies. Safe to share between threads."""

    def __init__(self, settings: Settings, module: str = FILESYSTEM_SERVER):
        self._startup_timeout = settings.mcp_startup_timeout_seconds
        self._call_timeout = settings.mcp_call_timeout_seconds
        self._params = StdioServerParameters(
            command=sys.executable,
            args=["-m", module],
            env=server_env(settings),
            cwd=PROJECT_ROOT,
        )
        self._lock = threading.RLock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._connection: _Connection | None = None
        self._finished: Future[None] | None = None
        self._closed = False

    def __enter__(self) -> McpClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def tools(self, names: Collection[str]) -> list[BaseTool]:
        """Discover the server's tools and return the named ones as sync LangChain tools."""
        with observe("mcp_client_discover"):
            try:
                found = self._request(load_mcp_tools, DISCOVERY_TIMEOUT)
            except McpUnavailableError:
                # Listing has no side effects, so one retry on a new server is safe.
                self._disconnect()
                found = self._request(load_mcp_tools, DISCOVERY_TIMEOUT)
        by_name = {tool.name: tool for tool in found}
        if missing := sorted(set(names) - by_name.keys()):
            log.warning("event=mcp_tools_missing names=%s", ",".join(missing))
        return [self._as_sync_tool(by_name[name]) for name in names if name in by_name]

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> str:
        with observe("mcp_client_call", tool=name):
            result: types.CallToolResult = self._request(
                lambda session: session.call_tool(
                    name, arguments, read_timeout_seconds=timedelta(seconds=self._call_timeout)
                ),
                self._call_timeout + BACKSTOP,
            )
            text = "\n".join(c.text for c in result.content if isinstance(c, types.TextContent))
            if result.isError:
                raise McpCallError(text or "the tool failed", (result.meta or {}).get("error_code"))
            return text

    def read_resource(self, uri: str) -> str:
        # The URI can hold a search query, so it is not logged.
        with observe("mcp_client_read"):
            result: types.ReadResourceResult = self._request(
                lambda session: session.read_resource(types.AnyUrl(uri)), self._call_timeout
            )
            return "\n".join(
                c.text for c in result.contents if isinstance(c, types.TextResourceContents)
            )

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._disconnect()
            if self._loop is None or self._thread is None:
                return
            self._loop.call_soon_threadsafe(self._loop.stop)
            self._thread.join(SHUTDOWN_TIMEOUT)
            if not self._thread.is_alive():
                self._loop.close()
            self._loop = self._thread = None
            atexit.unregister(self.close)

    def _as_sync_tool(self, tool: BaseTool) -> BaseTool:
        # The adapter's tools are async-only and return content blocks; the graph needs text.
        def call(**arguments: Any) -> str:
            try:
                return self.call_tool(tool.name, arguments)
            except McpClientError as exc:
                raise ToolException(str(exc)) from exc

        return StructuredTool(
            name=tool.name,
            description=tool.description,
            args_schema=tool.args_schema,
            func=call,
            handle_tool_error=True,
        )

    def _request[T](self, send: Callable[[ClientSession], Awaitable[T]], timeout: float) -> T:
        connection, session, loop = self._connect()

        async def run() -> T:
            return await send(session)

        future = asyncio.run_coroutine_threadsafe(run(), loop)
        try:
            return future.result(timeout)
        except TimeoutError as exc:
            future.cancel()
            self._drop_if_hung(connection, session, loop)
            raise McpUnavailableError("the MCP server took too long to reply") from exc
        except McpError as exc:
            if exc.error.code == REQUEST_TIMEOUT:
                self._drop_if_hung(connection, session, loop)
                raise McpUnavailableError("the MCP server took too long to reply") from exc
            if exc.error.code == types.CONNECTION_CLOSED:
                self._disconnect(connection)
                raise McpUnavailableError("the MCP server stopped") from exc
            data = exc.error.data
            code = data.get("error_code") if isinstance(data, dict) else None
            raise McpCallError(exc.error.message, code) from exc
        except (anyio.ClosedResourceError, anyio.BrokenResourceError) as exc:
            self._disconnect(connection)
            raise McpUnavailableError("the MCP server stopped") from exc

    def _drop_if_hung(
        self, connection: _Connection, session: ClientSession, loop: asyncio.AbstractEventLoop
    ) -> None:
        # A slow call leaves the server able to answer a ping; a hung server needs replacing.
        ping = asyncio.run_coroutine_threadsafe(session.send_ping(), loop)
        try:
            ping.result(PING_TIMEOUT)
        except Exception:
            ping.cancel()
            log.warning("event=mcp_server_hung action=disconnect")
            self._disconnect(connection)

    def _connect(self) -> tuple[_Connection, ClientSession, asyncio.AbstractEventLoop]:
        with self._lock:
            if self._closed:
                raise McpUnavailableError("the MCP client is closed")
            loop = self._ensure_loop()
            if self._connection is None:
                with observe("mcp_client_connect"):
                    self._connection = _Connection(self._params, self._startup_timeout)
                    self._finished = asyncio.run_coroutine_threadsafe(self._connection.run(), loop)
                    try:
                        self._connection.ready.result(self._startup_timeout + BACKSTOP)
                    except BaseException as exc:  # Ctrl-C must not leave a half-open connection
                        self._disconnect()
                        if not isinstance(exc, Exception):
                            raise
                        raise McpUnavailableError("the MCP server did not start") from exc
            return self._connection, self._connection.ready.result(), loop

    def _disconnect(self, only: _Connection | None = None) -> None:
        with self._lock:
            connection, finished = self._connection, self._finished
            # Another thread may have reconnected already.
            if connection is None or (only is not None and only is not connection):
                return
            self._connection = self._finished = None
            if self._loop is None or finished is None:
                return
            asyncio.run_coroutine_threadsafe(connection.stop(), self._loop)
            try:
                finished.result(SHUTDOWN_TIMEOUT)
            except TimeoutError:
                finished.cancel()
                log.warning("event=mcp_client_disconnect error=timeout")

    def _ensure_loop(self) -> asyncio.AbstractEventLoop:
        if self._loop is None:
            self._loop = asyncio.new_event_loop()
            self._thread = threading.Thread(
                target=self._loop.run_forever, name="mcp-client", daemon=True
            )
            self._thread.start()
            atexit.register(self.close)
        return self._loop
