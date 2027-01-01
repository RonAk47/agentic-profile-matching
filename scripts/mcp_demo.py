"""Walk through both MCP servers as a plain MCP client. No LLM, keys or real resumes needed.

.venv/bin/python scripts/mcp_demo.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import anyio
from mcp import ClientSession, McpError, StdioServerParameters
from mcp.client.stdio import stdio_client

from matcher.candidate_db import write_candidate_db
from matcher.config import PROJECT_ROOT, StorageSettings
from matcher.loaders import load_document
from matcher.mcp_client import CANDIDATE_DB_SERVER, FILESYSTEM_SERVER, server_env
from matcher.profiles import extract_profile

WIDTH = 96
RESUME = """{title}

SUMMARY
{title} with {years} years of experience. Reach me at demo.person@example.com.

SKILLS
{skills}

EXPERIENCE
{title}, Example Company
Jan {start} - Dec 2025
- Built and ran production services with {skills}.
"""


def write_resume(folder: Path, cid: str, title: str, skills: str, start: int) -> None:
    text = RESUME.format(title=title, skills=skills, start=start, years=2026 - start)
    (folder / f"{cid}.txt").write_text(text, encoding="utf-8")


def heading(text: str) -> None:
    print(f"\n== {text}")


def show(label: str, value: Any) -> None:
    line = " ".join(str(value).split())
    print(f"   {label}: {line if len(line) <= WIDTH else line[: WIDTH - 3] + '...'}")


@asynccontextmanager
async def connect(settings: StorageSettings, module: str) -> AsyncIterator[ClientSession]:
    params = StdioServerParameters(
        command=sys.executable, args=["-m", module], env=server_env(settings), cwd=PROJECT_ROOT
    )
    async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
        info = await session.initialize()
        heading(f"initialize -> {info.serverInfo.name} (protocol {info.protocolVersion})")
        yield session


async def discover(session: ClientSession) -> None:
    show("tools", ", ".join(t.name for t in (await session.list_tools()).tools))
    show("resources", ", ".join(str(r.uri) for r in (await session.list_resources()).resources))
    templates = (await session.list_resource_templates()).resourceTemplates
    show("templates", ", ".join(t.uriTemplate for t in templates))


async def call(session: ClientSession, tool: str, **arguments: Any) -> str:
    result = await session.call_tool(tool, arguments)
    text = result.content[0].text
    error = f" (error {(result.meta or {}).get('error_code')})" if result.isError else ""
    show(tool + error, text)
    return text


async def read(session: ClientSession, uri: str) -> None:
    try:
        result = await session.read_resource(uri)
        show(uri, result.contents[0].text)
    except McpError as exc:
        show(f"{uri} (JSON-RPC error {exc.error.code})", exc.error.message)


async def files_demo(settings: StorageSettings) -> None:
    async with connect(settings, FILESYSTEM_SERVER) as session:
        await discover(session)

        heading("resources")
        await read(session, "config://server")
        await read(session, "resumes://index")
        await read(session, "resumes://candidate/nobody")

        heading("Milestone 1 tools")
        await call(session, "list_resumes")
        await call(session, "search_files", query="Kafka")
        await call(session, "read_resume", candidate_id="../../.env")
        await call(session, "write_report", filename="demo.md", content="# Demo report")
        await read(session, "reports://file/demo.md")

        heading("batch_process: one bad id does not fail the rest")
        await call(session, "batch_process", candidate_ids=["backend_dev", "nobody", "data_dev"])

        heading("watch_directory: a resume is dropped in while the call is waiting")
        cursor = json.loads(await call(session, "watch_directory", timeout_seconds=0))["cursor"]
        async with anyio.create_task_group() as tg:

            async def drop() -> None:
                await anyio.sleep(0.5)
                write_resume(settings.resumes_dir, "platform_dev", "Platform Engineer", "Go", 2019)

            tg.start_soon(drop)
            await call(session, "watch_directory", cursor=cursor, timeout_seconds=20)


async def database_demo(settings: StorageSettings) -> None:
    profiles = {}
    for path in sorted(settings.resumes_dir.glob("*.txt")):
        doc = load_document(path, settings=settings)
        profiles[path.stem] = extract_profile(doc, path.name)
    write_candidate_db(settings.candidate_db_path, profiles)

    async with connect(settings, CANDIDATE_DB_SERVER) as session:
        await discover(session)
        heading("candidate facts, read only")
        await read(session, "candidates://summary")
        await call(session, "query_candidates", skills=["python"], min_years=5)
        await call(session, "skill_statistics", limit=3)


async def run(data_dir: Path) -> None:
    settings = StorageSettings(
        _env_file=None,
        data_dir=data_dir,
        watch_poll_seconds=0.1,
        watch_settle_seconds=0.3,
        log_level="ERROR",
    )
    settings.resumes_dir.mkdir(parents=True)
    write_resume(settings.resumes_dir, "backend_dev", "Backend Engineer", "Python, Kafka", 2018)
    write_resume(settings.resumes_dir, "data_dev", "Data Engineer", "Python, Spark", 2021)
    await files_demo(settings)
    await database_demo(settings)


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        anyio.run(run, Path(tmp).resolve() / "data")
    print("\nDone. The temporary folder was removed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
