"""docs/mcp.md must list what the servers expose and what the agent calls."""

import re
from pathlib import Path

import anyio
import pytest

from matcher import candidate_db_mcp_server, filesystem_mcp_server
from matcher.matching_agent import DATABASE_TOOLS, FILE_TOOLS
from matcher.mcp_runtime import ErrorCode

DOC = (Path(__file__).resolve().parents[2] / "docs" / "mcp.md").read_text(encoding="utf-8")


def rows(server: str) -> dict[str, str]:
    found = re.findall(rf"^\| `{server}` \| `([^`]+)` \|(.*)\|$", DOC, re.MULTILINE)
    return {name: rest.rsplit("|", 1)[-1].strip() for name, rest in found if ".py" not in name}


@pytest.mark.parametrize(
    ("module", "name", "given"),
    [
        (filesystem_mcp_server, "resume-filesystem", FILE_TOOLS),
        (candidate_db_mcp_server, "candidate-database", DATABASE_TOOLS),
    ],
)
def test_tables_match_the_servers(settings, module, name, given):
    settings.data_dir.mkdir(exist_ok=True)
    server = module.create_server(settings)

    async def exposed():
        tools = {t.name for t in await server.list_tools()}
        uris = {str(r.uri) for r in await server.list_resources()}
        templates = {t.uriTemplate for t in await server.list_resource_templates()}
        return tools, uris | templates

    tools, uris = anyio.run(exposed)
    documented = rows(name)
    assert set(documented) == tools | uris
    assert {t for t in tools if documented[t] == "yes"} == set(given)


def test_diagrams_only_show_real_calls():
    calls = re.findall(r"tools/call ([a-z_, ]+)", DOC)
    shown = {name.strip() for line in calls for name in line.split(",")}
    assert shown <= {*FILE_TOOLS, *DATABASE_TOOLS, "watch_directory", "batch_process"}


def test_every_error_code_is_documented():
    for code in ErrorCode:
        assert f"| `{code.value}` |" in DOC
