"""The MCP tools must behave exactly like the in-process Milestone 1 tools they replace."""

import json

import anyio
import pytest
from mcp.shared.memory import create_connected_server_and_client_session as connect

from matcher.filesystem_mcp_server import create_server
from matcher.tools.fs_tools import FileSandbox, make_fs_tools

RESUMES = {
    "alice_smith.md": "# Alice Smith\nSenior Python engineer. Kubernetes, Kubernetes, AWS.\n",
    "bob_jones.txt": "Bob Jones\nJava developer with some Kubernetes exposure. Zoë.\n",
    "broken.pdf": "not a pdf",
}


@pytest.fixture
def settings(tmp_path, make_settings):
    (tmp_path / "resumes").mkdir()
    for name, text in RESUMES.items():
        (tmp_path / "resumes" / name).write_text(text, encoding="utf-8")
    return make_settings(data_dir=tmp_path, max_report_bytes=100)


def call(settings, name, arguments):
    async def run():
        with anyio.fail_after(30):
            async with connect(create_server(settings)) as session:
                return await session.call_tool(name, arguments)

    return anyio.run(run)


@pytest.fixture
def old_tools(settings):
    return {t.name: t for t in make_fs_tools(FileSandbox(settings))}


@pytest.mark.parametrize(
    ("name", "arguments"),
    [
        ("list_resumes", {}),
        ("read_resume", {"candidate_id": "alice_smith"}),
        ("search_files", {"query": "kubernetes"}),
        ("search_files", {"query": "zoë", "max_results": 1}),
        ("search_files", {"query": "no such phrase"}),
        ("write_report", {"filename": "a.md", "content": "# Report"}),
        ("write_report", {"filename": "a.json", "content": '{"a": 1}'}),
    ],
)
def test_output_matches_the_old_tool(settings, old_tools, name, arguments):
    result = call(settings, name, arguments)
    assert not result.isError
    assert [c.text for c in result.content] == [old_tools[name].invoke(arguments)]


@pytest.mark.parametrize(
    ("name", "arguments", "code"),
    [
        ("read_resume", {"candidate_id": "../secret"}, "invalid_input"),
        ("read_resume", {"candidate_id": "nobody"}, "not_found"),
        ("read_resume", {"candidate_id": "broken"}, "unreadable_document"),
        ("search_files", {"query": "x"}, "invalid_input"),
        ("write_report", {"filename": "../a.md", "content": "x"}, "invalid_input"),
        ("write_report", {"filename": "a.md", "content": "x" * 101}, "invalid_input"),
    ],
)
def test_errors_match_the_old_tool_and_carry_a_code(settings, old_tools, name, arguments, code):
    result = call(settings, name, arguments)
    assert result.isError
    assert result.content[0].text == old_tools[name].invoke(arguments)
    assert result.meta == {"error_code": code}


def test_names_descriptions_and_arguments_match(settings, old_tools):
    async def run():
        async with connect(create_server(settings)) as session:
            return (await session.list_tools()).tools

    tools = {t.name: t for t in anyio.run(run)}
    assert tools.keys() >= old_tools.keys()
    for name, old in old_tools.items():
        schema = old.get_input_schema().model_json_schema()
        assert tools[name].description == old.description
        assert tools[name].inputSchema["properties"].keys() == schema.get("properties", {}).keys()
        assert tools[name].inputSchema.get("required") == schema.get("required")
        assert tools[name].annotations.readOnlyHint is (name != "write_report")


def test_written_report_is_on_disk(settings):
    call(settings, "write_report", {"filename": "a.json", "content": '{"a": 1}'})
    assert json.loads((settings.data_dir / "reports" / "a.json").read_text()) == {"a": 1}
