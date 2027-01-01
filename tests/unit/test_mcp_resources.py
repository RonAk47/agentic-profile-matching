"""Resource discovery and reading, through a real MCP client session."""

import json
from urllib.parse import quote

import anyio
import pytest
from mcp.shared.exceptions import McpError
from mcp.shared.memory import create_connected_server_and_client_session as connect

from matcher.filesystem_mcp_server import create_server
from matcher.tools.fs_tools import FileSandbox

RESUMES = {
    "alice_smith.md": "# Alice Smith\nalice@example.com\nSenior Python engineer. Kubernetes.\n",
    "bob_jones.txt": "Bob Jones\nJava developer, 50% CI/CD work.\n",
}


@pytest.fixture
def settings(tmp_path, make_settings):
    (tmp_path / "resumes").mkdir()
    for name, text in RESUMES.items():
        (tmp_path / "resumes" / name).write_text(text, encoding="utf-8")
    return make_settings(data_dir=tmp_path, max_report_bytes=100)


def with_session(settings, use):
    async def run():
        with anyio.fail_after(30):
            async with connect(create_server(settings)) as session:
                return await use(session)

    return anyio.run(run)


def read(settings, uri):
    async def use(session):
        return (await session.read_resource(uri)).contents[0]

    return with_session(settings, use)


def read_error(settings, uri):
    # Caught inside the session: outside it, anyio would wrap it in an ExceptionGroup.
    async def use(session):
        with pytest.raises(McpError) as caught:
            await session.read_resource(uri)
        return caught.value.error

    return with_session(settings, use)


def test_client_discovers_and_reads_everything(settings):
    """Starting from the two list calls alone, reach every resume."""

    async def use(session):
        fixed = {str(r.uri): r for r in (await session.list_resources()).resources}
        templates = (await session.list_resource_templates()).resourceTemplates
        for uri in fixed:
            assert (await session.read_resource(uri)).contents[0].mimeType == "application/json"
        index = json.loads((await session.read_resource("resumes://index")).contents[0].text)
        texts = [(await session.read_resource(e["uri"])).contents[0].text for e in index]
        assert all(d.description for d in [*fixed.values(), *templates])
        return set(fixed), {t.uriTemplate for t in templates}, texts

    fixed, templates, texts = with_session(settings, use)
    assert fixed == {"resumes://index", "config://server"}
    assert templates == {
        "resumes://candidate/{candidate_id}",
        "resumes://search/{query}",
        "reports://file/{filename}",
    }
    assert ["Alice" in t for t in texts] == [True, False]


def test_resume_is_redacted_and_marked_untrusted(settings):
    text = read(settings, "resumes://candidate/alice_smith").text
    assert text == FileSandbox(settings).read_resume("alice_smith")
    assert "alice@example.com" not in text
    assert '<resume id="alice_smith">' in text


@pytest.mark.parametrize("query", ["kubernetes", "java developer", "50% CI/CD"])
def test_search_decodes_the_query_once(settings, query):
    hits = json.loads(read(settings, f"resumes://search/{quote(query, safe='')}").text)
    assert hits == FileSandbox(settings).search(query)
    assert len(hits) == 1


def test_report_round_trip_keeps_filename_case(settings):
    FileSandbox(settings).write_report("Backend_List.md", "# Zoë")
    assert read(settings, "reports://file/Backend_List.md").text == "# Zoë"


def test_config_shows_limits_but_no_paths(settings):
    content = read(settings, "config://server").text
    assert json.loads(content)["max_report_bytes"] == 100
    assert str(settings.data_dir) not in content


@pytest.mark.parametrize(
    ("uri", "code", "reason"),
    [
        ("resumes://nowhere", -32002, "not_found"),
        ("file:///etc/passwd", -32002, "not_found"),
        ("resumes://candidate/nobody", -32002, "not_found"),
        ("reports://file/none.md", -32002, "not_found"),
        ("resumes://candidate/..%2Fsecret", -32602, "invalid_input"),
        ("resumes://search/x", -32602, "invalid_input"),
        ("reports://file/..%2Fresumes%2Falice_smith.md", -32602, "invalid_input"),
    ],
)
def test_errors_have_standard_codes(settings, uri, code, reason):
    error = read_error(settings, uri)
    assert (error.code, error.data) == (code, {"error_code": reason})


def test_report_symlinked_to_a_resume_is_refused(settings):
    """Otherwise reports:// would serve a resume with its contact details intact."""
    reports = settings.data_dir / "reports"
    reports.mkdir()
    (reports / "x.md").symlink_to(settings.data_dir / "resumes" / "alice_smith.md")
    assert read_error(settings, "reports://file/x.md").code == -32002


def test_oversized_report_is_refused(settings):
    reports = settings.data_dir / "reports"
    reports.mkdir()
    (reports / "big.md").write_text("x" * 101)
    assert read_error(settings, "reports://file/big.md").code == -32602
