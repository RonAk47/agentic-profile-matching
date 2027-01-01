"""The agent reaches resume files only through the real MCP server."""

import subprocess
import sys

import pytest
from langchain_core.messages import AIMessage
from pydantic import SecretStr

from matcher.candidate_db import write_candidate_db
from matcher.llm import tool_llm
from matcher.matching_agent import DATABASE_TOOLS, FILE_TOOLS
from matcher.mcp_client import CANDIDATE_DB_SERVER, McpClient
from matcher.schemas import Intent
from tests.fakes import BACKEND_JD, tool_call


@pytest.fixture
def resumes(settings):
    folder = settings.data_dir / "resumes"
    folder.mkdir(parents=True)
    (folder / "cand_01.txt").write_text("Backend engineer, Kafka and Python. " * 10)
    return folder


@pytest.fixture
def files(settings, resumes):
    with McpClient(settings) as client:
        yield client


def ask(session, llms, *replies):
    session.send(BACKEND_JD)
    llms.intents = [Intent.CHAT]
    llms.tool_replies = list(replies)
    session.send("check the files")
    return llms.calls["tool_model"][-1][-1]


def test_agent_reads_and_writes_files_over_mcp(make_session, llms, files, settings):
    ask(
        make_session(files=files),
        llms,
        tool_call("read_resume", {"candidate_id": "cand_01"}, "t1"),
        tool_call("write_report", {"filename": "notes.md", "content": "# Notes"}, "t2"),
        AIMessage("Done."),
    )
    read_result, result = [m for m in llms.calls["tool_model"][-1] if m.type == "tool"]
    assert "Kafka" in read_result.content
    assert '<resume id="cand_01"' in read_result.content
    assert "notes.md" in result.content
    assert [p.read_text() for p in settings.data_dir.rglob("notes.md")] == ["# Notes"]


@pytest.fixture
def database(settings, profiles):
    write_candidate_db(settings.candidate_db_path, profiles)
    with McpClient(settings, CANDIDATE_DB_SERVER) as client:
        yield client


def test_one_run_uses_both_mcp_servers(make_session, llms, files, database, profiles):
    ask(
        make_session(files=files, database=database),
        llms,
        tool_call("query_candidates", {"min_years": 0, "limit": 50}, "t1"),
        tool_call("read_resume", {"candidate_id": "cand_01"}, "t2"),
        AIMessage("Done."),
    )
    query, resume = [m for m in llms.calls["tool_model"][-1] if m.type == "tool"]
    assert f'"total": {len(profiles)}' in query.content
    assert "Kafka" in resume.content


def test_one_server_down_leaves_the_other_usable(make_session, llms, files, settings):
    with McpClient(settings, "matcher.no_such_server") as broken:
        ask(make_session(files=files, database=broken), llms, AIMessage("Ok."))
    assert set(FILE_TOOLS) <= set(llms.bound_tools)
    assert not set(DATABASE_TOOLS) & set(llms.bound_tools)


def test_only_the_milestone_1_file_tools_are_offered(make_session, llms, files):
    ask(make_session(files=files), llms)
    assert set(FILE_TOOLS) <= set(llms.bound_tools)
    assert not {"watch_directory", "batch_process"} & set(llms.bound_tools)


@pytest.mark.parametrize(
    ("name", "args"),
    [("read_resume", {"candidate_id": "../../.env"}), ("read_resume", {"wrong": 1})],
)
def test_server_errors_go_back_to_the_model(make_session, llms, files, name, args):
    session = make_session(files=files)
    result = ask(session, llms, tool_call(name, args), AIMessage("No such file."))
    assert result.type == "tool"
    assert result.content
    assert session.last_ai() == "No such file."


def test_agent_answers_without_files_when_the_server_cannot_start(
    make_session, llms, settings, caplog
):
    with McpClient(settings, module="matcher.no_such_server") as broken:
        session = make_session(files=broken)
        ask(session, llms, AIMessage("Short answer."))
    assert session.last_ai() == "Short answer."
    assert not set(FILE_TOOLS) & set(llms.bound_tools)
    assert "compare_candidates" in llms.bound_tools
    assert "event=mcp_tools_unavailable" in caplog.text


def test_mcp_tool_schemas_bind_for_every_provider(files, settings):
    keys = ("google_api_key", "groq_api_key", "openrouter_api_key")
    keyed = settings.model_copy(update=dict.fromkeys(keys, SecretStr("not-a-key")))
    model = tool_llm(files.tools(FILE_TOOLS), keyed)
    bound = [model.runnable, *model.fallbacks]
    assert len(bound) == len(settings.provider_order) == 3
    assert all(b.kwargs["tools"] for b in bound)


def test_agent_module_does_not_load_the_file_tools():
    # A fresh interpreter, because other tests import fs_tools themselves.
    code = "import sys, matcher.matching_agent; print('matcher.tools.fs_tools' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)  # noqa: S603
    assert out.stdout.strip() == "False"
