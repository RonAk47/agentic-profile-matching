"""The whole flow over both real servers: file dropped, noticed, indexed, then used in a chat."""

from langchain_core.messages import AIMessage

from matcher.mcp_client import CANDIDATE_DB_SERVER, McpClient
from matcher.refresh import ProfileStore, ResumeRefresher, ResumeWatcher
from matcher.schemas import Intent
from matcher.tools.rag import ResumeIndex
from tests.fakes import BACKEND_JD, tool_call


def test_dropped_resume_reaches_the_agent_through_both_servers(settings, make_session, llms):
    settings = settings.model_copy(update={"watch_poll_seconds": 0.05, "watch_settle_seconds": 0.1})
    folder = settings.data_dir / "resumes"
    folder.mkdir(parents=True)
    resume = "Engineer with 6 years of experience.\nSkills: {}\n" * 8
    (folder / "cand_01.txt").write_text(resume.replace("{}", "Python, Kafka"))

    store = ProfileStore({})
    index = ResumeIndex(settings)
    with McpClient(settings) as files, McpClient(settings, CANDIDATE_DB_SERVER) as database:
        watcher = ResumeWatcher(files, ResumeRefresher(settings, files, index, store), wait=10)
        watcher.step()
        (folder / "cand_02.txt").write_text(resume.replace("{}", "Rust, Kubernetes"))
        assert watcher.step().added == 1

        session = make_session(
            settings=settings, profiles=store, index=index, files=files, database=database
        )
        session.send(BACKEND_JD)
        llms.intents = [Intent.CHAT]
        llms.tool_replies = [
            tool_call("query_candidates", {"skills": ["Rust"]}, "t1"),
            tool_call("read_resume", {"candidate_id": "cand_02"}, "t2"),
            tool_call("write_report", {"filename": "rust.md", "content": "cand_02"}, "t3"),
            AIMessage("cand_02 knows Rust."),
        ]
        session.send("Who knows Rust? Save it.")

    found, text, _ = [m for m in llms.calls["tool_model"][-1] if m.type == "tool"]
    assert "cand_02" in found.content
    assert "cand_01" not in found.content
    assert "Rust, Kubernetes" in text.content
    assert (settings.data_dir / "reports" / "rust.md").read_text() == "cand_02"
    assert session.last_ai() == "cand_02 knows Rust."
