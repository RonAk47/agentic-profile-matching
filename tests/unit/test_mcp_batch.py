import json
from dataclasses import replace

import anyio
import pytest
from mcp.shared.memory import create_connected_server_and_client_session as connect

from matcher.filesystem_mcp_server import create_server
from matcher.tools.fs_tools import FileSandbox


@pytest.fixture
def settings(tmp_path, make_settings):
    resumes = tmp_path / "resumes"
    resumes.mkdir()
    for name in ("alice", "bob", "carol"):
        text = f"{name} writes Python services. Mail {name}@example.com\n" + "word " * 120
        (resumes / f"{name}.md").write_text(text)
    (resumes / "broken.pdf").write_text("not a pdf")
    return make_settings(data_dir=tmp_path, batch_max_files=5, batch_max_chars=1_500)


def batch(settings, ids, progress=None, **arguments):
    async def run():
        with anyio.fail_after(30):
            async with connect(create_server(settings)) as session:
                return await session.call_tool(
                    "batch_process",
                    {"candidate_ids": ids, **arguments},
                    progress_callback=progress,
                )

    return anyio.run(run)


def parsed(result):
    assert not result.isError, result.content
    return json.loads(result.content[0].text)


def test_bad_files_do_not_fail_the_batch(settings):
    body = parsed(batch(settings, ["alice", "broken", "nobody", "../etc", "bob"]))
    assert (body["succeeded"], body["failed"]) == (2, 3)
    # Results keep the order of the request.
    assert [(r["candidate_id"], r.get("error_code")) for r in body["results"]] == [
        ("alice", None),
        ("broken", "unreadable_document"),
        ("nobody", "not_found"),
        ("../etc", "invalid_input"),
        ("bob", None),
    ]
    assert "text" not in body["results"][0]


def test_unexpected_failure_is_contained_and_not_leaked(settings, monkeypatch):
    original = FileSandbox._load_path

    def load(self, path):
        if path.stem == "bob":
            raise RuntimeError("secret /private/path")
        return original(self, path)

    monkeypatch.setattr(FileSandbox, "_load_path", load)
    result = batch(settings, ["alice", "bob"])
    body = parsed(result)
    assert body["results"][0]["status"] == "ok"
    assert body["results"][1]["error_code"] == "internal"
    assert "secret" not in result.content[0].text


def test_failure_after_loading_is_contained(settings, monkeypatch):
    original = FileSandbox.render

    def render(self, doc):
        if "bob writes" in doc.text:
            raise ValueError("cannot render")
        return original(self, doc)

    monkeypatch.setattr(FileSandbox, "render", render)
    body = parsed(batch(settings, ["alice", "bob"], include_text=True))
    assert [r["status"] for r in body["results"]] == ["ok", "error"]


def test_text_that_cannot_be_encoded_is_contained(settings, monkeypatch):
    original = FileSandbox._load_path

    def load(self, path):
        doc = original(self, path)
        return replace(doc, text="\ud800") if path.stem == "bob" else doc

    monkeypatch.setattr(FileSandbox, "_load_path", load)
    body = parsed(batch(settings, ["alice", "bob"]))
    assert [r["status"] for r in body["results"]] == ["ok", "error"]


def test_text_matches_read_resume_and_stays_within_the_limit(settings):
    body = parsed(batch(settings, ["alice", "bob", "carol"], include_text=True))
    alice, bob, carol = body["results"]
    assert alice["text"] == FileSandbox(settings).read_resume("alice")
    assert "example.com" not in alice["text"]
    assert "text" in bob
    assert carol["text_omitted"] is True
    assert "text" not in carol


@pytest.mark.parametrize("ids", [[], [f"c{i}" for i in range(6)]])
def test_batch_size_is_limited(settings, ids):
    result = batch(settings, ids)
    assert result.isError
    assert result.meta == {"error_code": "invalid_input"}


def test_duplicates_are_processed_once_and_progress_is_reported(settings):
    seen = []

    async def progress(done, total, message):
        seen.append((done, total))

    body = parsed(batch(settings, ["alice", "alice", "bob"], progress))
    assert [r["candidate_id"] for r in body["results"]] == ["alice", "bob"]
    assert seen == [(1, 2), (2, 2)]


def test_deleted_file_is_not_found(settings):
    sandbox = FileSandbox(settings)
    files = sandbox.resume_files()
    files["alice"].unlink()
    with pytest.raises(ValueError, match="no longer exists"):
        sandbox.load("alice", files)
