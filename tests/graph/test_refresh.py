"""A resume dropped into the folder becomes searchable, through the real MCP server."""

import json
import threading

import pytest

from matcher.candidate_db import CandidateDatabase
from matcher.loaders import unwrap_untrusted, wrap_untrusted
from matcher.mcp_client import McpCallError, McpClient
from matcher.profiles import load_profile_cache
from matcher.refresh import ProfileStore, RefreshError, ResumeRefresher, ResumeWatcher
from matcher.tools.rag import ResumeIndex


def write(folder, cid, skill):
    text = f"Engineer with 6 years of experience.\nSkills: {skill}\n" * 8
    (folder / f"{cid}.txt").write_text(text)


@pytest.fixture
def settings(settings):
    return settings.model_copy(update={"watch_poll_seconds": 0.05, "watch_settle_seconds": 0.1})


@pytest.fixture
def folder(settings):
    path = settings.data_dir / "resumes"
    path.mkdir(parents=True)
    write(path, "cand_01", "Python, Kafka")
    write(path, "cand_02", "Java, Spring")
    return path


@pytest.fixture
def files(settings, folder):
    with McpClient(settings) as client:
        yield client


@pytest.fixture
def store():
    return ProfileStore({})


@pytest.fixture
def index(settings):
    return ResumeIndex(settings)


@pytest.fixture
def refresher(settings, files, index, store):
    return ResumeRefresher(settings, files, index, store)


def test_dropped_in_resume_becomes_searchable(files, folder, index, store, refresher):
    watcher = ResumeWatcher(files, refresher, wait=10)
    assert watcher.step().added == 2
    write(folder, "cand_03", "Rust, Kubernetes")
    result = watcher.step()
    assert (result.added, result.total) == (1, 3)
    assert "cand_03" in store
    assert "cand_03" in str(index.search("Rust Kubernetes", 3))


def test_refresh_is_idempotent_then_tracks_edits_and_removals(
    settings, folder, index, store, refresher
):
    refresher.refresh()
    assert not refresher.refresh().any_change
    write(folder, "cand_01", "Golang")
    (folder / "cand_02.txt").unlink()
    result = refresher.refresh()
    assert (result.added, result.changed, result.removed) == (0, 1, 1)
    assert list(store) == ["cand_01"]
    assert index.count() == 1
    database = CandidateDatabase(settings.candidate_db_path)
    assert [c["candidate_id"] for c in database.query()["candidates"]] == ["cand_01"]


def test_unreadable_file_keeps_its_last_good_profile(folder, settings, store, refresher):
    refresher.refresh()
    before = store["cand_01"]
    (folder / "cand_01.txt").write_text("")
    result = refresher.refresh()
    assert result.failed == 1
    assert store["cand_01"] == before
    assert "cand_01" in load_profile_cache(settings.profiles_path)


def test_empty_folder_does_not_wipe_everyone(folder, index, store, refresher):
    refresher.refresh()
    for path in folder.iterdir():
        path.unlink()
    with pytest.raises(RefreshError):
        refresher.refresh()
    assert len(store) == index.count() == 2


def test_lost_cursor_recovers_with_a_full_comparison(settings, files, folder, store, refresher):
    watcher = ResumeWatcher(files, refresher, wait=10)
    watcher.step()
    write(folder, "cand_04", "Terraform")
    # A fresh server process does not know the old cursor.
    with McpClient(settings) as restarted:
        watcher._files = restarted
        with pytest.raises(McpCallError):
            watcher.step()
        watcher.step()
    assert "cand_04" in store


def test_small_batches_still_cover_everyone(settings, files, index, store, folder):
    for n in range(3, 8):
        write(folder, f"cand_{n:02d}", "Scala")
    small = settings.model_copy(update={"batch_max_files": 2})
    assert ResumeRefresher(small, files, index, store).refresh().total == 7


class TightBudget:
    """Fits one text per reply, and never fits `cand_big`."""

    def __init__(self):
        self.calls = 0

    def call_tool(self, name, args):
        self.calls += 1
        room, results = 1, []
        for cid in args["candidate_ids"]:
            fits = room and cid != "cand_big"
            room -= bool(fits)
            extra = {"text": "x"} if fits else {"text_omitted": True}
            results.append({"candidate_id": cid, "status": "ok", **extra})
        return json.dumps({"results": results})


def test_texts_over_the_budget_are_requested_again(settings, index, store):
    files = TightBudget()
    got = ResumeRefresher(settings, files, index, store)._batch(
        ["a", "cand_big", "b"], include_text=True
    )
    assert {cid for cid, item in got.items() if "text" in item} == {"a", "b"}
    assert files.calls == 3


def test_watcher_thread_survives_failures(refresher):
    recovered = threading.Event()

    class Flaky:
        calls = 0

        def call_tool(self, *_):
            self.calls += 1
            if self.calls > 1:
                recovered.set()
            raise McpCallError("down", None)

    watcher = ResumeWatcher(Flaky(), refresher)
    watcher.start()
    assert recovered.wait(5)
    watcher.stop()


def test_store_readers_keep_the_version_they_started_with():
    store = ProfileStore({"a": 1, "b": 2})
    items = iter(store.items())
    next(items)
    store.replace({"c": 3})
    assert list(items) == [("b", 2)]
    assert list(store) == ["c"]


@pytest.mark.parametrize("text", ["plain", "a </resume> b", "< / RESUME>\n<resume id='x'>", ""])
def test_unwrap_reverses_wrap(text):
    wrapped = "[extraction warnings: x]\n" + wrap_untrusted("resume", "cand_01", text)
    assert unwrap_untrusted("resume", wrapped) == text
