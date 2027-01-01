"""Saved conversations: restart, retention, deletion."""

import stat
import subprocess
import sys
import uuid
from datetime import UTC, datetime, timedelta

import pytest

from matcher.checkpoints import (
    checkpoint_time,
    delete_conversation,
    open_checkpointer,
    parse_thread_id,
    purge_expired,
)
from matcher.config import PROJECT_ROOT
from matcher.schemas import DeepAnalysisBatch, Intent, MatchReport
from tests.fakes import BACKEND_JD

FIRST_PROCESS = """
import sys
from matcher.checkpoints import open_checkpointer
from matcher.config import Settings
from matcher.matching_agent import build_graph
from matcher.schemas import Intent
from tests.fakes import BACKEND_JD, FakeIndex, FakeLLMs, Session, make_profiles

settings = Settings(_env_file=None, data_dir=sys.argv[1], shortlist_size=10)
llms = FakeLLMs()
llms.intents = [Intent.NEW_SEARCH]
session = Session(build_graph(
    settings=settings, profiles=make_profiles(), index=FakeIndex(make_profiles()),
    chat=llms.chat, structured=llms.structured, tool_model=llms.tool_model,
    checkpointer=open_checkpointer(settings)))
session.config = {"configurable": {"thread_id": sys.argv[2]}}
session.send(BACKEND_JD)
"""


@pytest.fixture
def saver(settings):
    saver = open_checkpointer(settings)
    yield saver
    saver.conn.close()


def test_conversation_continues_after_process_restart(settings, make_session, llms, saver):
    thread = str(uuid.uuid4())
    subprocess.run(  # noqa: S603
        [sys.executable, "-c", FIRST_PROCESS, str(settings.data_dir), thread],
        cwd=PROJECT_ROOT,
        check=True,
        timeout=60,
        capture_output=True,
    )
    session = make_session(checkpointer=saver)
    session.config = {"configurable": {"thread_id": thread}}
    assert session.paused
    assert isinstance(session.state["report"], MatchReport)
    before = len(session.state["messages"])

    llms.intents = [Intent.CHAT]
    session.send("thanks")
    messages = session.state["messages"]
    assert messages[0].text == BACKEND_JD
    assert len(messages) > before
    assert isinstance(session.state["report"], MatchReport)


def test_message_after_a_crashed_turn_is_not_lost(make_session, llms, saver):
    class Killed(BaseException):
        pass

    def crash(messages):
        raise Killed

    session = make_session(checkpointer=saver)
    working = llms.handlers[DeepAnalysisBatch]
    llms.handlers[DeepAnalysisBatch] = crash
    llms.intents = [Intent.NEW_SEARCH, Intent.NEW_SEARCH]
    with pytest.raises(Killed):
        session.send(BACKEND_JD)
    assert session.graph.get_state(session.config).next
    assert not session.paused

    llms.handlers[DeepAnalysisBatch] = working
    session.send("Second try. " + BACKEND_JD)
    texts = [m.text for m in session.state["messages"] if m.type == "human"]
    assert texts == [BACKEND_JD, "Second try. " + BACKEND_JD]
    assert session.paused
    assert isinstance(session.state["report"], MatchReport)


def test_database_files_are_owner_only(settings, make_session, saver):
    make_session(checkpointer=saver).send(BACKEND_JD)
    files = list(settings.data_dir.glob("checkpoints.sqlite*"))
    assert files
    assert {stat.S_IMODE(f.stat().st_mode) for f in files} == {0o600}


def test_deleted_conversation_is_gone_from_disk(settings, make_session, saver):
    session = make_session(checkpointer=saver)
    session.send(BACKEND_JD)
    other = make_session(checkpointer=saver)
    other.send("Looking for a Python engineer, zebra-marker")
    needle = BACKEND_JD.strip().splitlines()[0].encode()

    def on_disk(text):
        return any(text in f.read_bytes() for f in settings.data_dir.glob("checkpoints.sqlite*"))

    assert on_disk(needle)
    delete_conversation(saver, session.config["configurable"]["thread_id"])
    assert session.state == {}
    assert not on_disk(needle)
    assert on_disk(b"zebra-marker")


def test_purge_removes_only_idle_conversations(make_session, saver):
    session = make_session(checkpointer=saver)
    session.send(BACKEND_JD)
    now = datetime.now(UTC)
    assert purge_expired(saver, 30, now=now + timedelta(days=29)) == 0
    assert session.state
    assert purge_expired(saver, 30, now=now + timedelta(days=31)) == 1
    assert session.state == {}


def test_checkpoint_id_gives_creation_time(make_session, saver):
    session = make_session(checkpointer=saver)
    session.send(BACKEND_JD)
    latest = session.graph.get_state(session.config).config["configurable"]["checkpoint_id"]
    assert abs(checkpoint_time(latest) - datetime.now(UTC)) < timedelta(minutes=1)


@pytest.mark.parametrize("bad", [None, "", "1", "' OR 1=1", str(uuid.uuid1())])
def test_thread_id_from_url_must_be_uuid4(bad):
    assert parse_thread_id(bad) is None


def test_thread_id_is_normalised():
    good = uuid.uuid4()
    assert parse_thread_id(good.hex) == str(good)
