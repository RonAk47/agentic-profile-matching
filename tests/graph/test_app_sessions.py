"""Conversation recovery in the Streamlit page."""

import pytest
from streamlit.testing.v1 import AppTest

from matcher import app
from matcher.checkpoints import open_checkpointer
from tests.fakes import BACKEND_JD


def page():
    from matcher import app

    app.main()


@pytest.fixture
def graph(make_session, settings, monkeypatch):
    saver = open_checkpointer(settings)
    graph = make_session(checkpointer=saver).graph
    monkeypatch.setattr(app, "load_engine", lambda: app.Engine(graph, None))
    monkeypatch.setattr(app, "get_settings", lambda: settings)
    yield graph
    saver.conn.close()


def open_page(thread=None):
    at = AppTest.from_function(page, default_timeout=20)
    if thread:
        at.query_params["thread"] = thread
    at.run()
    assert not at.exception
    return at


def button(at, label):
    return next(b for b in at.button if b.label == label)


def test_reload_reopens_the_conversation(graph):
    first = open_page()
    first.chat_input[0].set_value(BACKEND_JD).run()
    thread = first.session_state.thread_id
    shown = len(first.chat_message)
    assert shown > 1

    assert len(open_page(thread).chat_message) == shown
    assert len(open_page().chat_message) == 0


def test_delete_removes_the_saved_conversation(graph):
    at = open_page()
    at.chat_input[0].set_value(BACKEND_JD).run()
    thread = at.session_state.thread_id
    button(at, "Delete this conversation").click().run()
    assert not at.exception
    assert at.session_state.thread_id != thread
    assert graph.get_state({"configurable": {"thread_id": thread}}).values == {}


def test_bad_thread_id_in_url_starts_a_new_conversation(graph):
    at = open_page("../../etc/passwd")
    assert at.session_state.thread_id != "../../etc/passwd"
