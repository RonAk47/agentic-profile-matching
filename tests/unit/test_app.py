import pytest
from langchain_core.messages import HumanMessage
from langgraph.types import Command

from matcher import app
from matcher.app import MAX_ECHO_CHARS, graph_input, movement_label, short_echo, shortlist_rows
from matcher.schemas import (
    CandidateScore,
    Decision,
    MatchReport,
    RankChange,
    Recommendation,
    ScoreBreakdown,
)
from tests.fakes import BACKEND_REQ, FakeIndex, make_profiles


def _score(cid: str, rank: int, total: float) -> CandidateScore:
    b = ScoreBreakdown(must_have=total, nice_to_have=0.5, experience=1.0, semantic=0.4)
    return CandidateScore(candidate_id=cid, name=cid.title(), rank=rank, total=total, breakdown=b)


def test_graph_input_resumes_only_when_paused():
    assert isinstance(graph_input(True, "done"), Command)
    payload = graph_input(False, "find python devs")
    assert isinstance(payload["messages"][0], HumanMessage)


def test_failed_startup_leaves_no_watcher_running(monkeypatch, make_settings):
    started = []

    def fail(settings):
        raise OSError("disk full")

    monkeypatch.setattr(app, "get_settings", lambda: make_settings(auto_refresh=True))
    monkeypatch.setattr(app, "load_profiles", lambda path: make_profiles())
    monkeypatch.setattr(app, "check_at_startup", lambda settings: None)
    monkeypatch.setattr(app, "ResumeIndex", lambda settings: FakeIndex(make_profiles()))
    monkeypatch.setattr(app.ResumeWatcher, "start", lambda self: started.append(self))
    monkeypatch.setattr(app, "open_checkpointer", fail)
    with pytest.raises(OSError, match="disk full"):
        app.load_engine.__wrapped__()
    assert started == []


def test_movement_labels():
    def change(movement, old=None, new=None, delta=0.0):
        return RankChange(
            candidate_id="a",
            name="A",
            movement=movement,
            old_rank=old,
            new_rank=new,
            total_delta=delta,
        )

    assert movement_label(change("up", 5, 2, 0.12)) == "↑ #5 → #2 (+0.12)"
    assert movement_label(change("down", 1, 3, -0.05)) == "↓ #1 → #3 (-0.05)"
    assert movement_label(change("new", new=4)) == "new at #4"
    assert movement_label(change("dropped", old=7)) == "dropped (was #7)"


def test_shortlist_rows_join_recommendations_and_changes():
    report = MatchReport(
        requirements=BACKEND_REQ,
        shortlist=[_score("cand_01", 1, 0.9), _score("cand_02", 2, 0.6)],
        recommendations=[
            Recommendation(candidate_id="cand_01", decision=Decision.HIRE, confidence=0.8)
        ],
        ranking_changes=[
            RankChange(candidate_id="cand_02", name="Cand_02", movement="new", new_rank=2)
        ],
    )
    rows = shortlist_rows(report)
    assert [r["Rank"] for r in rows] == [1, 2]
    assert rows[0]["Decision"] == "HIRE" and rows[0]["Confidence"] == 0.8
    assert rows[1]["Decision"] == "-" and rows[1]["Change"] == "new at #2"


def test_short_echo_truncates_long_text():
    assert short_echo("hi") == "hi"
    assert short_echo("x" * (MAX_ECHO_CHARS + 50)).endswith(" …")
