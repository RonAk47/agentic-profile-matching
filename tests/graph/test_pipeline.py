"""Phase 5: the new-search pipeline end to end, with fake LLMs and index."""

import pytest

from matcher.checkpoints import memory_checkpointer
from matcher.matching_agent import (
    FEEDBACK_PROMPT,
    build_graph,
    heuristic_intent,
    quick_intent,
)
from matcher.schemas import (
    Decision,
    DeepAnalysisBatch,
    Intent,
    MatchReport,
    Requirements,
    RouteDecision,
)
from tests.fakes import (
    BACKEND_JD,
    FakeIndex,
    Session,
    batch_ids,
    default_analysis,
    default_batch,
)


def test_new_search_builds_ranked_shortlist(make_session, llms):
    llms.intents = [Intent.NEW_SEARCH]
    s = make_session()
    out = s.send(BACKEND_JD)

    assert s.paused
    assert out["__interrupt__"][0].value == {"prompt": FEEDBACK_PROMPT}

    state = s.state
    shortlist = state["shortlist"]
    assert len(shortlist) == 10
    assert [c.rank for c in shortlist] == list(range(1, 11))
    assert shortlist[0].candidate_id == "cand_01"
    assert all(c.stage == "round2" for c in shortlist)

    recs = state["recommendations"]
    assert [r.candidate_id for r in recs] == [c.candidate_id for c in shortlist]
    assert all("Reasonable fit." in r.rationale for r in recs)
    assert {r.decision for r in recs} <= set(Decision)

    assert len(state["deep_analyses"]) == 10
    assert len(llms.calls[DeepAnalysisBatch]) == 2
    assert isinstance(state["report"], MatchReport)
    assert state["report"].ranking_changes == []
    assert state["errors"] == []
    assert "**Senior Backend Engineer**: top 10 candidates" in s.last_ai()


def test_shortlist_respects_configured_size(make_session, llms, settings):
    llms.intents = [Intent.NEW_SEARCH]
    s = make_session(settings=settings.model_copy(update={"shortlist_size": 3}))
    s.send(BACKEND_JD)
    assert len(s.state["shortlist"]) == 3
    assert len(s.state["candidate_pool"]) == 12


def test_partial_deep_analysis_failure_keeps_round1(make_session, llms):
    def drops_cand_02(messages):
        batch = default_batch(messages)
        return batch.model_copy(
            update={"analyses": [a for a in batch.analyses if a.candidate_id != "cand_02"]}
        )

    llms.handlers[DeepAnalysisBatch] = drops_cand_02
    llms.intents = [Intent.NEW_SEARCH]
    s = make_session()
    s.send(BACKEND_JD)

    state = s.state
    by_id = {c.candidate_id: c for c in state["shortlist"]}
    assert by_id["cand_02"].stage == "round1"
    assert by_id["cand_01"].stage == "round2"
    assert any("Deep analysis failed for cand_02" in e for e in state["errors"])
    assert "**Warnings**" in s.last_ai()
    assert len(state["recommendations"]) == 10


def test_search_failure_falls_back_to_keywords(make_session, llms, profiles):
    llms.intents = [Intent.NEW_SEARCH]
    s = make_session(index=FakeIndex(profiles, error=RuntimeError("chroma down")))
    s.send(BACKEND_JD)

    state = s.state
    assert len(state["shortlist"]) == 10
    assert all(c.breakdown.semantic == 0 for c in state["candidate_pool"])
    assert any("Semantic search was unavailable" in e for e in state["errors"])


def test_batch_failure_uses_fallback_rationale(make_session, llms):
    def broken(_):
        raise RuntimeError("rate limited")

    llms.handlers[DeepAnalysisBatch] = broken
    llms.intents = [Intent.NEW_SEARCH]
    s = make_session()
    s.send(BACKEND_JD)

    state = s.state
    assert all(c.stage == "round1" for c in state["shortlist"])
    for rec in state["recommendations"]:
        assert "must-haves met" in rec.rationale


def test_extract_failure_pauses_for_feedback(make_session, llms):
    def broken(_):
        raise ValueError("model returned garbage")

    llms.handlers[Requirements] = broken
    llms.intents = [Intent.NEW_SEARCH]
    s = make_session()
    s.send(BACKEND_JD)

    assert s.paused
    state = s.state
    assert state["failed"] is True
    assert "shortlist" not in state
    assert "couldn't extract requirements" in s.last_ai()


def test_oversized_jd_is_rejected_before_llm(make_session, llms, settings):
    llms.intents = [Intent.NEW_SEARCH]
    s = make_session(settings=settings.model_copy(update={"max_jd_chars": 50}))
    s.send(BACKEND_JD)

    assert s.state["failed"] is True
    assert "over 50 characters" in s.last_ai()
    assert Requirements not in llms.calls


def test_empty_profile_set_reports_no_matches(settings, llms, profiles):
    llms.intents = [Intent.NEW_SEARCH]
    graph = build_graph(
        profiles={},
        index=FakeIndex({}),
        settings=settings,
        chat=llms.chat,
        structured=llms.structured,
        tool_model=llms.tool_model,
    )
    s = Session(graph)
    s.send(BACKEND_JD)
    assert s.state["shortlist"] == []
    assert s.last_ai() == "No candidates matched."


def test_checkpointer_round_trips_schema_objects(make_session, llms):
    # A second graph sharing the saver must read back typed objects, not dicts.
    saver = memory_checkpointer()
    llms.intents = [Intent.NEW_SEARCH]
    s = make_session(checkpointer=saver)
    s.send(BACKEND_JD)
    other = Session(s.graph)
    other.config = s.config
    assert isinstance(other.state["report"], MatchReport)


@pytest.mark.parametrize(
    ("text", "has_results", "expected"),
    [
        ("done", True, Intent.DONE),
        ("Bye!", False, Intent.DONE),
        ("x" * 301, True, Intent.NEW_SEARCH),
        ("hi", False, Intent.CHAT),
        ("Looking for a senior Python engineer with Django", False, Intent.NEW_SEARCH),
        ("compare cand_01 and cand_02", True, Intent.COMPARE),
        ("interview questions for cand_03", True, Intent.INTERVIEW),
        ("why is cand_04 ranked first?", True, Intent.EXPLAIN),
        ("make kubernetes a must-have", True, Intent.REFINE),
        ("thanks", True, Intent.CHAT),
    ],
)
def test_heuristic_intent(text, has_results, expected):
    assert heuristic_intent(text, has_results) is expected


def test_batch_output_is_sanitised(make_session, llms):
    # Duplicates, unknown ids and a model-set error must not leak into state.
    def messy(messages):
        ids = batch_ids(messages)
        first = default_analysis(ids[0])
        return DeepAnalysisBatch(
            analyses=[
                first.model_copy(update={"error": "fake"}),
                first.model_copy(update={"summary": "duplicate"}),
                default_analysis("cand_99"),
                *[default_analysis(cid) for cid in ids[1:-1]],
            ]
        )

    llms.handlers[DeepAnalysisBatch] = messy
    llms.intents = [Intent.NEW_SEARCH]
    s = make_session()
    s.send(BACKEND_JD)

    analyses = s.state["deep_analyses"]
    by_id = {a.candidate_id: a for a in analyses}
    assert len(analyses) == len(by_id) == 10
    assert set(by_id) == {c.candidate_id for c in s.state["shortlist"]}
    assert by_id["cand_01"].error is None
    assert by_id["cand_01"].summary == "Reasonable fit."
    assert sum(a.error == "missing_from_batch" for a in analyses) == 2


def test_jd_and_exit_skip_the_router(make_session, llms):
    s = make_session()
    s.send(BACKEND_JD)
    assert s.state["shortlist"]
    s.send("done")
    assert not s.paused
    assert RouteDecision not in llms.calls


@pytest.mark.parametrize(
    ("text", "has_results", "expected"),
    [
        ("Done.", True, Intent.DONE),
        (BACKEND_JD, False, Intent.NEW_SEARCH),
        (BACKEND_JD, True, None),
        ("hi there", False, None),
    ],
)
def test_quick_intent(text, has_results, expected):
    assert quick_intent(text, has_results) is expected
