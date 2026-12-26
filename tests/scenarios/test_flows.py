"""End-to-end conversation flows, driven turn by turn the way the UI drives the graph."""

from langchain_core.messages import AIMessage

from matcher.matching_agent import FEEDBACK_PROMPT
from matcher.schemas import (
    Decision,
    DeepAnalysisBatch,
    Intent,
    Requirements,
    RequirementsPatch,
    SkillRequirement,
)
from tests.fakes import BACKEND_JD, BACKEND_REQ, FakeIndex, default_batch, tool_call


def test_flow_search_refine_compare_interview_done(make_session, llms):
    """Happy path: the recruiter runs a search, tightens it, digs into two people, then leaves."""
    llms.intents = [Intent.REFINE, Intent.COMPARE, Intent.INTERVIEW]
    llms.handlers[RequirementsPatch] = lambda m: RequirementsPatch(
        add_must_have=[SkillRequirement(skill="aws")]
    )
    s = make_session()

    s.send(BACKEND_JD)
    assert s.paused
    assert s.state["shortlist"][0].candidate_id == "cand_01"

    s.send("AWS is a must-have now")
    assert s.state["requirements_history"][0].summary == "must-have +aws"
    assert "**What changed**" in s.last_ai()

    llms.tool_replies = [
        tool_call("compare_candidates", {"candidate_ids": ["cand_01", "cand_04"]}),
        AIMessage("cand_01 is the stronger pick."),
    ]
    s.send("compare cand_01 and cand_04")
    assert s.last_ai() == "cand_01 is the stronger pick."

    llms.tool_replies = [
        tool_call("generate_interview_questions", {"candidate_id": "cand_04"}),
        AIMessage("Here are the questions."),
    ]
    s.send("interview questions for cand_04")
    tool_msg = llms.calls["tool_model"][-1][-1]
    assert tool_msg.type == "tool"
    assert "Question 0?" in tool_msg.content

    s.send("done")
    assert not s.paused
    assert s.last_ai().startswith("Session closed")
    # Refinement patches the existing requirements instead of re-extracting them.
    assert len(llms.calls[Requirements]) == 1


def test_flow_multi_round_screening_with_borderline_suggestions(make_session, llms):
    """Part C: 12 resumes go through round 1, the top 10 get deep analysis and a decision.
    When the model gives no suggestions, borderline candidates still get concrete ones."""

    def no_tips(messages):
        batch = default_batch(messages)
        stripped = [a.model_copy(update={"improvement_suggestions": []}) for a in batch.analyses]
        return DeepAnalysisBatch(analyses=stripped)

    llms.handlers[DeepAnalysisBatch] = no_tips
    llms.intents = [Intent.NEW_SEARCH]
    s = make_session()
    s.send(BACKEND_JD)

    state = s.state
    assert len(state["candidate_pool"]) == 12
    assert len(state["shortlist"]) == 10
    assert all(c.stage == "round2" for c in state["shortlist"])

    recs = {r.candidate_id: r for r in state["recommendations"]}
    decisions = {r.decision for r in recs.values()}
    assert Decision.HIRE in decisions and Decision.BORDERLINE in decisions

    for rec in recs.values():
        assert rec.rationale
        if rec.decision is Decision.HIRE:
            assert rec.improvement_suggestions == []
        else:
            assert rec.improvement_suggestions
            assert all(t.startswith("Probe or upskill on") for t in rec.improvement_suggestions)

    ranks = {c.candidate_id: c.rank for c in state["shortlist"]}
    worst_hire = max(ranks[c] for c, r in recs.items() if r.decision is Decision.HIRE)
    best_other = min(ranks[c] for c, r in recs.items() if r.decision is not Decision.HIRE)
    assert worst_hire < best_other


def test_flow_degraded_search_still_supports_refinement(make_session, llms, profiles):
    """The vector store is down for the whole session: ranking falls back to skills and
    experience, the user is warned each run, and refinement still works."""
    index = FakeIndex(profiles, error=RuntimeError("chroma down"))
    llms.intents = [Intent.REFINE]
    llms.handlers[RequirementsPatch] = lambda m: RequirementsPatch(min_years_experience=7)
    s = make_session(index=index)

    s.send(BACKEND_JD)
    assert "Semantic search was unavailable" in s.last_ai()
    assert len(s.state["shortlist"]) == 10

    s.send("candidates need at least 7 years")
    assert s.state["requirements"].min_years_experience == 7
    assert "Semantic search was unavailable" in s.last_ai()
    assert len(index.queries) == 2


def test_flow_router_down_uses_keyword_routing(make_session, llms):
    """No router LLM at all (empty intents): keyword routing carries the whole session."""
    llms.handlers[RequirementsPatch] = lambda m: RequirementsPatch(
        add_must_have=[SkillRequirement(skill="docker")]
    )
    s = make_session()

    s.send("hi")
    assert "tool_model" in llms.calls
    assert "shortlist" not in s.state

    s.send(BACKEND_JD)
    assert len(s.state["shortlist"]) == 10

    s.send("make docker a must-have")
    assert "docker" in [r.skill for r in s.state["requirements"].must_have]

    llms.tool_replies = [
        tool_call("compare_candidates", {"candidate_ids": ["cand_01", "cand_02"]}),
        AIMessage("Both are strong."),
    ]
    s.send("compare cand_01 and cand_02")
    assert s.last_ai() == "Both are strong."

    s.send("bye")
    assert not s.paused


def test_flow_recovers_from_bad_input(make_session, llms, settings):
    """Oversized text and a failed extraction both pause for feedback; a good JD afterwards
    runs normally and leaves no stale errors behind."""
    calls = {"n": 0}

    def flaky(_):
        calls["n"] += 1
        if calls["n"] == 1:
            raise ValueError("model returned junk")
        return BACKEND_REQ

    llms.handlers[Requirements] = flaky
    s = make_session()

    out = s.send("x" * (settings.max_jd_chars + 1))
    assert out["__interrupt__"][0].value == {"prompt": FEEDBACK_PROMPT}
    assert "over" in s.last_ai()
    assert calls["n"] == 0

    s.send(BACKEND_JD)
    assert "couldn't extract requirements" in s.last_ai()
    assert "shortlist" not in s.state

    s.send(BACKEND_JD)
    assert len(s.state["shortlist"]) == 10
    assert s.state["errors"] == []
    assert s.state["failed"] is False
