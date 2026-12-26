"""Multi-turn behaviour: routing, refinement, the answer tool loop and session end."""

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from matcher.matching_agent import MAX_TOOL_STEPS
from matcher.schemas import Intent, RequirementsPatch, SkillRequirement
from tests.fakes import BACKEND_JD, tool_call


@pytest.fixture
def searched(make_session, llms):
    session = make_session()
    llms.intents = [Intent.NEW_SEARCH]
    session.send(BACKEND_JD)
    return session


def test_refine_reranks_and_explains_changes(searched, llms):
    llms.intents = [Intent.REFINE]
    llms.handlers[RequirementsPatch] = lambda m: RequirementsPatch(
        add_must_have=[SkillRequirement(skill="aws")]
    )
    before = [s.candidate_id for s in searched.state["shortlist"]]

    searched.send("AWS is now a hard requirement")

    state = searched.state
    assert "aws" in [r.skill for r in state["requirements"].must_have]
    assert len(state["requirements_history"]) == 1
    assert state["requirements_history"][0].summary == "must-have +aws"
    assert [s.candidate_id for s in state["previous_shortlist"]] == before
    assert state["report"].ranking_changes
    assert "**What changed**" in searched.last_ai()
    assert searched.paused


def test_second_refinement_increments_version(searched, llms):
    llms.intents = [Intent.REFINE, Intent.REFINE]
    llms.handlers[RequirementsPatch] = lambda m: RequirementsPatch(
        add_must_have=[SkillRequirement(skill="aws")]
    )
    searched.send("AWS is required")
    llms.handlers[RequirementsPatch] = lambda m: RequirementsPatch(min_years_experience=7)
    searched.send("at least 7 years")

    versions = [c.version for c in searched.state["requirements_history"]]
    assert versions == [1, 2]
    assert searched.state["requirements"].min_years_experience == 7


def test_empty_patch_keeps_requirements(searched, llms):
    llms.intents = [Intent.REFINE]
    before = searched.state["requirements"]

    searched.send("make it better somehow")

    assert searched.state["requirements"] == before
    assert searched.state["failed"] is True
    assert "doesn't change the requirements" in searched.last_ai()
    assert searched.paused


def test_patch_llm_error_is_reported(searched, llms):
    llms.intents = [Intent.REFINE]

    def broken(_):
        raise ValueError("bad json")

    llms.handlers[RequirementsPatch] = broken
    searched.send("drop docker")
    assert "couldn't turn that into a change" in searched.last_ai()


def test_new_turn_clears_previous_failure(searched, llms):
    llms.intents = [Intent.REFINE, Intent.CHAT]
    searched.send("make it better")
    assert searched.state["failed"] is True
    searched.send("thanks")
    assert searched.state["failed"] is False
    assert searched.state["errors"] == []


@pytest.mark.parametrize("intent", [Intent.REFINE, Intent.COMPARE, Intent.INTERVIEW])
def test_result_intents_before_search_are_remapped(make_session, llms, intent):
    session = make_session()
    llms.intents = [intent]
    session.send("compare them")  # short, so it becomes chat
    assert session.state["intent"] is Intent.CHAT
    assert "shortlist" not in session.state
    assert "tool_model" in llms.calls


def test_long_text_before_search_starts_a_search(make_session, llms):
    session = make_session()
    llms.intents = [Intent.REFINE]
    session.send(BACKEND_JD)
    assert session.state["intent"] is Intent.NEW_SEARCH
    assert session.state["shortlist"]


@pytest.mark.parametrize("intent", [Intent.COMPARE, Intent.EXPLAIN, Intent.INTERVIEW, Intent.CHAT])
def test_questions_go_to_answer_without_rerunning_search(searched, llms, index, intent):
    queries = len(index.queries)
    llms.intents = [intent]
    llms.tool_replies = [AIMessage("Short answer.")]

    searched.send("tell me about the top two")

    assert searched.last_ai() == "Short answer."
    assert len(index.queries) == queries
    assert {"compare_candidates", "generate_interview_questions", "search_resumes"} <= set(
        llms.bound_tools
    )


def test_answer_runs_compare_tool(searched, llms):
    llms.intents = [Intent.COMPARE]
    llms.tool_replies = [
        tool_call("compare_candidates", {"candidate_ids": ["cand_01", "cand_02"]}),
        AIMessage("Candidate 01 edges it on AWS."),
    ]

    searched.send("compare cand_01 and cand_02")

    second_call = llms.calls["tool_model"][-1]
    tool_msg = second_call[-1]
    assert tool_msg.type == "tool"
    assert llms.chat_reply in tool_msg.content
    assert "cand_02" in tool_msg.content
    assert searched.last_ai() == "Candidate 01 edges it on AWS."


def test_answer_runs_interview_tool(searched, llms):
    llms.intents = [Intent.INTERVIEW]
    llms.tool_replies = [
        tool_call("generate_interview_questions", {"candidate_id": "cand_04"}),
        AIMessage("Here are the questions."),
    ]
    searched.send("interview questions for cand_04")

    tool_msg = llms.calls["tool_model"][-1][-1]
    assert "Candidate 04" in tool_msg.content
    assert "Question 0?" in tool_msg.content


def test_unknown_tool_is_reported_back_to_model(searched, llms):
    llms.intents = [Intent.CHAT]
    llms.tool_replies = [tool_call("delete_everything", {}), AIMessage("Sorry, can't do that.")]
    searched.send("wipe the data")
    assert "Unknown tool delete_everything" in llms.calls["tool_model"][-1][-1].content
    assert searched.last_ai() == "Sorry, can't do that."


def test_tool_loop_is_bounded(searched, llms):
    llms.intents = [Intent.CHAT]
    llms.tool_replies = [
        tool_call("search_resumes", {"query": "python"}, f"t{i}") for i in range(MAX_TOOL_STEPS + 1)
    ]
    searched.send("keep searching")
    assert searched.last_ai() == "I ran out of tool steps."
    assert searched.paused


def test_answer_exception_message(make_session, llms):
    def broken(_tools):
        def run(_):
            raise TimeoutError

        return RunnableLambda(run)

    session = make_session(tool_model=broken)
    llms.intents = [Intent.CHAT]  # the JD itself skips the router
    session.send(BACKEND_JD)
    session.send("who is best?")
    assert session.last_ai() == "Sorry, I couldn't answer that right now. Please try again."
    assert session.paused


def test_history_persists_across_turns(searched, llms):
    llms.intents = [Intent.CHAT, Intent.CHAT]
    searched.send("first question")
    searched.send("second question")

    convo = llms.calls["tool_model"][-1]
    texts = [m.content for m in convo]
    assert texts[0] != "first question"  # system prompt first
    assert "first question" in texts
    assert texts[-1] == "second question"
    assert any("Senior Backend Engineer" in t for t in texts if isinstance(t, str))


def test_done_ends_the_session(searched, llms):
    llms.intents = [Intent.DONE]
    searched.send("done")
    assert not searched.paused
    assert searched.last_ai() == "Session closed. Start a new search any time."


def test_new_search_resets_refinement_history(searched, llms):
    llms.intents = [Intent.REFINE, Intent.NEW_SEARCH]
    llms.handlers[RequirementsPatch] = lambda m: RequirementsPatch(
        add_must_have=[SkillRequirement(skill="aws")]
    )
    searched.send("AWS is required")
    searched.send(BACKEND_JD)

    state = searched.state
    assert state["requirements_history"] == []
    assert state["previous_shortlist"] is None
    assert state["report"].ranking_changes == []
