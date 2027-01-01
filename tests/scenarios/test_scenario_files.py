"""The YAML flows: they parse, point at real JDs, the checker is honest, and (opt-in) they
pass against the real LLMs."""

from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage
from pydantic import ValidationError

from matcher.matching_agent import DATABASE_TOOLS, FILE_TOOLS
from matcher.schemas import Intent, RequirementsPatch, SkillRequirement
from scripts.run_scenarios import (
    Expect,
    Scenario,
    Turn,
    check,
    load_scenarios,
    run_scenario,
    turn_text,
)
from tests.fakes import BACKEND_JD, tool_call

JDS_DIR = Path(__file__).resolve().parents[2] / "data" / "jds"


def test_at_least_five_scenarios_with_unique_names():
    scenarios = load_scenarios()
    assert len(scenarios) >= 5
    assert len({s.name for s in scenarios}) == len(scenarios)


def test_every_referenced_jd_exists():
    for sc in load_scenarios():
        for turn in sc.turns:
            assert turn_text(turn, JDS_DIR).strip()


def test_turn_needs_exactly_one_input():
    with pytest.raises(ValidationError):
        Turn()
    with pytest.raises(ValidationError):
        Turn(say="hi", jd="x.md")


def test_unknown_expectation_keys_are_rejected():
    with pytest.raises(ValidationError):
        Expect.model_validate({"intnet": ["chat"]})


def test_jd_path_cannot_escape_the_jds_dir():
    with pytest.raises(FileNotFoundError):
        turn_text(Turn(jd="../../.env"), JDS_DIR)


def _state(intent=Intent.CHAT, report=None, reply="ok", must=()):
    req = SimpleNamespace(must_have=[SimpleNamespace(skill=s) for s in must])
    return {
        "intent": intent,
        "report": report,
        "requirements": req,
        "messages": [AIMessage(reply)],
    }


def test_check_spots_a_stale_report_and_missing_keywords():
    old = SimpleNamespace(generated_at=1, shortlist=[1, 2], ranking_changes=[])
    expect = Expect(new_report=True, reply_contains_any=["what changed"], min_shortlist=3)
    problems = check(expect, _state(report=old), _state(report=old, reply="nope"), paused=True)
    assert len(problems) == 3


def test_check_passes_a_matching_turn():
    old = SimpleNamespace(generated_at=1, shortlist=[1], ranking_changes=[])
    new = SimpleNamespace(generated_at=2, shortlist=[1, 2, 3], ranking_changes=["moved"])
    expect = Expect(
        intent=[Intent.REFINE],
        new_report=True,
        ranking_changes=True,
        must_have_includes=["AWS"],
        reply_contains_any=["What changed"],
        min_shortlist=3,
    )
    after = _state(Intent.REFINE, new, "**What changed** ...", must=("aws",))
    assert check(expect, _state(report=old), after, paused=True) == []


def test_runner_drives_the_graph_offline(make_session, llms):
    llms.intents = [Intent.REFINE]
    llms.handlers[RequirementsPatch] = lambda m: RequirementsPatch(
        add_must_have=[SkillRequirement(skill="aws")]
    )
    scenario = Scenario(
        name="offline",
        description="fake LLMs",
        turns=[
            Turn(say=BACKEND_JD, expect=Expect(intent=[Intent.NEW_SEARCH], new_report=True)),
            Turn(
                say="AWS is a must-have",
                expect=Expect(new_report=True, must_have_includes=["aws"]),
            ),
            Turn(say="done", expect=Expect(ended=True, new_report=False)),
        ],
    )
    assert run_scenario(make_session().graph, scenario, JDS_DIR) == []


@pytest.mark.parametrize(
    ("expected", "failures"),
    [
        (["search_resumes"], []),
        (["query_candidates"], ["turn 2: called ['search_resumes'], expected one of "]),
    ],
)
def test_runner_checks_which_tools_were_called(make_session, llms, expected, failures):
    llms.intents = [Intent.CHAT]
    llms.tool_replies = [tool_call("search_resumes", {"query": "Kafka"}, "t1"), AIMessage("ok")]
    scenario = Scenario(
        name="tools",
        description="fake LLMs",
        turns=[Turn(say=BACKEND_JD), Turn(say="who?", expect=Expect(tools_any=expected))],
    )
    problems = run_scenario(make_session().graph, scenario, JDS_DIR)
    assert len(problems) == len(failures)
    assert all(p.startswith(f) for p, f in zip(problems, failures, strict=True))


def test_scenarios_expect_tools_the_agent_really_has():
    expected = {t for sc in load_scenarios() for turn in sc.turns for t in turn.expect.tools_any}
    assert expected & set(FILE_TOOLS)
    assert expected & set(DATABASE_TOOLS)
    assert expected <= {*FILE_TOOLS, *DATABASE_TOOLS}


@pytest.mark.integration
@pytest.mark.parametrize("scenario", load_scenarios(), ids=lambda s: s.name)
def test_scenario_against_real_llms(scenario):
    from scripts.run_scenarios import build_engine

    graph, settings, (files, database) = build_engine()
    with files, database:
        assert run_scenario(graph, scenario, settings.jds_dir) == []
