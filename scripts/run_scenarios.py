"""Replay the YAML conversation flows in tests/scenarios against the real graph and LLMs.

    .venv/bin/python scripts/run_scenarios.py                  # every scenario
    .venv/bin/python scripts/run_scenarios.py refine_rerank    # just the named ones
    .venv/bin/python scripts/run_scenarios.py --shortlist 5 --cache   # faster reruns

Needs GOOGLE_API_KEY, GROQ_API_KEY or OPENROUTER_API_KEY in .env and a built index
(scripts/ingest.py).
Expectations are deliberately loose (intents, report present, keywords) because real LLM
output varies between runs. Exit code 1 if any scenario fails.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import yaml
from langchain_core.messages import HumanMessage
from langgraph.types import Command
from pydantic import BaseModel, ConfigDict, Field, model_validator

from matcher.matching_agent import TOOL_CALL_LOG, is_paused
from matcher.schemas import Intent

SCENARIO_DIR = Path(__file__).resolve().parent.parent / "tests" / "scenarios"

log = logging.getLogger("scenarios")


class Expect(BaseModel):
    model_config = ConfigDict(extra="forbid")

    intent: list[Intent] | None = None
    new_report: bool | None = None
    min_shortlist: int | None = None
    ranking_changes: bool | None = None
    must_have_includes: list[str] = Field(default_factory=list)
    reply_contains_any: list[str] = Field(default_factory=list)
    reply_min_chars: int = 0
    ended: bool | None = None
    tools_any: list[str] = Field(default_factory=list)  # at least one of these was called


class Turn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    say: str | None = None
    jd: str | None = None  # file name under data/jds, sent as the message
    expect: Expect = Field(default_factory=Expect)

    @model_validator(mode="after")
    def _one_input(self) -> Turn:
        if (self.say is None) == (self.jd is None):
            raise ValueError("a turn needs exactly one of 'say' or 'jd'")
        return self


class Scenario(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    description: str
    turns: list[Turn] = Field(min_length=1)


def load_scenarios(directory: Path = SCENARIO_DIR) -> list[Scenario]:
    return [
        Scenario.model_validate(yaml.safe_load(p.read_text(encoding="utf-8")))
        for p in sorted(directory.glob("*.yaml"))
    ]


def turn_text(turn: Turn, jds_dir: Path) -> str:
    if turn.say is not None:
        return turn.say
    path = (jds_dir / turn.jd).resolve()
    if not path.is_relative_to(jds_dir.resolve()) or not path.is_file():
        raise FileNotFoundError(f"JD not found: {turn.jd}")
    return path.read_text(encoding="utf-8")


def check(expect: Expect, before: dict[str, Any], after: dict[str, Any], paused: bool) -> list[str]:
    """Compare a turn's resulting state with its expectations; returns failure messages."""
    problems: list[str] = []
    report = after.get("report")
    old_report = before.get("report")
    fresh = report is not None and (
        old_report is None or report.generated_at != old_report.generated_at
    )
    reply = next((m.text for m in reversed(after.get("messages", [])) if m.type == "ai"), "")
    reply = reply if isinstance(reply, str) else str(reply)

    if expect.intent and after.get("intent") not in expect.intent:
        problems.append(f"intent {after.get('intent')} not in {[i.value for i in expect.intent]}")
    if expect.new_report is not None and fresh != expect.new_report:
        problems.append(f"new_report expected {expect.new_report}, got {fresh}")
    if expect.min_shortlist is not None:
        size = len(report.shortlist) if report else 0
        if size < expect.min_shortlist:
            problems.append(f"shortlist has {size}, expected at least {expect.min_shortlist}")
    if expect.ranking_changes is not None:
        has = bool(report and report.ranking_changes) and fresh
        if has != expect.ranking_changes:
            problems.append(f"ranking_changes expected {expect.ranking_changes}, got {has}")
    if expect.must_have_includes:
        req = after.get("requirements")
        have = {s.skill.lower() for s in req.must_have} if req else set()
        missing = [s for s in expect.must_have_includes if s.lower() not in have]
        if missing:
            problems.append(f"must-haves missing {missing}")
    if expect.reply_contains_any and not any(
        k.lower() in reply.lower() for k in expect.reply_contains_any
    ):
        problems.append(f"reply has none of {expect.reply_contains_any}")
    if len(reply) < expect.reply_min_chars:
        problems.append(f"reply is {len(reply)} chars, expected {expect.reply_min_chars}+")
    if expect.ended is not None and (not paused) != expect.ended:
        problems.append(f"ended expected {expect.ended}, got {not paused}")
    return problems


class _ToolCalls(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.INFO)
        self.names: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        if record.msg == TOOL_CALL_LOG:
            self.names.append(str(record.args[0]))


@contextmanager
def recorded_tool_calls() -> Iterator[list[str]]:
    # Tool calls are not kept in the graph state, so read them from the agent's log
    logger = logging.getLogger("matcher.matching_agent")
    handler, level = _ToolCalls(), logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        yield handler.names
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)


def run_scenario(graph, scenario: Scenario, jds_dir: Path) -> list[str]:
    config = {"configurable": {"thread_id": uuid.uuid4().hex}}
    failures: list[str] = []
    for n, turn in enumerate(scenario.turns, 1):
        text = turn_text(turn, jds_dir)
        before = graph.get_state(config).values
        paused = is_paused(graph, config)
        payload = Command(resume=text) if paused else {"messages": [HumanMessage(text)]}
        with recorded_tool_calls() as called:
            graph.invoke(payload, config)
        snap = graph.get_state(config)
        failures += [
            f"turn {n}: {p}"
            for p in check(turn.expect, before, snap.values, is_paused(graph, config))
        ]
        wanted = turn.expect.tools_any
        if wanted and not set(wanted) & set(called):
            failures.append(f"turn {n}: called {called or 'no tools'}, expected one of {wanted}")
    return failures


def build_engine(shortlist: int | None = None, cache: bool = False):
    from matcher.candidate_db import write_candidate_db
    from matcher.config import get_settings
    from matcher.matching_agent import build_graph
    from matcher.mcp_client import CANDIDATE_DB_SERVER, McpClient
    from matcher.profiles import load_profiles
    from matcher.tools.rag import ResumeIndex

    settings = get_settings()
    if shortlist is not None:
        settings = settings.model_copy(update={"shortlist_size": shortlist})
    if cache:
        from matcher.llm_cache import enable_llm_cache

        enable_llm_cache(settings.llm_cache_path)
    profiles = load_profiles(settings.profiles_path)
    if not profiles:
        raise SystemExit("No profiles found. Run: .venv/bin/python scripts/ingest.py")
    write_candidate_db(settings.candidate_db_path, profiles)
    files = McpClient(settings)
    database = McpClient(settings, CANDIDATE_DB_SERVER)
    graph = build_graph(
        profiles=profiles,
        index=ResumeIndex(settings),
        settings=settings,
        files=files,
        database=database,
    )
    return graph, settings, (files, database)


def main(argv: list[str] | None = None) -> int:
    from matcher.logging_setup import configure_logging

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("names", nargs="*", help="scenario names to run (default: all)")
    parser.add_argument(
        "--shortlist",
        type=int,
        choices=range(5, 26),
        metavar="N",
        help="shortlist size for this run, 5-25 (default: SHORTLIST_SIZE)",
    )
    parser.add_argument(
        "--cache",
        action="store_true",
        help="reuse LLM responses from data/llm_cache.sqlite (identical prompts only)",
    )
    args = parser.parse_args(argv)

    graph, settings, (files, database) = build_engine(args.shortlist, args.cache)
    configure_logging(settings.log_level)
    scenarios = [s for s in load_scenarios() if not args.names or s.name in args.names]
    if not scenarios:
        print("No matching scenarios.")
        return 1

    failed = 0
    with files, database:
        for sc in scenarios:
            start = time.perf_counter()
            try:
                problems = run_scenario(graph, sc, settings.jds_dir)
            except Exception as exc:
                log.exception("scenario_crashed name=%s", sc.name)
                problems = [f"crashed: {type(exc).__name__}: {exc}"]
            took = time.perf_counter() - start
            status = "PASS" if not problems else "FAIL"
            print(f"[{status}] {sc.name} ({took:.0f}s) - {sc.description}")
            for p in problems:
                print(f"    - {p}")
            failed += bool(problems)

    print(f"\n{len(scenarios) - failed}/{len(scenarios)} scenarios passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
