"""The LangGraph matching agent.

START -> route_intent -> (new search) parse_jd -> extract -> search -> rank
-> deep_analysis (one call per batch of candidates, in parallel) -> decide -> report
-> human_feedback -> route_intent ... -> END

A refinement goes route_intent -> update_requirements -> search, so the shortlist is rebuilt
and the report explains how the ranking moved. Questions about the shortlist go to `answer`,
a small tool-calling loop. Every turn ends in `human_feedback`, which pauses on interrupt().
"""

from __future__ import annotations

import functools
import inspect
import logging
import time
from collections.abc import Callable, Sequence
from typing import Annotated, Any, TypedDict

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    BaseMessage,
    HumanMessage,
    ToolMessage,
)
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Send, interrupt

from matcher import prompts, schemas
from matcher.config import Settings, get_settings
from matcher.llm import chat_llm, structured_llm, tool_llm
from matcher.mcp_client import McpClient, McpClientError
from matcher.schemas import (
    CandidateProfile,
    CandidateScore,
    Decision,
    DeepAnalysis,
    DeepAnalysisBatch,
    Intent,
    MatchReport,
    RankChange,
    Recommendation,
    Requirements,
    RequirementsChange,
    RequirementsPatch,
    RouteDecision,
)
from matcher.scoring import decide, describe_change, diff_rankings, rank_scores, rescore, screen
from matcher.tools.matching_tools import (
    MatchContext,
    extract_requirements,
    make_matching_tools,
    score_table,
)
from matcher.tools.rag import ResumeIndex, make_rag_tools

log = logging.getLogger(__name__)

StructuredFactory = Callable[[type], Runnable]
ToolLLMFactory = Callable[[Sequence[BaseTool]], Runnable]

MAX_TOOL_STEPS = 4
# Not watch_directory or batch_process: a chat turn should not block or read in bulk.
FILE_TOOLS = ("list_resumes", "read_resume", "search_files", "write_report")
FEEDBACK_PROMPT = "Refine the search, compare candidates, ask for interview questions, or say done."


def _merge_analyses(
    left: list[DeepAnalysis] | None, right: list[DeepAnalysis] | None
) -> list[DeepAnalysis]:
    # None is a reset signal so a new search doesn't inherit the last round's analyses.
    if right is None:
        return []
    return (left or []) + right


class MatchState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    intent: Intent
    jd_text: str
    requirements: Requirements
    requirements_history: list[RequirementsChange]
    candidate_pool: list[CandidateScore]
    shortlist: list[CandidateScore]
    previous_shortlist: list[CandidateScore] | None
    deep_analyses: Annotated[list[DeepAnalysis], _merge_analyses]
    recommendations: list[Recommendation]
    report: MatchReport
    errors: list[str]
    failed: bool


class AnalysisTask(TypedDict):
    requirements: Requirements
    profiles: list[CandidateProfile]


def make_checkpointer() -> InMemorySaver:
    """In-memory checkpoints that only deserialize our own schema classes (plus LangGraph's
    built-in safe types such as messages)."""
    allowed = [
        (schemas.__name__, name)
        for name, obj in vars(schemas).items()
        if inspect.isclass(obj) and obj.__module__ == schemas.__name__
    ]
    return InMemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=allowed))


def _timed(name: str):
    def wrap(fn):
        @functools.wraps(fn)
        def inner(state):
            start = time.perf_counter()
            log.info("node_start node=%s", name)
            try:
                return fn(state)
            finally:
                log.info("node_end node=%s ms=%d", name, (time.perf_counter() - start) * 1000)

        return inner

    return wrap


def last_human_text(messages: Sequence[BaseMessage]) -> str:
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            return m.text
    return ""


_REFINE_WORDS = (
    "must",
    "add ",
    "remove",
    "drop ",
    "years",
    "prefer",
    "weight",
    "require",
    "instead",
    "only ",
    "without",
)
_DONE_WORDS = {"done", "quit", "exit", "stop", "bye", "thanks, done", "that's all", "finish"}


def heuristic_intent(text: str, has_results: bool) -> Intent:
    """Keyword fallback for when the router LLM is unavailable."""
    t = text.strip().lower()
    if t.rstrip(".!") in _DONE_WORDS:
        return Intent.DONE
    if len(t) > 300:
        return Intent.NEW_SEARCH
    if not has_results:
        return Intent.NEW_SEARCH if len(t) >= 40 else Intent.CHAT
    if "compare" in t or " vs " in t:
        return Intent.COMPARE
    if "interview" in t or "questions" in t:
        return Intent.INTERVIEW
    if t.startswith(("why", "explain")) or "why " in t:
        return Intent.EXPLAIN
    if any(w in t for w in _REFINE_WORDS):
        return Intent.REFINE
    return Intent.CHAT


def quick_intent(text: str, has_results: bool) -> Intent | None:
    """Intents obvious enough to skip the router call: an exit word, or a long first message,
    which can only be a job description."""
    t = text.strip().lower()
    if t.rstrip(".!") in _DONE_WORDS:
        return Intent.DONE
    if not has_results and len(t) >= 40:
        return Intent.NEW_SEARCH
    return None


def search_query(req: Requirements) -> str:
    skills = [r.skill for r in req.must_have] + [r.skill for r in req.nice_to_have]
    return f"{req.title}. Skills: {', '.join(skills)}"[:500]


def describe_patch(patch: RequirementsPatch) -> str:
    parts = []
    if patch.add_must_have:
        parts.append("must-have +" + ", ".join(r.skill for r in patch.add_must_have))
    if patch.add_nice_to_have:
        parts.append("nice-to-have +" + ", ".join(r.skill for r in patch.add_nice_to_have))
    if patch.remove:
        parts.append("removed " + ", ".join(patch.remove))
    if patch.reweight:
        parts.append("reweighted " + ", ".join(f"{k}={v:g}" for k, v in patch.reweight.items()))
    if patch.min_years_experience is not None:
        parts.append(f"min years {patch.min_years_experience:g}")
    if patch.seniority:
        parts.append(f"seniority {patch.seniority.value}")
    if patch.location:
        parts.append(f"location {patch.location}")
    return ("; ".join(parts) or "no change")[:300]


def fallback_rationale(rec: Recommendation, score: CandidateScore) -> tuple[str, list[str]]:
    """Facts-only rationale and tips, built from the scores without an LLM."""
    met = len(score.matched_must)
    total_must = met + len(score.missing_must)
    text = (
        f"{rec.decision.value}: score {score.total:.2f}, {met}/{total_must} must-haves met"
        + (f"; missing {', '.join(score.missing_must)}" if score.missing_must else "")
        + "."
    )
    tips = []
    if rec.decision is not Decision.HIRE:
        tips = [f"Probe or upskill on {s}" for s in (score.missing_must + score.missing_nice)[:3]]
    return text, tips


def summarize(report: MatchReport, changes: list[RankChange], errors: list[str]) -> str:
    recs = {r.candidate_id: r for r in report.recommendations}
    lines = [f"**{report.requirements.title}**: top {len(report.shortlist)} candidates"]
    for s in report.shortlist:
        rec = recs.get(s.candidate_id)
        decision = f" - {rec.decision.value}" if rec else ""
        lines.append(f"{s.rank}. {s.name} ({s.total:.2f}){decision}")
    if changes:
        lines.append("\n**What changed**")
        lines += [f"- {describe_change(c)}" for c in changes]
    if errors:
        lines.append("\n**Warnings**")
        lines += [f"- {e}" for e in errors]
    return "\n".join(lines)


def _file_tools(files: McpClient | None) -> list[BaseTool]:
    if files is None:
        return []
    try:
        return files.tools(FILE_TOOLS)
    except McpClientError as exc:
        # The other tools still work, so answer without files instead of failing the turn.
        log.warning("event=mcp_tools_unavailable error=%s", type(exc).__name__)
        return []


def build_graph(
    *,
    profiles: dict[str, CandidateProfile],
    index: ResumeIndex,
    settings: Settings | None = None,
    chat: Runnable | None = None,
    structured: StructuredFactory | None = None,
    tool_model: ToolLLMFactory | None = None,
    files: McpClient | None = None,
    checkpointer: Any = None,
):
    """Wire up the graph. LLMs, index and MCP client are injected so tests can pass fakes."""
    settings = settings or get_settings()

    def _structured(schema: type) -> Runnable:
        return structured(schema) if structured else structured_llm(schema, settings)

    def _chat() -> Runnable:
        return chat or chat_llm(settings)

    def _tool_model(tools: Sequence[BaseTool]) -> Runnable:
        return tool_model(tools) if tool_model else tool_llm(tools, settings)

    def _context(state: MatchState) -> MatchContext:
        return MatchContext(
            requirements=state.get("requirements"),
            shortlist=state.get("shortlist", []),
            profiles=profiles,
            analyses={a.candidate_id: a for a in state.get("deep_analyses", [])},
            recommendations={r.candidate_id: r for r in state.get("recommendations", [])},
        )

    def _fail(state: MatchState, message: str) -> dict:
        return {
            "failed": True,
            "errors": [*state.get("errors", []), message],
            "messages": [AIMessage(message)],
        }

    @_timed("route_intent")
    def route_intent(state: MatchState) -> dict:
        text = last_human_text(state.get("messages", []))
        has_results = bool(state.get("shortlist"))
        quick = quick_intent(text, has_results)
        if quick is not None:
            log.info("routed intent=%s shortcut=true", quick.value)
            return {"intent": quick, "errors": [], "failed": False}
        try:
            decision = _structured(RouteDecision).invoke(prompts.router_messages(text, has_results))
            intent = decision.intent
        except Exception as exc:
            log.warning("router_fallback error=%s", type(exc).__name__)
            intent = heuristic_intent(text, has_results)

        needs_results = {Intent.REFINE, Intent.COMPARE, Intent.EXPLAIN, Intent.INTERVIEW}
        if intent in needs_results and not state.get("requirements"):
            intent = Intent.NEW_SEARCH if len(text.strip()) >= 40 else Intent.CHAT
        log.info("routed intent=%s", intent.value)
        return {"intent": intent, "errors": [], "failed": False}

    @_timed("parse_jd")
    def parse_jd(state: MatchState) -> dict:
        text = last_human_text(state.get("messages", [])).strip()
        if not text:
            return _fail(state, "Please paste a job description or describe the role.")
        if len(text) > settings.max_jd_chars:
            return _fail(state, f"That job description is over {settings.max_jd_chars} characters.")
        return {"jd_text": text, "previous_shortlist": None, "requirements_history": []}

    @_timed("extract")
    def extract(state: MatchState) -> dict:
        try:
            req = extract_requirements(state["jd_text"], _structured(Requirements), settings)
        except Exception as exc:
            log.warning("extract_failed error=%s", type(exc).__name__)
            return _fail(state, f"I couldn't extract requirements from that: {exc}")
        return {"requirements": req}

    @_timed("update_requirements")
    def update_requirements(state: MatchState) -> dict:
        req = state["requirements"]
        text = last_human_text(state.get("messages", []))
        try:
            patch = _structured(RequirementsPatch).invoke(prompts.patch_messages(req, text))
            new_req = patch.apply(req)
        except Exception as exc:
            log.warning("patch_failed error=%s", type(exc).__name__)
            return _fail(state, "I couldn't turn that into a change to the requirements.")
        if patch.is_empty() or new_req == req:
            return _fail(state, "That request doesn't change the requirements, so I kept them.")

        history = state.get("requirements_history", [])
        change = RequirementsChange(
            version=len(history) + 1, patch=patch, summary=describe_patch(patch)
        )
        log.info("requirements_patched version=%d", change.version)
        return {
            "requirements": new_req,
            "requirements_history": [*history, change],
            "previous_shortlist": state.get("shortlist", []),
        }

    @_timed("search")
    def search(state: MatchState) -> dict:
        req = state["requirements"]
        errors = list(state.get("errors", []))
        similarities: dict[str, float] = {}
        try:
            k = min(settings.search_max_results, max(len(profiles), 1))
            matches = index.search(search_query(req), k)
            similarities = {m.candidate_id: m.semantic_similarity for m in matches}
        except Exception as exc:
            # Keyword scoring still works without the vector index.
            log.warning("search_failed error=%s", type(exc).__name__)
            errors.append("Semantic search was unavailable; ranked on skills and experience only.")
        pool = screen(profiles, req, similarities, settings)
        log.info("screened candidates=%d semantic_hits=%d", len(pool), len(similarities))
        return {"candidate_pool": pool, "errors": errors}

    @_timed("rank")
    def rank(state: MatchState) -> dict:
        pool = state.get("candidate_pool", [])
        shortlist = pool[: settings.shortlist_size]
        return {"shortlist": shortlist, "deep_analyses": None}

    def fan_out(state: MatchState):
        req = state["requirements"]
        batch = [
            profiles[s.candidate_id]
            for s in state.get("shortlist", [])
            if s.candidate_id in profiles
        ]
        size = settings.analysis_batch_size
        tasks = [
            Send("deep_analysis", {"requirements": req, "profiles": batch[i : i + size]})
            for i in range(0, len(batch), size)
        ]
        return tasks or "decide"

    @_timed("deep_analysis")
    def deep_analysis(task: AnalysisTask) -> dict:
        ids = [p.candidate_id for p in task["profiles"]]
        try:
            result = _structured(DeepAnalysisBatch).invoke(
                prompts.deep_analysis_messages(task["requirements"], task["profiles"])
            )
            # The model may skip, repeat or invent ids; keep one analysis per requested id.
            by_id: dict[str, DeepAnalysis] = {}
            for a in result.analyses:
                if a.candidate_id in ids and a.candidate_id not in by_id:
                    by_id[a.candidate_id] = a.model_copy(update={"error": None})
        except Exception as exc:
            log.warning("deep_analysis_failed batch=%d error=%s", len(ids), type(exc).__name__)
            by_id = {}
            missing_reason = type(exc).__name__
        else:
            missing_reason = "missing_from_batch"
        analyses = [
            by_id.get(cid) or DeepAnalysis(candidate_id=cid, error=missing_reason) for cid in ids
        ]
        log.info("deep_analysis batch=%d analysed=%d", len(ids), len(by_id))
        return {"deep_analyses": analyses}

    @_timed("decide")
    def decide_node(state: MatchState) -> dict:
        req = state["requirements"]
        analyses = {a.candidate_id: a for a in state.get("deep_analyses", [])}
        errors = list(state.get("errors", []))
        failed = sorted(cid for cid, a in analyses.items() if a.error)
        if failed:
            errors.append(
                f"Deep analysis failed for {', '.join(failed)}; kept their Round 1 scores."
            )

        rescored = rank_scores(
            rescore(s, analyses[s.candidate_id], req, settings) if s.candidate_id in analyses else s
            for s in state.get("shortlist", [])
        )
        final = []
        for s in rescored:
            rec = decide(s, analyses.get(s.candidate_id), req, settings)
            text, tips = fallback_rationale(rec, s)
            analysis = analyses.get(s.candidate_id)
            if analysis and not analysis.error:
                if analysis.summary:
                    text = f"{text} {analysis.summary}"
                tips = analysis.improvement_suggestions or tips
            if rec.decision is Decision.HIRE:
                tips = []
            final.append(
                rec.model_copy(update={"rationale": text[:1000], "improvement_suggestions": tips})
            )
        return {"shortlist": rescored, "recommendations": final, "errors": errors}

    @_timed("report")
    def report(state: MatchState) -> dict:
        shortlist = state.get("shortlist", [])
        previous = state.get("previous_shortlist")
        changes = diff_rankings(previous, shortlist) if previous is not None else []
        errors = state.get("errors", [])
        rep = MatchReport(
            requirements=state["requirements"],
            shortlist=shortlist,
            recommendations=state.get("recommendations", []),
            ranking_changes=changes,
        )
        text = summarize(rep, changes, errors) if shortlist else "No candidates matched."
        rep = rep.model_copy(update={"summary": text[:2000]})
        return {"report": rep, "messages": [AIMessage(text)]}

    @_timed("answer")
    def answer(state: MatchState) -> dict:
        ctx = _context(state)
        tools = make_matching_tools(
            lambda: ctx, chat=chat, structured=structured, settings=settings
        ) + make_rag_tools(index)
        tools += _file_tools(files)
        by_name = {t.name: t for t in tools}
        model = _tool_model(tools)

        history = [
            m
            for m in state.get("messages", [])
            if isinstance(m, HumanMessage) or (isinstance(m, AIMessage) and not m.tool_calls)
        ][-10:]
        table = score_table(ctx, ctx.shortlist) if ctx.shortlist else "(empty)"
        convo: list[BaseMessage] = [prompts.agent_system_message(ctx.requirements, table), *history]

        try:
            for _ in range(MAX_TOOL_STEPS):
                reply = model.invoke(convo)
                if not reply.tool_calls:
                    return {"messages": [AIMessage(reply.text)]}
                convo.append(reply)
                for call in reply.tool_calls:
                    t = by_name.get(call["name"])
                    log.info("tool_call tool=%s", call["name"])
                    output = t.invoke(call["args"]) if t else f"Unknown tool {call['name']}."
                    convo.append(ToolMessage(str(output), tool_call_id=call["id"]))
            reply = model.invoke(convo)
            content = reply.text if not reply.tool_calls else "I ran out of tool steps."
        except Exception as exc:
            log.warning("answer_failed error=%s", type(exc).__name__)
            content = "Sorry, I couldn't answer that right now. Please try again."
        return {"messages": [AIMessage(content)]}

    @_timed("human_feedback")
    def human_feedback(state: MatchState) -> dict:
        reply = interrupt({"prompt": FEEDBACK_PROMPT})
        return {"messages": [HumanMessage(str(reply))]}

    @_timed("goodbye")
    def goodbye(state: MatchState) -> dict:
        return {"messages": [AIMessage("Session closed. Start a new search any time.")]}

    def after_route(state: MatchState) -> str:
        return {
            Intent.NEW_SEARCH: "parse_jd",
            Intent.REFINE: "update_requirements",
            Intent.DONE: "goodbye",
        }.get(state["intent"], "answer")

    def ok_or_feedback(next_node: str) -> Callable[[MatchState], str]:
        return lambda state: "human_feedback" if state.get("failed") else next_node

    g = StateGraph(MatchState)
    g.add_node("route_intent", route_intent)
    g.add_node("parse_jd", parse_jd)
    g.add_node("extract", extract)
    g.add_node("update_requirements", update_requirements)
    g.add_node("search", search)
    g.add_node("rank", rank)
    g.add_node("deep_analysis", deep_analysis)
    g.add_node("decide", decide_node)
    g.add_node("report", report)
    g.add_node("answer", answer)
    g.add_node("human_feedback", human_feedback)
    g.add_node("goodbye", goodbye)

    g.add_edge(START, "route_intent")
    g.add_conditional_edges(
        "route_intent", after_route, ["parse_jd", "update_requirements", "answer", "goodbye"]
    )
    g.add_conditional_edges("parse_jd", ok_or_feedback("extract"), ["extract", "human_feedback"])
    g.add_conditional_edges("extract", ok_or_feedback("search"), ["search", "human_feedback"])
    g.add_conditional_edges(
        "update_requirements", ok_or_feedback("search"), ["search", "human_feedback"]
    )
    g.add_edge("search", "rank")
    g.add_conditional_edges("rank", fan_out, ["deep_analysis", "decide"])
    g.add_edge("deep_analysis", "decide")
    g.add_edge("decide", "report")
    g.add_edge("report", "human_feedback")
    g.add_edge("answer", "human_feedback")
    g.add_edge("human_feedback", "route_intent")
    g.add_edge("goodbye", END)

    return g.compile(checkpointer=checkpointer if checkpointer is not None else make_checkpointer())
