"""The three matching tools: extract_requirements, compare_candidates, generate_interview_questions.

Each one is a plain function (the graph nodes call these directly) plus a thin `@tool`
wrapper for the chat agent. LLMs are injectable so tests never touch the network.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool, ToolException, tool
from pydantic import BaseModel

from matcher import prompts
from matcher.config import Settings, get_settings
from matcher.llm import chat_llm, structured_llm
from matcher.schemas import (
    CandidateProfile,
    CandidateScore,
    DeepAnalysis,
    InterviewQuestions,
    Recommendation,
    Requirements,
)

log = logging.getLogger(__name__)

MIN_COMPARE, MAX_COMPARE = 2, 5

StructuredFactory = Callable[[type[BaseModel]], Runnable]


@dataclass
class MatchContext:
    """What the tools can see of the current matching session."""

    requirements: Requirements | None = None
    shortlist: list[CandidateScore] = field(default_factory=list)
    profiles: Mapping[str, CandidateProfile] = field(default_factory=dict)
    analyses: dict[str, DeepAnalysis] = field(default_factory=dict)
    recommendations: dict[str, Recommendation] = field(default_factory=dict)

    def score_for(self, candidate_id: str) -> CandidateScore:
        for s in self.shortlist:
            if s.candidate_id == candidate_id:
                return s
        valid = ", ".join(s.candidate_id for s in self.shortlist) or "none yet"
        raise ToolException(f"Unknown candidate_id {candidate_id!r}. Shortlisted: {valid}")


def extract_requirements(jd_text: str, llm: Runnable, settings: Settings) -> Requirements:
    jd_text = (jd_text or "").strip()
    if not jd_text:
        raise ToolException("The job description is empty.")
    if len(jd_text) > settings.max_jd_chars:
        raise ToolException(f"The job description is over {settings.max_jd_chars} characters.")
    req = llm.invoke(prompts.extract_requirements_messages(jd_text))
    if not req.must_have and not req.nice_to_have:
        raise ToolException("No skills could be extracted from that job description.")
    log.info("requirements_extracted must=%d nice=%d", len(req.must_have), len(req.nice_to_have))
    return req


def score_table(ctx: MatchContext, scores: list[CandidateScore]) -> str:
    header = ["Rank", "Candidate", "Total", "Must", "Nice", "Exp", "Sim", "Years"]
    header += ["Missing must-haves", "Decision"]
    rows = ["| " + " | ".join(header) + " |", "|---" * len(header) + "|"]
    for s in scores:
        b = s.breakdown
        profile = ctx.profiles.get(s.candidate_id)
        years = f"{profile.total_years_experience:g}" if profile else "?"
        rec = ctx.recommendations.get(s.candidate_id)
        missing = ", ".join(s.missing_must) or "-"
        if s.knockout:
            missing += " (knockout)"
        rows.append(
            f"| {s.rank} | {s.name} ({s.candidate_id}) | {s.total:.2f} | {b.must_have:.2f} "
            f"| {b.nice_to_have:.2f} | {b.experience:.2f} | {b.semantic:.2f} | {years} "
            f"| {missing} | {rec.decision.value if rec else '-'} |"
        )
    return "\n".join(rows)


def compare_candidates(ctx: MatchContext, candidate_ids: list[str], llm: Runnable) -> str:
    ids = list(dict.fromkeys(candidate_ids or []))
    if not MIN_COMPARE <= len(ids) <= MAX_COMPARE:
        raise ToolException(f"Compare between {MIN_COMPARE} and {MAX_COMPARE} distinct candidates.")
    if ctx.requirements is None:
        raise ToolException("No requirements yet; extract them from a job description first.")
    scores = sorted((ctx.score_for(cid) for cid in ids), key=lambda s: s.rank)
    table = score_table(ctx, scores)

    candidates = [
        prompts.describe_candidate(profile, ctx.analyses.get(s.candidate_id))
        for s in scores
        if (profile := ctx.profiles.get(s.candidate_id))
    ]
    try:
        narrative = llm.invoke(prompts.compare_messages(ctx.requirements, table, candidates))
        narrative = getattr(narrative, "content", narrative)
    except Exception as exc:
        # The table is deterministic and still useful on its own.
        log.warning("compare_narrative_failed error=%s", type(exc).__name__)
        narrative = "_Narrative unavailable (LLM error); the table above is authoritative._"
    log.info("candidates_compared n=%d", len(scores))
    return f"{table}\n\n{narrative}"


def interview_questions(ctx: MatchContext, candidate_id: str, llm: Runnable) -> InterviewQuestions:
    if ctx.requirements is None:
        raise ToolException("No requirements yet; extract them from a job description first.")
    score = ctx.score_for(candidate_id)
    profile = ctx.profiles.get(candidate_id)
    if profile is None:
        raise ToolException(f"No profile loaded for {candidate_id!r}.")
    result = llm.invoke(
        prompts.interview_messages(ctx.requirements, score, profile, ctx.analyses.get(candidate_id))
    )
    log.info("interview_questions candidate=%s n=%d", candidate_id, len(result.questions))
    return result


def format_questions(name: str, qs: InterviewQuestions) -> str:
    lines = [f"Interview questions for {name}:"]
    for i, q in enumerate(qs.questions, 1):
        why = f" — {q.rationale}" if q.rationale else ""
        lines.append(f"{i}. {q.question}\n   _Targets: {q.targets}{why}_")
    return "\n".join(lines)


def make_matching_tools(
    context: Callable[[], MatchContext],
    *,
    chat: Runnable | None = None,
    structured: StructuredFactory | None = None,
    settings: Settings | None = None,
) -> list[BaseTool]:
    """`context` is called on every tool use so the tools always see the latest state."""
    settings = settings or get_settings()

    def _structured(schema: type[BaseModel]) -> Runnable:
        return structured(schema) if structured else structured_llm(schema, settings)

    def _chat() -> Runnable:
        return chat or chat_llm(settings)

    @tool("extract_requirements")
    def extract_requirements_tool(jd: str) -> str:
        """Extract structured hiring requirements (must-have / nice-to-have skills, years,
        seniority, location) from a job description or a short role query. Returns JSON."""
        req = extract_requirements(jd, _structured(Requirements), settings)
        return req.model_dump_json(exclude_none=True)

    @tool("compare_candidates")
    def compare_candidates_tool(candidate_ids: list[str]) -> str:
        """Compare 2-5 shortlisted candidates side by side: score table plus a short
        narrative of strengths and trade-offs. Use candidate_id values from the shortlist."""
        return compare_candidates(context(), candidate_ids, _chat())

    @tool("generate_interview_questions")
    def generate_interview_questions_tool(candidate_id: str) -> str:
        """Generate targeted interview questions for one shortlisted candidate, focused on
        their gaps and unverified claims."""
        ctx = context()
        qs = interview_questions(ctx, candidate_id, _structured(InterviewQuestions))
        return format_questions(ctx.score_for(candidate_id).name, qs)

    tools = [extract_requirements_tool, compare_candidates_tool, generate_interview_questions_tool]
    for t in tools:
        t.handle_tool_error = True
    return tools
