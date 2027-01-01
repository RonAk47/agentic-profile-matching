"""Streamlit chat UI. Run with `streamlit run matcher/app.py`."""

from __future__ import annotations

import logging
import time
import uuid
from typing import Any, NamedTuple

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

from matcher.candidate_db import write_candidate_db
from matcher.checkpoints import (
    delete_conversation,
    open_checkpointer,
    parse_thread_id,
    purge_expired,
)
from matcher.config import get_settings
from matcher.drift import check_at_startup
from matcher.llm import LLMConfigError
from matcher.llm_monitor import STATS
from matcher.logging_setup import configure_logging
from matcher.matching_agent import build_graph, is_paused
from matcher.mcp_client import CANDIDATE_DB_SERVER, McpClient, McpClientError
from matcher.profiles import load_profiles
from matcher.refresh import ProfileStore, RefreshError, ResumeRefresher, ResumeWatcher
from matcher.schemas import DeepAnalysis, MatchReport, RankChange, Recommendation
from matcher.tools.rag import ResumeIndex

log = logging.getLogger(__name__)

NODE_LABELS = {
    "route_intent": "Understanding your request",
    "parse_jd": "Reading the job description",
    "extract": "Extracting requirements",
    "update_requirements": "Applying your refinement",
    "search": "Round 1: searching all resumes",
    "rank": "Round 1: scoring and shortlisting",
    "deep_analysis": "Round 2: deep analysis",
    "decide": "Round 3: hire / no-hire decisions",
    "report": "Writing the report",
    "answer": "Answering",
    "human_feedback": "Waiting for you",
    "goodbye": "Closing the session",
}
DECISION_ICONS = {"HIRE": "🟢", "BORDERLINE": "🟡", "NO_HIRE": "🔴"}
MAX_ECHO_CHARS = 800


def graph_input(paused: bool, text: str) -> Any:
    """Resume a paused thread, or start a new turn on an idle one."""
    return Command(resume=text) if paused else {"messages": [HumanMessage(text)]}


def movement_label(change: RankChange) -> str:
    if change.movement == "new":
        return f"new at #{change.new_rank}"
    if change.movement == "dropped":
        return f"dropped (was #{change.old_rank})"
    if change.movement == "same":
        return f"#{change.new_rank} (no change)"
    arrow = "↑" if change.movement == "up" else "↓"
    return f"{arrow} #{change.old_rank} → #{change.new_rank} ({change.total_delta:+.2f})"


def shortlist_rows(report: MatchReport) -> list[dict[str, Any]]:
    recs = {r.candidate_id: r for r in report.recommendations}
    moves = {c.candidate_id: movement_label(c) for c in report.ranking_changes}
    rows = []
    for s in report.shortlist:
        rec = recs.get(s.candidate_id)
        rows.append(
            {
                "Rank": s.rank,
                "Candidate": s.name,
                "Score": round(s.total, 3),
                "Must-have": round(s.breakdown.must_have, 2),
                "Experience": round(s.breakdown.experience, 2),
                "Decision": rec.decision.value if rec else "-",
                "Confidence": round(rec.confidence, 2) if rec else None,
                "Change": moves.get(s.candidate_id, ""),
            }
        )
    return rows


def short_echo(text: str) -> str:
    return text if len(text) <= MAX_ECHO_CHARS else text[:MAX_ECHO_CHARS] + " …"


def provider_rows(snapshot: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "Provider": p["provider"],
            "Calls": p["calls"],
            "Cached": p["cached"],
            "Failures": ", ".join(f"{k} {n}" for k, n in sorted(p["failure_kinds"].items())) or "0",
            "Fallbacks": p["fallbacks"],
            "p50 ms": p["p50_ms"],
            "p95 ms": p["p95_ms"],
        }
        for p in snapshot
    ]


class Engine(NamedTuple):
    graph: Any
    refresher: ResumeRefresher


@st.cache_resource(show_spinner="Loading resumes and index…")
def load_engine():
    settings = get_settings()
    configure_logging(settings.log_level)
    profiles = load_profiles(settings.profiles_path)
    if not profiles:
        return None
    check_at_startup(settings)
    store = ProfileStore(profiles)
    index = ResumeIndex(settings)
    write_candidate_db(settings.candidate_db_path, profiles)
    files = McpClient(settings)
    refresher = ResumeRefresher(settings, files, index, store)
    graph = build_graph(
        profiles=store,
        index=index,
        settings=settings,
        files=files,
        database=McpClient(settings, CANDIDATE_DB_SERVER),
        checkpointer=open_checkpointer(settings),
    )
    # Started last: Streamlit retries a failed load, and each try would leave a thread behind.
    if settings.auto_refresh:
        # Its own connection, so a long wait never holds up the agent's calls.
        ResumeWatcher(McpClient(settings), refresher).start()
    return Engine(graph, refresher)


def refresh_resumes(refresher: ResumeRefresher) -> None:
    try:
        with st.spinner("Checking the resume folder…"):
            result = refresher.refresh()
    except (McpClientError, RefreshError) as exc:
        log.warning("event=manual_refresh_failed error=%s", type(exc).__name__)
        st.error("Could not refresh the resumes. The current candidates are unchanged.")
        return
    st.success(
        f"{result.total} candidates: {result.added} new, {result.changed} updated, "
        f"{result.removed} removed, {result.failed} unreadable."
    )


def render_candidate(score, rec: Recommendation | None, analysis: DeepAnalysis | None) -> None:
    icon = DECISION_ICONS.get(rec.decision.value, "") if rec else ""
    label = f"#{score.rank} {score.name}  ·  {score.total:.2f}  {icon}"
    with st.expander(label):
        if rec:
            st.markdown(f"**{rec.decision.value}** (confidence {rec.confidence:.2f})")
            if rec.rationale:
                st.write(rec.rationale)
            if rec.improvement_suggestions:
                st.markdown("**What would make this a hire**")
                st.markdown("\n".join(f"- {t}" for t in rec.improvement_suggestions))
        b = score.breakdown
        st.caption(
            f"must-have {b.must_have:.2f} · nice-to-have {b.nice_to_have:.2f} · "
            f"experience {b.experience:.2f} · semantic {b.semantic:.2f} · {score.stage}"
        )
        left, right = st.columns(2)
        left.markdown("**Matched**: " + (", ".join(score.matched_must + score.matched_nice) or "-"))
        right.markdown(
            "**Missing**: " + (", ".join(score.missing_must + score.missing_nice) or "-")
        )
        if analysis and not analysis.error:
            if analysis.strengths:
                left.markdown("**Strengths**\n" + "\n".join(f"- {s}" for s in analysis.strengths))
            if analysis.gaps:
                right.markdown("**Gaps**\n" + "\n".join(f"- {g}" for g in analysis.gaps))
        if score.reasoning:
            st.caption(score.reasoning)


def render_report(values: dict) -> None:
    report: MatchReport | None = values.get("report")
    if not report:
        return
    st.subheader(report.requirements.title)
    req = report.requirements
    st.caption(
        "Must: "
        + (", ".join(r.skill for r in req.must_have) or "-")
        + "  ·  Nice: "
        + (", ".join(r.skill for r in req.nice_to_have) or "-")
        + f"  ·  Min years: {req.min_years_experience:g}"
    )
    st.dataframe(shortlist_rows(report), hide_index=True)
    recs = {r.candidate_id: r for r in report.recommendations}
    analyses = {a.candidate_id: a for a in values.get("deep_analyses") or []}
    for s in report.shortlist:
        render_candidate(s, recs.get(s.candidate_id), analyses.get(s.candidate_id))


def run_turn(graph, config: dict, text: str) -> None:
    paused = is_paused(graph, config)
    trace: list[str] = []
    with st.status("Working…", expanded=True) as status:
        started = last = time.perf_counter()
        batches = 0
        try:
            for update in graph.stream(graph_input(paused, text), config, stream_mode="updates"):
                for node, delta in update.items():
                    if node == "__interrupt__":
                        continue
                    now = time.perf_counter()
                    label = NODE_LABELS.get(node, node)
                    if node == "deep_analysis":
                        batches += 1
                        done = len((delta or {}).get("deep_analyses") or [])
                        label = f"{label}, batch {batches} ({done} candidates)"
                    line = f"{label} ({now - last:.1f}s)"
                    trace.append(line)
                    status.write(line)
                    last = now
        except LLMConfigError:
            status.update(label="No LLM available", state="error")
            st.error(
                "No LLM is configured. Set GOOGLE_API_KEY, GROQ_API_KEY or "
                "OPENROUTER_API_KEY in .env."
            )
            return
        except Exception as exc:
            log.exception("turn_failed error=%s", type(exc).__name__)
            status.update(label="Something went wrong", state="error")
            st.error("The request failed. Check the logs and try again.")
            return
        status.update(
            label=f"Done in {time.perf_counter() - started:.1f}s", state="complete", expanded=False
        )
    st.session_state.traces.append(trace)


def ensure_thread(graph) -> str:
    # The id lives in the URL, so a page reload or app restart reopens the same conversation.
    if "thread_id" not in st.session_state:
        known = parse_thread_id(st.query_params.get("thread"))
        if known is None:
            purge_expired(graph.checkpointer, get_settings().checkpoint_retention_days)
        st.session_state.thread_id = known or str(uuid.uuid4())
        st.session_state.traces = []
    st.query_params["thread"] = st.session_state.thread_id
    return st.session_state.thread_id


def reset_session() -> None:
    st.session_state.clear()
    st.query_params.clear()
    st.rerun()


def main() -> None:
    st.set_page_config(page_title="Profile Matcher", page_icon="🧭", layout="wide")
    st.title("Agentic Profile Matcher")

    engine = load_engine()
    if engine is None:
        st.error("No candidate profiles found. Run `python scripts/ingest.py` first.")
        st.stop()

    graph = engine.graph
    thread_id = ensure_thread(graph)
    config = {"configurable": {"thread_id": thread_id}}

    settings = get_settings()
    with st.sidebar:
        st.header("Session")
        if st.button("New session", width="stretch"):
            reset_session()
        if st.button(
            "Delete this conversation",
            width="stretch",
            help="Permanently removes the saved messages and results of this conversation.",
        ):
            delete_conversation(graph.checkpointer, thread_id)
            reset_session()
        st.caption(
            "The page link reopens this conversation, so share it only with people who may see it."
        )
        jds = sorted(settings.jds_dir.glob("*.md"))
        choice = st.selectbox("Sample job description", ["-"] + [p.name for p in jds])
        send_sample = st.button("Screen candidates for this JD", disabled=choice == "-")
        if st.button("Check for new resumes", width="stretch"):
            refresh_resumes(engine.refresher)
        st.divider()
        st.caption(
            "Try: *make AWS a must-have*, *compare the top 3*, "
            "*why is #1 above #2?*, *interview questions for the top candidate*, *done*."
        )
        if st.session_state.traces:
            with st.expander("Last run trace"):
                st.markdown("\n".join(f"- {t}" for t in st.session_state.traces[-1]))

    prompt = st.chat_input("Paste a job description or ask a question")
    if send_sample and choice != "-":
        prompt = (settings.jds_dir / choice).read_text(encoding="utf-8")
    if prompt:
        run_turn(graph, config, prompt.strip())

    values = graph.get_state(config).values
    chat_col, report_col = st.columns([2, 3])
    with chat_col:
        for msg in values.get("messages", []):
            if isinstance(msg, HumanMessage):
                st.chat_message("user").markdown(short_echo(msg.text))
            elif isinstance(msg, AIMessage) and msg.text:
                st.chat_message("assistant").markdown(msg.text)
    with report_col:
        render_report(values)
        if values.get("errors"):
            with st.expander("Warnings"):
                st.markdown("\n".join(f"- {e}" for e in values["errors"]))

    # Drawn last, so it includes the turn that just ran.
    if stats := STATS.snapshot():
        with st.sidebar.expander("LLM providers (since start)"):
            st.dataframe(provider_rows(stats), hide_index=True)


if __name__ == "__main__":
    main()
