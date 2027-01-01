"""Fake LLMs, index and a session driver for exercising the whole graph offline."""

import re
import uuid
from collections.abc import Callable

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda
from langgraph.types import Command

from matcher.matching_agent import is_paused
from matcher.schemas import (
    CandidateMatch,
    CandidateProfile,
    DeepAnalysis,
    DeepAnalysisBatch,
    Intent,
    InterviewQuestion,
    InterviewQuestions,
    RequirementAssessment,
    Requirements,
    RequirementsPatch,
    RouteDecision,
    SkillRequirement,
    Verdict,
)

BACKEND_JD = (
    "Senior Backend Engineer. We need strong Python and Django, PostgreSQL experience, "
    "5+ years building APIs. Docker and AWS are a plus."
)

BACKEND_REQ = Requirements(
    title="Senior Backend Engineer",
    must_have=[
        SkillRequirement(skill="python"),
        SkillRequirement(skill="django"),
        SkillRequirement(skill="postgresql"),
    ],
    nice_to_have=[SkillRequirement(skill="docker"), SkillRequirement(skill="aws")],
    min_years_experience=5,
)

_SKILLSETS = [
    ["python", "django", "postgresql", "docker", "aws"],
    ["python", "django", "postgresql", "docker"],
    ["python", "django", "postgresql"],
    ["python", "flask", "postgresql", "aws"],
    ["python", "django", "mysql"],
    ["python", "fastapi", "postgresql", "kubernetes"],
    ["java", "spring", "postgresql"],
    ["go", "postgresql", "docker"],
    ["python", "django"],
    ["javascript", "react", "node.js"],
    ["python", "pandas", "aws"],
    ["ruby", "rails", "postgresql"],
]


def tool_call(name: str, args: dict, call_id: str = "t1") -> AIMessage:
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": call_id}])


def make_profiles() -> dict[str, CandidateProfile]:
    profiles = {}
    for i, skills in enumerate(_SKILLSETS, start=1):
        cid = f"cand_{i:02d}"
        profiles[cid] = CandidateProfile(
            candidate_id=cid,
            name=f"Candidate {i:02d}",
            source_file=f"{cid}.md",
            headline="Engineer",
            total_years_experience=max(1.0, 9.0 - i * 0.5),
            skills=skills,
        )
    return profiles


class FakeIndex:
    def __init__(self, profiles, error: Exception | None = None):
        self.profiles, self.error = profiles, error
        self.queries: list[str] = []

    def search(self, query, k=10, **_):
        self.queries.append(query)
        if self.error:
            raise self.error
        ids = sorted(self.profiles)[:k]
        return [
            CandidateMatch(candidate_id=cid, semantic_similarity=round(0.9 - i * 0.05, 3))
            for i, cid in enumerate(ids)
        ]

    def similarities(self, query):
        self.queries.append(query)
        if self.error:
            raise self.error
        return {
            cid: max(round(0.9 - i * 0.05, 3), 0) for i, cid in enumerate(sorted(self.profiles))
        }


def batch_ids(messages) -> list[str]:
    last = messages[-1].text
    line = next(ln for ln in last.splitlines() if "Review these candidate_ids:" in ln)
    return re.findall(r"cand_\d+", line)


def default_analysis(cid: str) -> DeepAnalysis:
    return DeepAnalysis(
        candidate_id=cid,
        assessments=[
            RequirementAssessment(skill="python", tier="must", verdict=Verdict.MET),
        ],
        strengths=["Solid Python"],
        improvement_suggestions=["Probe AWS"],
        summary="Reasonable fit.",
    )


def default_batch(messages) -> DeepAnalysisBatch:
    return DeepAnalysisBatch(analyses=[default_analysis(cid) for cid in batch_ids(messages)])


class FakeLLMs:
    """A structured-output factory keyed by schema. Each handler maps messages -> result
    (or raises). Calls are recorded per schema so tests can assert on them."""

    def __init__(self):
        self.handlers: dict[type, Callable] = {
            RouteDecision: lambda m: RouteDecision(intent=self.next_intent()),
            Requirements: lambda m: BACKEND_REQ,
            RequirementsPatch: lambda m: RequirementsPatch(),
            DeepAnalysisBatch: default_batch,
            InterviewQuestions: lambda m: InterviewQuestions(
                questions=[
                    InterviewQuestion(question=f"Question {i}?", targets="aws") for i in range(3)
                ]
            ),
        }
        self.calls: dict[type, list] = {}
        self.intents: list[Intent] = []
        self.tool_replies: list[AIMessage] = []
        self.chat_reply = "Candidate 01 is stronger on AWS."

    def next_intent(self) -> Intent:
        if not self.intents:
            raise RuntimeError("router unavailable")
        return self.intents.pop(0)

    def structured(self, schema: type):
        def run(messages):
            self.calls.setdefault(schema, []).append(messages)
            return self.handlers[schema](messages)

        return RunnableLambda(run)

    @property
    def chat(self):
        return RunnableLambda(lambda m: AIMessage(self.chat_reply))

    def tool_model(self, tools):
        self.bound_tools = [t.name for t in tools]

        def run(messages):
            self.calls.setdefault("tool_model", []).append(messages)
            if self.tool_replies:
                return self.tool_replies.pop(0)
            return AIMessage("Here is what I found.")

        return RunnableLambda(run)


class Session:
    """Drives one conversation thread the way the UI does."""

    def __init__(self, graph):
        self.graph = graph
        self.config = {"configurable": {"thread_id": uuid.uuid4().hex}}

    def send(self, text: str) -> dict:
        if self.paused:
            return self.graph.invoke(Command(resume=text), self.config)
        return self.graph.invoke({"messages": [HumanMessage(text)]}, self.config)

    @property
    def state(self) -> dict:
        return self.graph.get_state(self.config).values

    @property
    def paused(self) -> bool:
        return is_paused(self.graph, self.config)

    def last_ai(self) -> str:
        return next(m.text for m in reversed(self.state["messages"]) if m.type == "ai")
