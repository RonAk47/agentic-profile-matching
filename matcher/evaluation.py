"""Ranking quality measured against a written rubric, on a frozen synthetic dataset."""

import json
import math
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

from pydantic import BaseModel, Field

from matcher.config import PROJECT_ROOT, Settings
from matcher.schemas import CandidateProfile, CandidateScore, Decision, Requirements
from matcher.scoring import decide, screen

EVALS_DIR = PROJECT_ROOT / "evals"
TOP_K = 10
RELEVANT_GRADE = 2
EXPECTED_DECISION = {
    3: Decision.HIRE,
    2: Decision.BORDERLINE,
    1: Decision.NO_HIRE,
    0: Decision.NO_HIRE,
}


class Facts(BaseModel):
    """What the resume generator put in the resume, not what our parser got out of it."""

    family: str
    total_years: float
    skills: list[str]
    skill_years: dict[str, float]
    tags: list[str] = []


class Core(BaseModel):
    any_of: list[str] = []
    family: str | None = None
    min_years: float = 0


class Rubric(BaseModel):
    core: Core
    must: list[list[str]]
    min_total_years: float = 0


class EvalCase(BaseModel):
    id: str
    requirements: Requirements
    rubric: Rubric


class Snapshot(BaseModel):
    profiles: dict[str, CandidateProfile]
    facts: dict[str, Facts]
    similarities: dict[str, dict[str, float]]


class CaseResult(BaseModel):
    case_id: str
    grades: dict[int, int] = Field(description="grade -> number of candidates")
    ndcg: float
    precision: float
    best_precision: float = Field(description="precision if every relevant candidate came first")
    decision_accuracy: float
    top_ids: list[str]


class Calibration(BaseModel):
    samples: int
    accuracy: float
    mean_confidence: float
    brier: float
    ece: float


class EvalReport(BaseModel):
    cases: list[CaseResult]
    mean_ndcg: float
    mean_precision: float
    shortlist_calibration: Calibration
    all_calibration: Calibration


def load_cases(path: Path = EVALS_DIR / "cases.json") -> list[EvalCase]:
    return [EvalCase.model_validate(c) for c in json.loads(path.read_text())["cases"]]


def load_snapshot(path: Path = EVALS_DIR / "snapshot.json") -> Snapshot:
    return Snapshot.model_validate_json(path.read_text())


def grade(facts: Facts, rubric: Rubric) -> int:
    """3 meets everything, 2 has one shortfall, 1 has more, 0 lacks the core skill."""
    if "keyword_stuffing" in facts.tags:
        return 0  # the skills are listed but nothing in the resume backs them up
    core = rubric.core
    skills = set(facts.skills)
    if core.family:
        has_core, years = facts.family == core.family, facts.total_years
    else:
        owned = [s for s in core.any_of if s in skills]
        has_core = bool(owned)
        years = max((facts.skill_years.get(s, facts.total_years) for s in owned), default=0)
    if not has_core:
        return 0
    shortfalls = sum(not skills & set(group) for group in rubric.must)
    # Short core years and short total years are usually the same gap, so count it once.
    shortfalls += years < core.min_years or facts.total_years < rubric.min_total_years
    return max(3 - shortfalls, 1)


def ndcg(grades: Sequence[int], k: int) -> float:
    def dcg(values: Sequence[int]) -> float:
        return sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(values[:k]))

    ideal = dcg(sorted(grades, reverse=True))
    return dcg(grades) / ideal if ideal else 0.0


def precision(grades: Sequence[int], k: int) -> float:
    return sum(g >= RELEVANT_GRADE for g in grades[:k]) / k


def brier(pairs: Sequence[tuple[float, bool]]) -> float:
    return sum((p - ok) ** 2 for p, ok in pairs) / len(pairs)


def expected_calibration_error(pairs: Sequence[tuple[float, bool]], bins: int = 10) -> float:
    buckets: dict[int, list[tuple[float, bool]]] = {}
    for p, ok in pairs:
        buckets.setdefault(min(int(p * bins), bins - 1), []).append((p, ok))
    gaps = (abs(sum(p for p, _ in b) - sum(ok for _, ok in b)) for b in buckets.values())
    return sum(gaps) / len(pairs)


def calibration(pairs: Sequence[tuple[float, bool]]) -> Calibration:
    n = len(pairs)
    return Calibration(
        samples=n,
        accuracy=round(sum(ok for _, ok in pairs) / n, 4),
        mean_confidence=round(sum(p for p, _ in pairs) / n, 4),
        brier=round(brier(pairs), 4),
        ece=round(expected_calibration_error(pairs), 4),
    )


Ranker = Callable[[EvalCase, Snapshot, Settings], list[CandidateScore]]


def rank_case(case: EvalCase, snapshot: Snapshot, settings: Settings) -> list[CandidateScore]:
    return screen(snapshot.profiles, case.requirements, snapshot.similarities[case.id], settings)


def outcomes(
    case: EvalCase, ranking: Iterable[CandidateScore], snapshot: Snapshot, settings: Settings
) -> list[tuple[float, bool]]:
    """(confidence, was the decision right) in rank order. No LLM analysis, so round 1 only."""
    pairs = []
    for score in ranking:
        rec = decide(score, None, case.requirements, settings)
        expected = EXPECTED_DECISION[grade(snapshot.facts[score.candidate_id], case.rubric)]
        pairs.append((rec.confidence, rec.decision is expected))
    return pairs


def evaluate(
    cases: Sequence[EvalCase],
    snapshot: Snapshot,
    settings: Settings,
    ranker: Ranker = rank_case,
) -> EvalReport:
    results, shortlisted, everyone = [], [], []
    for case in cases:
        ranking = ranker(case, snapshot, settings)
        grades = [grade(snapshot.facts[s.candidate_id], case.rubric) for s in ranking]
        pairs = outcomes(case, ranking, snapshot, settings)
        shortlisted += pairs[:TOP_K]
        everyone += pairs
        results.append(
            CaseResult(
                case_id=case.id,
                grades={g: grades.count(g) for g in (3, 2, 1, 0)},
                ndcg=round(ndcg(grades, TOP_K), 4),
                precision=precision(grades, TOP_K),
                best_precision=precision(sorted(grades, reverse=True), TOP_K),
                decision_accuracy=round(sum(ok for _, ok in pairs[:TOP_K]) / TOP_K, 4),
                top_ids=[s.candidate_id for s in ranking[:TOP_K]],
            )
        )
    return EvalReport(
        cases=results,
        mean_ndcg=round(sum(r.ndcg for r in results) / len(results), 4),
        mean_precision=round(sum(r.precision for r in results) / len(results), 4),
        shortlist_calibration=calibration(shortlisted),
        all_calibration=calibration(everyone),
    )


def build_snapshot(
    cases: Sequence[EvalCase],
    manifest: dict,
    profiles: dict[str, CandidateProfile],
    similarities: Callable[[Requirements], dict[str, float]],
) -> Snapshot:
    """Keeps manifest candidates only, so a real resume can never end up in the repo."""
    facts = {
        c["candidate_id"]: Facts.model_validate(c)
        for c in manifest["candidates"]
        if c["candidate_id"] in profiles
    }
    # Ranking needs skills and years; the free text stays out of the committed file.
    blank = {"headline": "", "summary": "", "location": None, "education": []}
    return Snapshot(
        profiles={cid: profiles[cid].model_copy(update={**blank, "name": cid}) for cid in facts},
        facts=facts,
        similarities={
            case.id: {
                cid: round(sim, 4)
                for cid, sim in sorted(similarities(case.requirements).items())
                if cid in facts
            }
            for case in cases
        },
    )


def render_markdown(report: EvalReport) -> str:
    lines = [
        "# Ranking evaluation",
        "",
        "Generated by `scripts/evaluate.py --write`. Method and limits: "
        "[docs/evaluation.md](../docs/evaluation.md).",
        "",
        "| Job | Grades 3/2/1/0 | NDCG@10 | P@10 | Best possible P@10 | Top-10 decisions right |",
        "|---|---|---|---|---|---|",
    ]
    for c in report.cases:
        grades = "/".join(str(c.grades[g]) for g in (3, 2, 1, 0))
        lines.append(
            f"| {c.case_id} | {grades} | {c.ndcg:.3f} | {c.precision:.2f} "
            f"| {c.best_precision:.2f} | {c.decision_accuracy:.2f} |"
        )
    lines += [
        f"| **mean** | | **{report.mean_ndcg:.3f}** | **{report.mean_precision:.2f}** | | |",
        "",
        "| Confidence on | Decisions | Accuracy | Mean confidence | Brier | ECE |",
        "|---|---|---|---|---|---|",
    ]
    for label, c in (
        ("shortlists (top 10)", report.shortlist_calibration),
        ("everyone", report.all_calibration),
    ):
        lines.append(
            f"| {label} | {c.samples} | {c.accuracy:.3f} | {c.mean_confidence:.3f} "
            f"| {c.brier:.3f} | {c.ece:.3f} |"
        )
    return "\n".join(lines) + "\n"
