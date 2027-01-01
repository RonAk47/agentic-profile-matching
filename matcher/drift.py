"""Warns when the same candidates and jobs no longer rank the way the saved baseline says."""

import json
import logging
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel

from matcher.config import Settings
from matcher.evaluation import (
    EVALS_DIR,
    TOP_K,
    EvalCase,
    Snapshot,
    grade,
    load_cases,
    load_snapshot,
    ndcg,
    rank_case,
)
from matcher.schemas import Decision
from matcher.scoring import decide

log = logging.getLogger(__name__)

BASELINE_PATH = EVALS_DIR / "baseline.json"
MIN_OVERLAP = 0.9
MAX_RANK_MOVE = 2
MAX_NDCG_DROP = 0.02


class CaseBaseline(BaseModel):
    top: dict[str, Decision]  # best first
    ndcg: float


class CaseDrift(BaseModel):
    case_id: str
    overlap: float
    largest_move: int
    decision_changes: int
    ndcg_drop: float

    @property
    def drifted(self) -> bool:
        return (
            self.overlap < MIN_OVERLAP
            or self.largest_move > MAX_RANK_MOVE
            or self.decision_changes > 0
            or self.ndcg_drop > MAX_NDCG_DROP
        )


def load_baseline(path: Path = BASELINE_PATH) -> dict[str, CaseBaseline]:
    return {k: CaseBaseline.model_validate(v) for k, v in json.loads(path.read_text()).items()}


def _ranked(case: EvalCase, snapshot: Snapshot, settings: Settings):
    ranking = rank_case(case, snapshot, settings)
    decisions = {s.candidate_id: decide(s, None, case.requirements, settings) for s in ranking}
    grades = [grade(snapshot.facts[cid], case.rubric) for cid in decisions]
    return {cid: d.decision for cid, d in decisions.items()}, round(ndcg(grades, TOP_K), 4)


def build_baseline(
    cases: Sequence[EvalCase], snapshot: Snapshot, settings: Settings
) -> dict[str, CaseBaseline]:
    baseline = {}
    for case in cases:
        decisions, quality = _ranked(case, snapshot, settings)
        baseline[case.id] = CaseBaseline(top=dict(list(decisions.items())[:TOP_K]), ndcg=quality)
    return baseline


def compare(
    cases: Sequence[EvalCase],
    snapshot: Snapshot,
    settings: Settings,
    baseline: dict[str, CaseBaseline],
) -> list[CaseDrift]:
    drifts = []
    for case in cases:
        before = baseline[case.id]
        decisions, quality = _ranked(case, snapshot, settings)
        position = {cid: i for i, cid in enumerate(decisions)}
        drifts.append(
            CaseDrift(
                case_id=case.id,
                overlap=sum(position[cid] < TOP_K for cid in before.top) / TOP_K,
                largest_move=max(abs(position[cid] - i) for i, cid in enumerate(before.top)),
                decision_changes=sum(decisions[cid] is not d for cid, d in before.top.items()),
                ndcg_drop=round(before.ndcg - quality, 4),
            )
        )
    return drifts


def log_drift(drifts: Sequence[CaseDrift]) -> bool:
    for d in drifts:
        log.log(
            logging.WARNING if d.drifted else logging.INFO,
            "event=ranking_drift outcome=%s case=%s overlap=%.2f largest_move=%d "
            "decision_changes=%d ndcg_drop=%.4f",
            "drifted" if d.drifted else "ok",
            d.case_id,
            d.overlap,
            d.largest_move,
            d.decision_changes,
            d.ndcg_drop,
        )
    return any(d.drifted for d in drifts)


def check_at_startup(settings: Settings) -> bool | None:
    """Catches changed weights or thresholds. None means the check could not run."""
    try:
        return log_drift(compare(load_cases(), load_snapshot(), settings, load_baseline()))
    except (OSError, ValueError, KeyError) as exc:
        # A missing or stale eval file must not keep the app from starting.
        log.warning("event=ranking_drift outcome=skipped error=%s", type(exc).__name__)
        return None
