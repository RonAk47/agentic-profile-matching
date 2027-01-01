"""Deterministic scoring: Round 1 screen, Round 2 rescore, Round 3 decision, ranking diff.

Everything here is pure. The LLM only supplies verdicts; the numbers come from these rules,
so the same inputs always rank the same way (D1).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from matcher.config import Settings
from matcher.schemas import (
    CandidateProfile,
    CandidateScore,
    Decision,
    DeepAnalysis,
    RankChange,
    Recommendation,
    Requirements,
    ScoreBreakdown,
    SkillRequirement,
    Verdict,
)

VERDICT_CREDIT = {Verdict.MET: 1.0, Verdict.PARTIAL: 0.5, Verdict.NOT_MET: 0.0}
# Has the skill, but fewer years with it than the requirement asks for.
SHORT_ON_YEARS_CREDIT = 0.5
COMPONENT_LABELS = {
    "must_have": "must-have coverage",
    "nice_to_have": "nice-to-have coverage",
    "experience": "experience fit",
    "semantic": "semantic similarity",
}


def _r(x: float) -> float:
    return round(x, 4)


def skill_credit(req: SkillRequirement, profile: CandidateProfile) -> float:
    if req.skill not in profile.skills:
        return 0.0
    years = profile.skill_years.get(req.skill)
    if req.min_years and years is not None and years < req.min_years:
        return SHORT_ON_YEARS_CREDIT
    return 1.0


def weighted_coverage(reqs: Iterable[SkillRequirement], credits: dict[str, float]) -> float:
    """Weight-averaged credit. No requirements means nothing is missing, so 1.0."""
    reqs = list(reqs)
    total_weight = sum(r.weight for r in reqs)
    if not total_weight:
        return 1.0
    return sum(r.weight * credits.get(r.skill, 0.0) for r in reqs) / total_weight


def experience_fit(years: float, min_years: float) -> float:
    if min_years <= 0:
        return 1.0
    return min(years / min_years, 1.0)


def _total(b: ScoreBreakdown, s: Settings) -> float:
    return _r(
        s.w_must * b.must_have
        + s.w_nice * b.nice_to_have
        + s.w_exp * b.experience
        + s.w_sem * b.semantic
    )


def _reasoning(score: CandidateScore, req: Requirements, years: float) -> str:
    n_must = len(req.must_have)
    parts = [f"Matches {len(score.matched_must)}/{n_must} must-haves"]
    if score.missing_must:
        parts[0] += f" (missing: {', '.join(score.missing_must)})"
    if req.nice_to_have:
        parts.append(f"{len(score.matched_nice)}/{len(req.nice_to_have)} nice-to-haves")
    if req.min_years_experience:
        parts.append(f"{years:g} yrs vs {req.min_years_experience:g} required")
    parts.append(f"similarity {score.breakdown.semantic:.2f}")
    text = "; ".join(parts) + "."
    if score.knockout:
        text += " Knocked out: a must-have is missing entirely."
    return text


def score_candidate(
    profile: CandidateProfile, req: Requirements, similarity: float, settings: Settings
) -> CandidateScore:
    """Round 1 score from the cached profile. Rank is a placeholder until `rank_scores`."""
    credits = {r.skill: skill_credit(r, profile) for r in req.must_have + req.nice_to_have}
    breakdown = ScoreBreakdown(
        must_have=_r(weighted_coverage(req.must_have, credits)),
        nice_to_have=_r(weighted_coverage(req.nice_to_have, credits)),
        experience=_r(experience_fit(profile.total_years_experience, req.min_years_experience)),
        semantic=_r(min(max(similarity, 0.0), 1.0)),
    )
    score = CandidateScore(
        candidate_id=profile.candidate_id,
        name=profile.name,
        rank=1,
        total=_total(breakdown, settings),
        breakdown=breakdown,
        matched_must=[r.skill for r in req.must_have if credits[r.skill] > 0],
        missing_must=[r.skill for r in req.must_have if credits[r.skill] == 0],
        matched_nice=[r.skill for r in req.nice_to_have if credits[r.skill] > 0],
        missing_nice=[r.skill for r in req.nice_to_have if credits[r.skill] == 0],
    )
    score.knockout = bool(score.missing_must)
    score.reasoning = _reasoning(score, req, profile.total_years_experience)
    return score


def rank_scores(scores: Iterable[CandidateScore]) -> list[CandidateScore]:
    """Knockouts go last, then highest total; ties break on candidate_id for stability."""
    ordered = sorted(scores, key=lambda s: (s.knockout, -s.total, s.candidate_id))
    return [s.model_copy(update={"rank": i}) for i, s in enumerate(ordered, start=1)]


def screen(
    profiles: Mapping[str, CandidateProfile],
    req: Requirements,
    similarities: dict[str, float],
    settings: Settings,
) -> list[CandidateScore]:
    """Round 1 over every profile. Missing similarity counts as 0."""
    return rank_scores(
        score_candidate(p, req, similarities.get(cid, 0.0), settings) for cid, p in profiles.items()
    )


def rescore(
    score: CandidateScore, analysis: DeepAnalysis, req: Requirements, settings: Settings
) -> CandidateScore:
    """Round 2: swap skill coverage for the LLM's verdicts and recompute the total.

    A failed analysis keeps the Round 1 score. A requirement the LLM skipped keeps its
    Round 1 result rather than being counted as unmet.
    """
    if analysis.error:
        return score

    verdicts = {a.skill: a.verdict for a in analysis.assessments}
    round1_hits = set(score.matched_must + score.matched_nice)

    def verdict_for(skill: str) -> Verdict:
        if skill in verdicts:
            return verdicts[skill]
        return Verdict.MET if skill in round1_hits else Verdict.NOT_MET

    final = {r.skill: verdict_for(r.skill) for r in req.must_have + req.nice_to_have}
    credits = {skill: VERDICT_CREDIT[v] for skill, v in final.items()}
    breakdown = score.breakdown.model_copy(
        update={
            "must_have": _r(weighted_coverage(req.must_have, credits)),
            "nice_to_have": _r(weighted_coverage(req.nice_to_have, credits)),
        }
    )

    def split(reqs: list[SkillRequirement]) -> tuple[list[str], list[str]]:
        hit = [r.skill for r in reqs if final[r.skill] is not Verdict.NOT_MET]
        return hit, [r.skill for r in reqs if final[r.skill] is Verdict.NOT_MET]

    matched_must, missing_must = split(req.must_have)
    matched_nice, missing_nice = split(req.nice_to_have)
    return score.model_copy(
        update={
            "breakdown": breakdown,
            "total": _total(breakdown, settings),
            "matched_must": matched_must,
            "missing_must": missing_must,
            "matched_nice": matched_nice,
            "missing_nice": missing_nice,
            "knockout": bool(missing_must),
            "stage": "round2",
            "reasoning": analysis.summary or score.reasoning,
        }
    )


def must_have_counts(
    score: CandidateScore, analysis: DeepAnalysis | None, req: Requirements
) -> tuple[int, int]:
    """(unmet, partial) must-haves. Unmet comes from the (rescored) score so it agrees with
    `rescore`'s fallback; partial only exists when there is a usable analysis."""
    if analysis is None or analysis.error:
        return len(score.missing_must), 0
    must = {r.skill for r in req.must_have}
    partial = sum(
        1 for a in analysis.assessments if a.skill in must and a.verdict is Verdict.PARTIAL
    )
    return len(score.missing_must), partial


def decide(
    score: CandidateScore, analysis: DeepAnalysis | None, req: Requirements, settings: Settings
) -> Recommendation:
    """Round 3 decision rules. The rationale is left for the LLM to write.

    HIRE: total >= hire threshold, no unmet and no partial must-haves.
    NO_HIRE: two or more unmet must-haves, or below the borderline threshold (unless the
    only blemish is a single partial must-have).
    BORDERLINE: everything in between.
    """
    unmet, partial = must_have_counts(score, analysis, req)
    total = score.total
    lone_partial = unmet == 0 and partial == 1

    if total >= settings.hire_threshold and unmet == 0 and partial == 0:
        decision = Decision.HIRE
    elif unmet >= 2 or (total < settings.borderline_threshold and not lone_partial):
        decision = Decision.NO_HIRE
    else:
        decision = Decision.BORDERLINE

    return Recommendation(
        candidate_id=score.candidate_id,
        decision=decision,
        confidence=confidence(score, analysis, settings),
        rationale="",
    )


def confidence(score: CandidateScore, analysis: DeepAnalysis | None, settings: Settings) -> float:
    """Higher the further the total sits from a decision threshold.

    A score right on a boundary is 0.5; 0.2 or more away is 1.0. Without a usable deep
    analysis we only have the keyword screen, so knock 0.2 off.
    """
    gap = min(
        abs(score.total - t) for t in (settings.hire_threshold, settings.borderline_threshold)
    )
    value = 0.5 + 0.5 * min(gap / 0.2, 1.0)
    if analysis is None or analysis.error:
        value -= 0.2
    return _r(min(max(value, 0.0), 1.0))


def diff_rankings(old: list[CandidateScore], new: list[CandidateScore]) -> list[RankChange]:
    """Compare two shortlists: new order first, then candidates that dropped out."""
    before = {s.candidate_id: s for s in old}
    after_ids = {s.candidate_id for s in new}
    changes: list[RankChange] = []

    for s in sorted(new, key=lambda s: s.rank):
        prev = before.get(s.candidate_id)
        if prev is None:
            changes.append(
                RankChange(
                    candidate_id=s.candidate_id, name=s.name, movement="new", new_rank=s.rank
                )
            )
            continue
        if s.rank < prev.rank:
            movement = "up"
        elif s.rank > prev.rank:
            movement = "down"
        else:
            movement = "same"
        old_parts, new_parts = prev.breakdown.model_dump(), s.breakdown.model_dump()
        changes.append(
            RankChange(
                candidate_id=s.candidate_id,
                name=s.name,
                movement=movement,
                old_rank=prev.rank,
                new_rank=s.rank,
                total_delta=_r(s.total - prev.total),
                component_deltas={k: _r(new_parts[k] - old_parts[k]) for k in new_parts},
            )
        )

    for s in sorted(old, key=lambda s: s.rank):
        if s.candidate_id not in after_ids:
            changes.append(
                RankChange(
                    candidate_id=s.candidate_id, name=s.name, movement="dropped", old_rank=s.rank
                )
            )
    return changes


def describe_change(change: RankChange) -> str:
    """One plain-English line, e.g. "Priya Nair moved up #5 -> #2 (+0.12 must-have coverage)"."""
    if change.movement == "new":
        return f"{change.name} entered the shortlist at #{change.new_rank}"
    if change.movement == "dropped":
        return f"{change.name} dropped out of the shortlist (was #{change.old_rank})"

    if change.movement == "same":
        head = f"{change.name} stayed at #{change.new_rank}"
    else:
        head = f"{change.name} moved {change.movement} #{change.old_rank} -> #{change.new_rank}"
    drivers = sorted(
        ((k, d) for k, d in change.component_deltas.items() if abs(d) >= 0.005),
        key=lambda kd: -abs(kd[1]),
    )
    if not drivers:
        return head
    detail = ", ".join(f"{d:+.2f} {COMPONENT_LABELS[k]}" for k, d in drivers[:2])
    return f"{head} ({detail})"
