import pytest

from matcher import scoring
from matcher.schemas import (
    CandidateProfile,
    CandidateScore,
    Decision,
    DeepAnalysis,
    RequirementAssessment,
    Requirements,
    ScoreBreakdown,
    SkillRequirement,
    Verdict,
)


@pytest.fixture
def settings(make_settings):
    return make_settings()


@pytest.fixture
def req() -> Requirements:
    return Requirements(
        title="Frontend Engineer",
        must_have=[
            SkillRequirement(skill="react", weight=2.0),
            SkillRequirement(skill="typescript", min_years=3),
        ],
        nice_to_have=[SkillRequirement(skill="graphql"), SkillRequirement(skill="aws")],
        min_years_experience=4,
    )


def profile(cid="c1", skills=(), years=5.0, skill_years=None, name=None) -> CandidateProfile:
    return CandidateProfile(
        candidate_id=cid,
        name=name or cid.upper(),
        source_file=f"{cid}.md",
        total_years_experience=years,
        skills=list(skills),
        skill_years=skill_years or {},
    )


def card(cid, rank, total, *, must=1.0, nice=1.0, exp=1.0, sem=0.5, knockout=False, missing=()):
    return CandidateScore(
        candidate_id=cid,
        name=cid.upper(),
        rank=rank,
        total=total,
        breakdown=ScoreBreakdown(must_have=must, nice_to_have=nice, experience=exp, semantic=sem),
        knockout=knockout,
        missing_must=list(missing),
    )


def analysis(cid="c1", error=None, summary="", **verdicts) -> DeepAnalysis:
    return DeepAnalysis(
        candidate_id=cid,
        assessments=[
            RequirementAssessment(skill=s, tier="must", verdict=v) for s, v in verdicts.items()
        ],
        summary=summary,
        error=error,
    )


# --- Round 1 building blocks -------------------------------------------------------------


def test_skill_credit_full_partial_and_missing() -> None:
    r = SkillRequirement(skill="typescript", min_years=3)
    assert scoring.skill_credit(r, profile(skills=["typescript"])) == 1.0  # years unknown
    assert scoring.skill_credit(r, profile(skills=["typescript"], skill_years={"typescript": 4}))
    short = profile(skills=["typescript"], skill_years={"typescript": 1})
    assert scoring.skill_credit(r, short) == scoring.SHORT_ON_YEARS_CREDIT
    assert scoring.skill_credit(r, profile(skills=["react"])) == 0.0


def test_weighted_coverage() -> None:
    reqs = [SkillRequirement(skill="a", weight=3.0), SkillRequirement(skill="b")]
    assert scoring.weighted_coverage(reqs, {"a": 1.0}) == 0.75
    assert scoring.weighted_coverage(reqs, {"a": 1.0, "b": 0.5}) == pytest.approx(0.875)
    assert scoring.weighted_coverage([], {}) == 1.0


@pytest.mark.parametrize(("years", "min_years", "want"), [(2, 4, 0.5), (8, 4, 1.0), (0, 0, 1.0)])
def test_experience_fit(years, min_years, want) -> None:
    assert scoring.experience_fit(years, min_years) == want


def test_score_candidate_full_match(req, settings) -> None:
    p = profile(skills=["react", "typescript", "graphql", "aws"], years=6)
    s = scoring.score_candidate(p, req, 0.8, settings)
    assert s.breakdown == ScoreBreakdown(
        must_have=1.0, nice_to_have=1.0, experience=1.0, semantic=0.8
    )
    assert s.total == pytest.approx(0.96)
    assert not s.knockout
    assert s.missing_must == [] and s.matched_nice == ["graphql", "aws"]
    assert s.reasoning.startswith("Matches 2/2 must-haves; 2/2 nice-to-haves; 6 yrs vs 4")


def test_score_candidate_knockout_and_partial(req, settings) -> None:
    p = profile(skills=["typescript"], years=2, skill_years={"typescript": 1})
    s = scoring.score_candidate(p, req, 1.7, settings)  # similarity gets clamped
    # typescript is short on years: 0.5 credit out of total must weight 3
    assert s.breakdown.must_have == pytest.approx(0.5 / 3, abs=1e-4)
    assert s.breakdown.semantic == 1.0
    assert s.breakdown.experience == 0.5
    assert s.knockout
    assert s.missing_must == ["react"] and s.matched_must == ["typescript"]
    assert "missing: react" in s.reasoning
    assert s.reasoning.endswith("Knocked out: a must-have is missing entirely.")


def test_reasoning_skips_empty_sections(settings) -> None:
    bare = Requirements(title="Anything", must_have=[SkillRequirement(skill="python")])
    s = scoring.score_candidate(profile(skills=["python"]), bare, 0.5, settings)
    assert s.reasoning == "Matches 1/1 must-haves; similarity 0.50."


def test_rank_scores_knockouts_last_and_ties_stable() -> None:
    ranked = scoring.rank_scores(
        [
            card("b", 1, 0.7),
            card("a", 1, 0.7),
            card("z", 1, 0.95, knockout=True),
            card("c", 1, 0.8),
        ]
    )
    assert [(s.candidate_id, s.rank) for s in ranked] == [("c", 1), ("a", 2), ("b", 3), ("z", 4)]


def test_screen_scores_everyone_and_defaults_similarity(req, settings) -> None:
    profiles = {
        "c1": profile("c1", ["react", "typescript"], years=5),
        "c2": profile("c2", ["react", "typescript"], years=5),
    }
    ranked = scoring.screen(profiles, req, {"c2": 0.9}, settings)
    assert [s.candidate_id for s in ranked] == ["c2", "c1"]
    assert ranked[1].breakdown.semantic == 0.0


def test_screen_is_deterministic(req, settings) -> None:
    profiles = {f"c{i}": profile(f"c{i}", ["react"], years=i) for i in range(1, 6)}
    sims = {cid: 0.5 for cid in profiles}
    assert scoring.screen(profiles, req, sims, settings) == scoring.screen(
        profiles, req, sims, settings
    )


# --- Round 2 -------------------------------------------------------------------------------


def test_rescore_applies_verdicts(req, settings) -> None:
    r1 = scoring.score_candidate(profile(skills=["react", "typescript"]), req, 0.5, settings)
    a = analysis(react=Verdict.MET, typescript=Verdict.PARTIAL, summary="Solid React.")
    r2 = scoring.rescore(r1, a, req, settings)
    assert r2.stage == "round2"
    assert r2.breakdown.must_have == pytest.approx((2 + 0.5) / 3, abs=1e-4)
    assert r2.breakdown.experience == r1.breakdown.experience
    assert r2.matched_must == ["react", "typescript"]
    assert r2.missing_nice == ["graphql", "aws"]
    assert r2.reasoning == "Solid React."
    assert r2.total < r1.total


def test_rescore_can_knock_out_and_rescue(req, settings) -> None:
    r1 = scoring.score_candidate(profile(skills=["typescript"]), req, 0.5, settings)
    assert r1.knockout
    rescued = scoring.rescore(
        r1, analysis(react=Verdict.MET, typescript=Verdict.NOT_MET), req, settings
    )
    assert rescued.missing_must == ["typescript"]
    assert rescued.knockout


def test_rescore_falls_back_to_round1_for_skipped_skills(req, settings) -> None:
    r1 = scoring.score_candidate(profile(skills=["react", "typescript", "aws"]), req, 0.5, settings)
    r2 = scoring.rescore(r1, analysis(react=Verdict.MET), req, settings)
    assert r2.matched_must == ["react", "typescript"]
    assert r2.matched_nice == ["aws"] and r2.missing_nice == ["graphql"]
    assert r2.reasoning == r1.reasoning  # no summary given


def test_rescore_keeps_round1_on_failed_analysis(req, settings) -> None:
    r1 = scoring.score_candidate(profile(skills=["react"]), req, 0.5, settings)
    assert scoring.rescore(r1, analysis(error="timeout"), req, settings) is r1


# --- Round 3 -------------------------------------------------------------------------------


def test_must_have_counts(req) -> None:
    s = card("c1", 1, 0.8, missing=["react"])
    a = analysis(react=Verdict.NOT_MET, typescript=Verdict.PARTIAL, graphql=Verdict.PARTIAL)
    assert scoring.must_have_counts(s, a, req) == (1, 1)
    assert scoring.must_have_counts(s, None, req) == (1, 0)
    assert scoring.must_have_counts(s, analysis(error="x"), req) == (1, 0)


@pytest.mark.parametrize(
    ("total", "missing", "verdicts", "want"),
    [
        (0.80, [], {"react": Verdict.MET}, Decision.HIRE),
        (0.80, [], {"typescript": Verdict.PARTIAL}, Decision.BORDERLINE),
        (0.80, ["react"], {}, Decision.BORDERLINE),
        (0.90, ["react", "typescript"], {}, Decision.NO_HIRE),
        (0.50, [], {}, Decision.NO_HIRE),
        (0.50, [], {"typescript": Verdict.PARTIAL}, Decision.BORDERLINE),
        (0.50, [], {"react": Verdict.PARTIAL, "typescript": Verdict.PARTIAL}, Decision.NO_HIRE),
        (0.65, [], {}, Decision.BORDERLINE),
        (0.75, [], {}, Decision.HIRE),
        (0.55, [], {}, Decision.BORDERLINE),
    ],
)
def test_decide_rules(req, settings, total, missing, verdicts, want) -> None:
    rec = scoring.decide(card("c1", 1, total, missing=missing), analysis(**verdicts), req, settings)
    assert rec.decision is want
    assert rec.candidate_id == "c1"
    assert rec.rationale == ""


def test_confidence(settings) -> None:
    a = analysis()
    assert scoring.confidence(card("c", 1, 0.75), a, settings) == 0.5
    assert scoring.confidence(card("c", 1, 0.95), a, settings) == 1.0
    assert scoring.confidence(card("c", 1, 0.65), a, settings) == 0.75
    assert scoring.confidence(card("c", 1, 0.95), None, settings) == 0.8
    assert scoring.confidence(card("c", 1, 0.75), analysis(error="x"), settings) == 0.3


# --- Ranking diff --------------------------------------------------------------------------


def test_diff_rankings_covers_every_movement() -> None:
    old = [card("a", 1, 0.9), card("b", 2, 0.8), card("c", 3, 0.7), card("d", 4, 0.6)]
    new = [
        card("b", 1, 0.92, must=1.0),
        card("a", 2, 0.85, must=0.8),
        card("c", 3, 0.7),
        card("e", 4, 0.65),
    ]
    changes = {c.candidate_id: c for c in scoring.diff_rankings(old, new)}
    assert [c.candidate_id for c in scoring.diff_rankings(old, new)] == ["b", "a", "c", "e", "d"]

    assert changes["b"].movement == "up" and (changes["b"].old_rank, changes["b"].new_rank) == (
        2,
        1,
    )
    assert changes["b"].total_delta == pytest.approx(0.12)
    assert changes["a"].movement == "down"
    assert changes["a"].component_deltas["must_have"] == pytest.approx(-0.2)
    assert changes["c"].movement == "same" and changes["c"].total_delta == 0
    assert changes["e"].movement == "new" and changes["e"].old_rank is None
    assert changes["d"].movement == "dropped" and changes["d"].new_rank is None
    assert changes["d"].old_rank == 4


def test_diff_of_identical_lists_is_all_same() -> None:
    lst = [card("a", 1, 0.9), card("b", 2, 0.8)]
    assert {c.movement for c in scoring.diff_rankings(lst, lst)} == {"same"}


def test_describe_change() -> None:
    old = [card("a", 1, 0.9, must=1.0, nice=0.5), card("b", 2, 0.8), card("d", 3, 0.5)]
    new = [
        card("b", 1, 0.85, must=1.0, sem=0.75),
        card("a", 2, 0.8, must=0.7, nice=0.4, sem=0.501),
        card("e", 3, 0.6),
    ]
    lines = [scoring.describe_change(c) for c in scoring.diff_rankings(old, new)]
    assert lines == [
        "B moved up #2 -> #1 (+0.25 semantic similarity)",
        "A moved down #1 -> #2 (-0.30 must-have coverage, -0.10 nice-to-have coverage)",
        "E entered the shortlist at #3",
        "D dropped out of the shortlist (was #3)",
    ]
    same = scoring.diff_rankings([card("a", 1, 0.9)], [card("a", 1, 0.9)])[0]
    assert scoring.describe_change(same) == "A stayed at #1"
