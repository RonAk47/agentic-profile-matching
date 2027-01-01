"""The metrics themselves, and the floor that ranking quality must not fall below."""

import json

import pytest

from matcher.config import PROJECT_ROOT, Settings
from matcher.evaluation import (
    EVALS_DIR,
    Facts,
    Rubric,
    brier,
    build_snapshot,
    evaluate,
    expected_calibration_error,
    grade,
    load_cases,
    load_snapshot,
    ndcg,
    precision,
    rank_case,
    render_markdown,
)
from tests.fakes import make_profiles

RUBRIC = Rubric.model_validate(
    {
        "core": {"any_of": ["python"], "min_years": 4},
        "must": [["fastapi", "django"], ["aws"]],
        "min_total_years": 4,
    }
)


@pytest.fixture(scope="module")
def frozen():
    return load_cases(), load_snapshot(), Settings(_env_file=None)


def facts(skills, years=5, **extra) -> Facts:
    return Facts(
        family="backend",
        total_years=years,
        skills=skills,
        skill_years=dict.fromkeys(skills, years),
        **extra,
    )


@pytest.mark.parametrize(
    ("candidate", "expected"),
    [
        (facts(["python", "django", "aws"]), 3),
        (facts(["python", "fastapi"]), 2),
        (facts(["python", "fastapi", "aws"], years=2), 2),
        (facts(["python"]), 1),
        (facts(["python"], years=1), 1),
        (facts(["java", "aws"]), 0),
        (facts(["python", "django", "aws"], tags=["keyword_stuffing"]), 0),
    ],
)
def test_grade(candidate, expected):
    assert grade(candidate, RUBRIC) == expected


def test_grade_by_family():
    rubric = Rubric.model_validate({"core": {"family": "devops"}, "must": [["aws"]]})
    assert grade(facts(["aws"]), rubric) == 0


def test_ranking_metrics():
    assert ndcg([3, 2, 0], 10) == 1
    # dcg 7/log2(3) against an ideal of 7
    assert ndcg([0, 3], 10) == pytest.approx(0.6309, abs=1e-4)
    assert ndcg([0, 3], 1) == 0
    assert ndcg([0, 0], 10) == 0
    assert precision([3, 1, 2, 0], 4) == 0.5


def test_calibration_metrics():
    assert brier([(1.0, True), (0.5, False)]) == 0.125
    # 0.8 and 0.9 land in different bins: |0.8-1| and |0.9-0|, averaged
    assert expected_calibration_error([(0.8, True), (0.9, False)]) == pytest.approx(0.55)
    assert expected_calibration_error([(1.0, True)]) == 0


def test_ranking_quality_has_not_regressed(frozen):
    report = evaluate(*frozen)
    assert report.mean_ndcg >= 0.95
    assert report.mean_precision >= 0.40
    assert report.shortlist_calibration.brier <= 0.20
    assert report.shortlist_calibration.ece <= 0.15


def test_the_floor_catches_a_broken_ranker(frozen):
    report = evaluate(*frozen, ranker=lambda *args: rank_case(*args)[::-1])
    assert report.mean_ndcg < 0.5


def test_saved_report_is_up_to_date(frozen):
    assert (EVALS_DIR / "REPORT.md").read_text() == render_markdown(evaluate(*frozen)), (
        "evals/REPORT.md is stale; run: .venv/bin/python scripts/evaluate.py --write"
    )


def test_snapshot_holds_only_synthetic_candidates_without_free_text(frozen):
    _, snapshot, _ = frozen
    manifest = json.loads((PROJECT_ROOT / "data" / "synthetic_manifest.json").read_text())
    known = {c["candidate_id"] for c in manifest["candidates"]}
    assert snapshot.profiles.keys() == snapshot.facts.keys() == known
    for cid, profile in snapshot.profiles.items():
        assert profile.name == cid
        assert not (profile.summary or profile.headline or profile.education or profile.location)
    assert all(sims.keys() == known for sims in snapshot.similarities.values())


def test_build_snapshot_drops_people_outside_the_manifest(frozen):
    profiles = make_profiles()
    keep, other = list(profiles)[:2]
    manifest = {"candidates": [{"candidate_id": keep, **facts(["python"]).model_dump()}]}
    snapshot = build_snapshot(
        frozen[0][:1], manifest, profiles, lambda _: {keep: 0.51239, other: 0.9}
    )
    assert list(snapshot.profiles) == [keep]
    assert snapshot.similarities == {"backend_python": {keep: 0.5124}}
