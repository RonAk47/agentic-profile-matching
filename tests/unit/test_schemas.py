"""Unit tests for matcher.schemas: canonicalisation, validation bounds and patch semantics."""

import pytest
from pydantic import ValidationError

from matcher.schemas import (
    CandidateProfile,
    InterviewQuestion,
    Requirements,
    RequirementsPatch,
    SkillRequirement,
    canonical_skill,
)


def _req(must=(), nice=(), **kw) -> Requirements:
    return Requirements(
        title="Engineer",
        must_have=[SkillRequirement(skill=s) for s in must],
        nice_to_have=[SkillRequirement(skill=s) for s in nice],
        **kw,
    )


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("ReactJS", "react"),
        ("  React.js ", "react"),
        ("K8s", "kubernetes"),
        ("Golang", "go"),
        ("Postgres", "postgresql"),
        ("Amazon   Web Services", "aws"),
        ("TypeScript", "typescript"),
    ],
)
def test_canonical_skill(raw: str, expected: str) -> None:
    assert canonical_skill(raw) == expected


def test_requirements_dedupes_and_must_wins() -> None:
    req = _req(must=["React", "reactjs"], nice=["React.js", "GraphQL", "graphql"])
    assert [r.skill for r in req.must_have] == ["react"]
    assert [r.skill for r in req.nice_to_have] == ["graphql"]
    assert req.all_skills() == ["react", "graphql"]


def test_extra_fields_are_rejected() -> None:
    with pytest.raises(ValidationError):
        Requirements(title="x", unexpected="boom")


@pytest.mark.parametrize("weight", [0.0, 3.5])
def test_skill_weight_bounds(weight: float) -> None:
    with pytest.raises(ValidationError):
        SkillRequirement(skill="react", weight=weight)


def test_must_have_list_is_capped() -> None:
    with pytest.raises(ValidationError):
        _req(must=[f"skill{i}" for i in range(16)])


def test_long_model_text_is_clipped_not_rejected() -> None:
    q = InterviewQuestion(question="  Why?  ", targets="go", rationale="r" * 450)
    assert q.question == "Why?"
    assert len(q.rationale) == 300
    assert len(SkillRequirement(skill="s" * 90).skill) == 60


def test_patch_remove_and_add() -> None:
    req = _req(must=["React", "TypeScript"], nice=["GraphQL"])
    new = RequirementsPatch(remove=["typescript"], add_nice_to_have=[{"skill": "Next.js"}]).apply(
        req
    )
    assert [r.skill for r in new.must_have] == ["react"]
    assert [r.skill for r in new.nice_to_have] == ["graphql", "next.js"]
    # Pure: the original is untouched.
    assert [r.skill for r in req.must_have] == ["react", "typescript"]


def test_patch_moves_skill_between_tiers() -> None:
    req = _req(must=["React"], nice=["GraphQL"])
    new = RequirementsPatch(add_must_have=[{"skill": "graphql"}]).apply(req)
    assert [r.skill for r in new.must_have] == ["react", "graphql"]
    assert new.nice_to_have == []

    back = RequirementsPatch(add_nice_to_have=[{"skill": "React"}]).apply(new)
    assert [r.skill for r in back.must_have] == ["graphql"]
    assert [r.skill for r in back.nice_to_have] == ["react"]


def test_patch_reweight_and_scalars() -> None:
    req = _req(must=["React"], min_years_experience=3)
    new = RequirementsPatch(reweight={"ReactJS": 2.5}, min_years_experience=5).apply(req)
    assert new.must_have[0].weight == 2.5
    assert new.min_years_experience == 5
    # Unset scalar fields keep their value; 0 is a valid explicit override.
    assert RequirementsPatch(min_years_experience=0).apply(req).min_years_experience == 0
    assert RequirementsPatch().apply(req).min_years_experience == 3


def test_patch_reweight_bounds() -> None:
    with pytest.raises(ValidationError):
        RequirementsPatch(reweight={"react": 9})


def test_patch_is_empty() -> None:
    assert RequirementsPatch().is_empty()
    assert not RequirementsPatch(remove=["react"]).is_empty()


def test_candidate_id_pattern() -> None:
    base = {"name": "A B", "source_file": "a.md", "total_years_experience": 1}
    assert CandidateProfile(candidate_id="syn_001_a_b", **base).candidate_id == "syn_001_a_b"
    with pytest.raises(ValidationError):
        CandidateProfile(candidate_id="../etc/passwd", **base)


def test_candidate_skills_are_canonical_and_unique() -> None:
    p = CandidateProfile(
        candidate_id="c1",
        name="A",
        source_file="a.md",
        total_years_experience=2,
        skills=["ReactJS", "React", "K8s"],
        skill_years={"Golang": 2},
    )
    assert p.skills == ["react", "kubernetes"]
    assert p.skill_years == {"go": 2}
