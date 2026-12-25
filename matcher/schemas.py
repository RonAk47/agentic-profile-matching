"""Domain model (PLAN §4.1). Every LLM output and tool input is validated against these.

Design notes:
- Skills are stored in canonical form (`canonical_skill`) so "ReactJS", "React.js" and
  "react" compare equal everywhere: in requirements, profiles, scoring and diffs.
- Free-text fields carry length limits: resume and JD text is untrusted input (D9), and
  bounded fields keep a misbehaving LLM from bloating state.
- Requirement edits are expressed as a structured `RequirementsPatch` applied
  deterministically, so refinement never silently drops requirements (PLAN §4.5).
"""

from __future__ import annotations

import re
from datetime import UTC, datetime
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

# ---------------------------------------------------------------------------
# Skill normalisation
# ---------------------------------------------------------------------------

# alias -> canonical. Keys are already lower-cased and whitespace-collapsed.
SKILL_ALIASES: dict[str, str] = {
    "reactjs": "react",
    "react.js": "react",
    "react js": "react",
    "nextjs": "next.js",
    "next": "next.js",
    "vue": "vue.js",
    "vuejs": "vue.js",
    "node": "node.js",
    "nodejs": "node.js",
    "express": "express.js",
    "expressjs": "express.js",
    "js": "javascript",
    "es6": "javascript",
    "ts": "typescript",
    "golang": "go",
    "postgres": "postgresql",
    "psql": "postgresql",
    "k8s": "kubernetes",
    "amazon web services": "aws",
    "amazon web services (aws)": "aws",
    "google cloud": "gcp",
    "google cloud platform": "gcp",
    "microsoft azure": "azure",
    "ci/cd": "ci/cd",
    "cicd": "ci/cd",
    "ci cd": "ci/cd",
    "continuous integration": "ci/cd",
    "rest": "rest apis",
    "rest api": "rest apis",
    "restful apis": "rest apis",
    "ml": "machine learning",
    "sklearn": "scikit-learn",
    "scikit learn": "scikit-learn",
    "tf": "tensorflow",
    "apache spark": "spark",
    "pyspark": "spark",
    "py": "python",
    "python3": "python",
    "react-native": "react native",
    "tailwind": "tailwind css",
    "gh actions": "github actions",
}

_WS = re.compile(r"\s+")


def canonical_skill(name: str) -> str:
    """Normalise a skill name: trim, lower-case, collapse whitespace, resolve aliases."""
    key = _WS.sub(" ", name.strip().lower())
    return SKILL_ALIASES.get(key, key)


Skill = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=60)]
ShortText = Annotated[str, StringConstraints(strip_whitespace=True, max_length=300)]
LongText = Annotated[str, StringConstraints(strip_whitespace=True, max_length=2000)]
CandidateId = Annotated[str, StringConstraints(pattern=r"^[a-z0-9_]{1,64}$")]
Unit = Annotated[float, Field(ge=0.0, le=1.0)]


def _canonical_unique(skills: list[str]) -> list[str]:
    """Canonicalise and de-duplicate, keeping first-seen order (stable output)."""
    seen: dict[str, None] = {}
    for s in skills:
        seen.setdefault(canonical_skill(s), None)
    return list(seen)


class _Model(BaseModel):
    # Reject unknown keys: an LLM inventing fields is a bug we want to see, not ignore.
    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class Seniority(StrEnum):
    JUNIOR = "junior"
    MID = "mid"
    SENIOR = "senior"
    LEAD = "lead"


class Intent(StrEnum):
    """Router output: which path the graph takes for a user turn (PLAN §4.2)."""

    NEW_SEARCH = "new_search"
    REFINE = "refine"
    COMPARE = "compare"
    EXPLAIN = "explain"
    INTERVIEW = "interview"
    CHAT = "chat"
    DONE = "done"


class Verdict(StrEnum):
    MET = "met"
    PARTIAL = "partial"
    NOT_MET = "not_met"


class Decision(StrEnum):
    HIRE = "HIRE"
    BORDERLINE = "BORDERLINE"
    NO_HIRE = "NO_HIRE"


# ---------------------------------------------------------------------------
# Requirements
# ---------------------------------------------------------------------------


class SkillRequirement(_Model):
    skill: Skill
    weight: float = Field(1.0, ge=0.1, le=3.0, description="Relative importance within its tier")
    min_years: float | None = Field(
        None, ge=0, le=40, description="Years with this skill, if stated"
    )

    @field_validator("skill")
    @classmethod
    def _canon(cls, v: str) -> str:
        return canonical_skill(v)


class Requirements(_Model):
    title: ShortText = Field(description="Role title, e.g. 'Senior Frontend Engineer'")
    must_have: list[SkillRequirement] = Field(default_factory=list, max_length=15)
    nice_to_have: list[SkillRequirement] = Field(default_factory=list, max_length=15)
    min_years_experience: float = Field(0.0, ge=0, le=40)
    seniority: Seniority | None = None
    location: ShortText | None = None

    @model_validator(mode="after")
    def _dedupe(self) -> Requirements:
        # A skill appears once. If listed in both tiers, must-have wins.
        self.must_have = _dedupe_reqs(self.must_have)
        must = {r.skill for r in self.must_have}
        self.nice_to_have = [r for r in _dedupe_reqs(self.nice_to_have) if r.skill not in must]
        return self

    def all_skills(self) -> list[str]:
        return [r.skill for r in self.must_have + self.nice_to_have]


def _dedupe_reqs(reqs: list[SkillRequirement]) -> list[SkillRequirement]:
    seen: dict[str, SkillRequirement] = {}
    for r in reqs:
        seen.setdefault(r.skill, r)
    return list(seen.values())


class RequirementsPatch(_Model):
    """A structured edit to `Requirements` (Part B refinement). Unset fields mean 'no change'."""

    add_must_have: list[SkillRequirement] = Field(default_factory=list, max_length=10)
    add_nice_to_have: list[SkillRequirement] = Field(default_factory=list, max_length=10)
    remove: list[Skill] = Field(default_factory=list, max_length=10)
    reweight: dict[str, float] = Field(default_factory=dict, description="skill -> new weight")
    min_years_experience: float | None = Field(None, ge=0, le=40)
    seniority: Seniority | None = None
    location: ShortText | None = None
    rationale: ShortText = ""

    @field_validator("remove")
    @classmethod
    def _canon_remove(cls, v: list[str]) -> list[str]:
        return _canonical_unique(v)

    @field_validator("reweight")
    @classmethod
    def _canon_reweight(cls, v: dict[str, float]) -> dict[str, float]:
        out = {canonical_skill(k): w for k, w in v.items()}
        if any(not 0.1 <= w <= 3.0 for w in out.values()):
            raise ValueError("reweight values must be between 0.1 and 3.0")
        return out

    def is_empty(self) -> bool:
        return self == RequirementsPatch()

    def apply(self, req: Requirements) -> Requirements:
        """Return a new `Requirements` with this patch applied. Pure; `req` is not mutated.

        Order: remove -> add (adding to a tier moves the skill out of the other) -> reweight.
        """
        add_must = {r.skill: r for r in self.add_must_have}
        add_nice = {r.skill: r for r in self.add_nice_to_have if r.skill not in add_must}
        dropped = set(self.remove) | set(add_must) | set(add_nice)

        must = [r for r in req.must_have if r.skill not in dropped] + list(add_must.values())
        nice = [r for r in req.nice_to_have if r.skill not in dropped] + list(add_nice.values())

        def rw(r: SkillRequirement) -> SkillRequirement:
            w = self.reweight.get(r.skill)
            return r.model_copy(update={"weight": w}) if w is not None else r

        return Requirements(
            title=req.title,
            must_have=[rw(r) for r in must],
            nice_to_have=[rw(r) for r in nice],
            min_years_experience=(
                req.min_years_experience
                if self.min_years_experience is None
                else self.min_years_experience
            ),
            seniority=self.seniority or req.seniority,
            location=self.location or req.location,
        )


class RequirementsChange(_Model):
    """One entry in `requirements_history`: what changed, and why."""

    version: int = Field(ge=1)
    patch: RequirementsPatch
    summary: ShortText
    at: datetime = Field(default_factory=lambda: datetime.now(UTC))


# ---------------------------------------------------------------------------
# Candidates
# ---------------------------------------------------------------------------


class CandidateProfile(_Model):
    """Structured profile extracted once at ingest and cached in profiles.json (Phase 3)."""

    candidate_id: CandidateId
    name: ShortText
    source_file: ShortText
    headline: ShortText = ""
    total_years_experience: float = Field(0.0, ge=0, le=50)
    skills: list[Skill] = Field(default_factory=list, max_length=80)
    skill_years: dict[str, float] = Field(
        default_factory=dict, description="Canonical skill -> years used, when inferable"
    )
    seniority: Seniority | None = None
    location: ShortText | None = None
    education: list[ShortText] = Field(default_factory=list, max_length=10)
    summary: LongText = ""

    @field_validator("skills")
    @classmethod
    def _canon_skills(cls, v: list[str]) -> list[str]:
        return _canonical_unique(v)

    @field_validator("skill_years")
    @classmethod
    def _canon_skill_years(cls, v: dict[str, float]) -> dict[str, float]:
        return {canonical_skill(k): max(0.0, min(50.0, y)) for k, y in v.items()}


class CandidateMatch(_Model):
    """Round 0 retrieval hit: a candidate and its semantic similarity to the JD."""

    candidate_id: CandidateId
    semantic_similarity: Unit


class ScoreBreakdown(_Model):
    must_have: Unit
    nice_to_have: Unit
    experience: Unit
    semantic: Unit


class CandidateScore(_Model):
    """A ranked shortlist entry with its full score breakdown and reasoning (Part A)."""

    candidate_id: CandidateId
    name: ShortText
    rank: int = Field(ge=1)
    total: Unit
    breakdown: ScoreBreakdown
    matched_must: list[str] = Field(default_factory=list)
    missing_must: list[str] = Field(default_factory=list)
    matched_nice: list[str] = Field(default_factory=list)
    missing_nice: list[str] = Field(default_factory=list)
    knockout: bool = False
    stage: Literal["round1", "round2"] = "round1"
    reasoning: LongText = ""


class RequirementAssessment(_Model):
    skill: Skill
    tier: Literal["must", "nice"]
    verdict: Verdict
    evidence: ShortText = Field("", description="Short quote from the resume, or '' if none")

    @field_validator("skill")
    @classmethod
    def _canon(cls, v: str) -> str:
        return canonical_skill(v)


class DeepAnalysis(_Model):
    """Round 2 output for one candidate. `error` set means the analysis failed and the
    candidate keeps its Round 1 score (graceful degradation, PLAN §5)."""

    candidate_id: CandidateId
    assessments: list[RequirementAssessment] = Field(default_factory=list, max_length=30)
    strengths: list[ShortText] = Field(default_factory=list, max_length=6)
    gaps: list[ShortText] = Field(default_factory=list, max_length=6)
    risks: list[ShortText] = Field(default_factory=list, max_length=6)
    summary: LongText = ""
    error: ShortText | None = None


class Recommendation(_Model):
    """Round 3: deterministic decision, LLM-written rationale (PLAN §4.3)."""

    candidate_id: CandidateId
    decision: Decision
    confidence: Unit
    rationale: LongText = ""
    improvement_suggestions: list[ShortText] = Field(default_factory=list, max_length=6)


class RankChange(_Model):
    """One row of the re-rank diff (`scoring.diff_rankings`)."""

    candidate_id: CandidateId
    name: ShortText
    movement: Literal["up", "down", "same", "new", "dropped"]
    old_rank: int | None = None
    new_rank: int | None = None
    total_delta: float = 0.0
    component_deltas: dict[str, float] = Field(default_factory=dict)


class MatchReport(_Model):
    requirements: Requirements
    shortlist: list[CandidateScore]
    recommendations: list[Recommendation] = Field(default_factory=list)
    ranking_changes: list[RankChange] = Field(default_factory=list)
    summary: LongText = ""
    generated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
