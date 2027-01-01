"""Resume text -> CandidateProfile, plus the on-disk profile cache.

Bump EXTRACTOR_VERSION when parsing changes so cached profiles get rebuilt.
"""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import ValidationError

from matcher.loaders import ExtractedDocument, text_hash
from matcher.schemas import SKILL_ALIASES, CandidateProfile, Seniority, canonical_skill

if TYPE_CHECKING:
    from matcher.tools.fs_tools import FileSandbox

log = logging.getLogger(__name__)

EXTRACTOR_VERSION = "1"
MAX_UNDATED_YEARS = 2.0

KNOWN_SKILLS = frozenset(
    {
        "accessibility", "airflow", "ansible", "appium", "argocd", "aws", "azure", "bash",
        "bigquery", "c#", "c++", "celery", "ci/cd", "computer vision", "css", "cypress",
        "databricks", "dbt", "django", "docker", "elasticsearch", "express.js", "fastapi",
        "figma", "firebase", "flask", "flink", "flutter", "gcp", "git", "github actions", "go",
        "grafana", "graphql", "grpc", "haskell", "helm", "html", "java", "javascript",
        "jenkins", "jest", "kafka", "kotlin", "kubernetes", "linux", "llms", "looker",
        "machine learning", "mlflow", "mongodb", "mysql", "next.js", "nlp", "node.js", "numpy",
        "pandas", "postgresql", "prometheus", "python", "pytorch", "react", "react native",
        "redis", "redux", "rest apis", "rust", "scala", "scikit-learn", "selenium", "snowflake",
        "spark", "spring boot", "sql", "storybook", "swift", "tailwind css", "tensorflow",
        "terraform", "typescript", "vite", "vue.js", "webpack",
    }
)  # fmt: skip

_EXTRA_ALIASES = {
    "html5": "html",
    "css3": "css",
    "llm": "llms",
    "large language models": "llms",
    "github": "git",
    "spring": "spring boot",
}

# Too common as plain words to trust outside a skills list or a "Tech:" line.
_AMBIGUOUS = frozenset({"go", "rest", "next", "ts", "js", "py", "ml", "tf", "node", "express",
                        "spring", "github"})  # fmt: skip


def _build_skill_pattern() -> tuple[re.Pattern[str], dict[str, str]]:
    lookup = {s: s for s in KNOWN_SKILLS}
    lookup.update({k: v for k, v in SKILL_ALIASES.items() if v in KNOWN_SKILLS})
    lookup.update(_EXTRA_ALIASES)
    # Longest first, so "react native" wins over "react" and "javascript" over "java".
    terms = sorted(lookup, key=len, reverse=True)
    alternation = "|".join(re.escape(t).replace(r"\ ", r"\s+") for t in terms)
    pattern = re.compile(rf"(?<![\w.+#/-])(?:{alternation})(?![\w+#/-])", re.IGNORECASE)
    return pattern, lookup


_SKILL_RE, _SKILL_LOOKUP = _build_skill_pattern()


def find_skills(text: str, *, allow_ambiguous: bool = False) -> list[str]:
    found: dict[str, None] = {}
    for m in _SKILL_RE.finditer(text):
        term = re.sub(r"\s+", " ", m.group(0).lower())
        if term in _AMBIGUOUS and not allow_ambiguous:
            continue
        found.setdefault(canonical_skill(_SKILL_LOOKUP[term]), None)
    return list(found)


_SECTION_WORDS = {
    "summary": "summary", "profile": "summary", "objective": "summary", "about": "summary",
    "skills": "skills", "competencies": "skills", "technologies": "skills",
    "experience": "experience", "employment": "experience", "history": "experience",
    "education": "education", "projects": "projects", "certifications": "other",
    "awards": "other", "contact": "contact", "interests": "other", "languages": "other",
    "publications": "other", "achievements": "other", "leadership": "other",
}  # fmt: skip


def _heading(line: str) -> str | None:
    text = line.strip().lstrip("#").strip().rstrip(":").lower()
    words = re.findall(r"[a-z]+", text)
    if not words or len(words) > 4 or len(text) > 40:
        return None
    if not (line.lstrip().startswith("#") or line.strip().isupper() or text.istitle()
            or len(words) <= 2):  # fmt: skip
        return None
    return _SECTION_WORDS.get(words[-1])


def split_sections(text: str) -> tuple[list[str], dict[str, list[str]]]:
    """Return (header lines before the first heading, {section: lines})."""
    header: list[str] = []
    sections: dict[str, list[str]] = {}
    current: list[str] = header
    for line in text.splitlines():
        name = _heading(line)
        if name:
            current = sections.setdefault(name, [])
        elif line.strip():
            current.append(line.strip())
    return header, sections


_MONTH_NAMES = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
_MONTHS = {m: i for i, m in enumerate(_MONTH_NAMES)}
_MONTH = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?"
_DATE = rf"(?:({_MONTH})\s+|(\d{{1,2}})/)?((?:19|20)\d{{2}})"
_RANGE_RE = re.compile(
    rf"{_DATE}\s*(?:-|–|—|to)\s*(?:{_DATE}|(present|current|now|ongoing|today))",  # noqa: RUF001
    re.IGNORECASE,
)


def _month_index(month_name: str | None, month_num: str | None, year: str) -> int:
    if month_name:
        month = _MONTHS[month_name[:3].lower()]
    elif month_num and 1 <= int(month_num) <= 12:
        month = int(month_num) - 1
    else:
        month = 0
    return int(year) * 12 + month


def date_ranges(text: str, today: date) -> list[tuple[int, int]]:
    """Every "start - end" range in the text, as (start, end) month indexes."""
    now = today.year * 12 + today.month - 1
    ranges = []
    for m in _RANGE_RE.finditer(text):
        start = _month_index(m.group(1), m.group(2), m.group(3))
        end = now if m.group(7) else _month_index(m.group(4), m.group(5), m.group(6))
        if start <= end <= now and end - start <= 50 * 12:
            ranges.append((start, end))
    return ranges


def _merged_years(ranges: list[tuple[int, int]]) -> float:
    months, last_end = 0, None
    for start, end in sorted(ranges):
        if last_end is not None and start < last_end:
            start = last_end
        if end > start:
            months += end - start
        last_end = end if last_end is None else max(last_end, end)
    return round(months / 12, 1)


_YEARS_RE = re.compile(
    r"(\d{1,2}(?:\.\d)?)\+?\s*(?:years?|yrs?)\s+(?:of\s+)?(?:[\w-]+\s+){0,3}?experience",
    re.IGNORECASE,
)
_PLACEHOLDER = re.compile(r"\[(?:EMAIL|PHONE|URL)\]")
_LOCATION_RE = re.compile(
    r"\b[A-Z][a-z.]+(?: [A-Z][a-z.]+)*, (?:[A-Z]{2}|[A-Z][a-z]+(?: [A-Z][a-z]+)?)\b"
)
_ROLE_RE = re.compile(
    r"\b(?:engineer|developer|manager|scientist|designer|analyst|student|intern|lead|"
    r"architect|consultant|programmer|specialist)\b",
    re.IGNORECASE,
)
_DEGREE_RE = re.compile(
    r"\b(?:bachelor|master|ph\.?\s?d|doctor|mba|associate|diploma|degree|"
    r"b\.?\s?(?:sc|s|a|e|tech|eng)\b|m\.?\s?(?:sc|s|a|e|tech|eng)\b)",
    re.IGNORECASE,
)
_LEAD_RE = re.compile(r"\b(?:lead|principal|staff|head|architect|manager|director)\b", re.I)
_SENIOR_RE = re.compile(r"\b(?:senior|sr\.?)\b", re.I)
_JUNIOR_RE = re.compile(r"\b(?:junior|jr\.?|intern|graduate|entry[- ]level|trainee)\b", re.I)


def _name(header: list[str], fallback: str) -> str:
    first = header[0].lstrip("#").split("|")[0].strip() if header else ""
    if not first or re.search(r"\d|\[", first) or len(first.split()) > 5:
        return fallback
    return first.title() if first.isupper() else first


def _is_location(text: str) -> bool:
    return bool(_LOCATION_RE.fullmatch(text)) and not _ROLE_RE.search(text)


def _headline_and_location(header: list[str], contact: list[str]) -> tuple[str, str | None]:
    headline, location = "", None
    for line in header[1:6]:
        parts = [p.strip() for p in line.split("|")]
        for part in parts:
            if not part or _PLACEHOLDER.search(part) or "@" in part:
                continue
            if _is_location(part):
                location = location or part
            elif not headline and 2 <= len(part.split()) <= 8 and not find_skills(part):
                headline = part
    if location is None:
        for line in header + contact:
            m = _LOCATION_RE.search(line)
            if m and not _ROLE_RE.search(m.group(0)):
                location = m.group(0)
                break
    return headline[:300], location[:300] if location else None


def _seniority(title_text: str, years: float) -> Seniority:
    if _LEAD_RE.search(title_text):
        return Seniority.LEAD
    if _SENIOR_RE.search(title_text):
        return Seniority.SENIOR
    if _JUNIOR_RE.search(title_text) or years < 2:
        return Seniority.JUNIOR
    return Seniority.MID if years < 5 else Seniority.SENIOR


def _experience_entries(lines: list[str]) -> list[str]:
    """Split the experience section into one text block per role (a role starts at a date range)."""
    entries: list[list[str]] = []
    for line in lines:
        if _RANGE_RE.search(line) or not entries:
            entries.append([])
        entries[-1].append(line)
    return ["\n".join(e) for e in entries]


def _skill_years(entries: list[str], today: date, cap: float) -> dict[str, float]:
    spans: dict[str, list[tuple[int, int]]] = {}
    for entry in entries:
        ranges = date_ranges(entry, today)[:1]
        if not ranges:
            continue
        for skill in find_skills(entry, allow_ambiguous=True):
            spans.setdefault(skill, []).extend(ranges)
    return {s: min(_merged_years(r), cap) for s, r in spans.items() if _merged_years(r) > 0}


def extract_profile(
    doc: ExtractedDocument, source_file: str, *, today: date | None = None
) -> CandidateProfile:
    today = today or date.today()
    header, sections = split_sections(doc.text)
    experience = sections.get("experience", [])
    summary_lines = sections.get("summary", [])

    listed = "\n".join(sections.get("skills", []))
    tech_lines = "\n".join(re.findall(r"(?im)^(?:tech|technologies|stack)\s*:.*$", doc.text))
    skills = find_skills(f"{listed}\n{tech_lines}", allow_ambiguous=True)
    skills += [s for s in find_skills(doc.text) if s not in skills]

    intro = "\n".join(summary_lines or header)
    worked = _merged_years(date_ranges("\n".join(experience), today))
    if m := _YEARS_RE.search(intro):
        years = float(m.group(1))
        # A claim can't outrun the dated jobs by much; without dates there is nothing to check.
        if worked:
            years = min(years, worked + MAX_UNDATED_YEARS)
    elif experience:
        years = worked
    else:
        scope = header + summary_lines + sections.get("contact", [])
        years = _merged_years(date_ranges("\n".join(scope), today))
    years = min(years, 50.0)

    headline, location = _headline_and_location(header, sections.get("contact", []))
    education = [line for line in sections.get("education", []) if _DEGREE_RE.search(line)]
    summary = " ".join(summary_lines) or " ".join(header[1:] + experience[:6])

    return CandidateProfile(
        candidate_id=doc.doc_id,
        name=_name(header, doc.doc_id.replace("_", " ").title())[:300],
        source_file=source_file,
        headline=headline,
        total_years_experience=years,
        skills=skills[:80],
        skill_years=_skill_years(_experience_entries(experience), today, years),
        seniority=_seniority(f"{headline}\n{' '.join(experience[:2])}", years),
        location=location,
        education=[e[:300] for e in education[:5]],
        summary=summary[:2000],
    )


def profile_text(p: CandidateProfile) -> str:
    """Compact text used for embedding: short enough to fit the embedding model's window."""
    level = p.seniority.value if p.seniority else ""
    return (
        f"{p.headline}. {level} with {p.total_years_experience:g} years of experience. "
        f"Skills: {', '.join(p.skills)}. {p.summary}"
    ).strip()


@dataclass(frozen=True)
class CachedProfile:
    profile: CandidateProfile
    text_sha: str
    method: str


def load_profile_cache(path: Path) -> dict[str, CachedProfile]:
    """Read profiles.json. Entries from another extractor version, or that fail validation,
    are dropped so they get rebuilt."""
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        log.warning("profile cache unreadable, rebuilding error=%s", type(exc).__name__)
        return {}
    if raw.get("extractor_version") != EXTRACTOR_VERSION:
        return {}
    cache = {}
    for cid, entry in raw.get("profiles", {}).items():
        try:
            cache[cid] = CachedProfile(
                CandidateProfile.model_validate(entry["profile"]),
                entry["text_sha"],
                entry["method"],
            )
        except KeyError, TypeError, ValidationError:
            log.warning("dropping invalid cached profile candidate_id=%s", cid)
    return cache


def save_profile_cache(path: Path, cache: dict[str, CachedProfile]) -> None:
    payload = {
        "extractor_version": EXTRACTOR_VERSION,
        "profiles": {
            cid: {
                "text_sha": c.text_sha,
                "method": c.method,
                "profile": c.profile.model_dump(mode="json"),
            }
            for cid, c in sorted(cache.items())
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".profiles-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=1)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def load_profiles(path: Path) -> dict[str, CandidateProfile]:
    return {cid: c.profile for cid, c in load_profile_cache(path).items()}


ProfileExtractor = Callable[[ExtractedDocument, str], CandidateProfile]


def build_profiles(
    sandbox: FileSandbox,
    cache_path: Path,
    *,
    llm_extractor: ProfileExtractor | None = None,
    today: date | None = None,
) -> tuple[dict[str, CandidateProfile], dict[str, int]]:
    """Profile every resume in the sandbox, reusing cached profiles whose text is unchanged.

    With `llm_extractor`, profiles come from the LLM and the heuristic is the fallback if it
    fails. Cached heuristic profiles are upgraded the next time an LLM run sees them.
    """
    cache = load_profile_cache(cache_path)
    fresh: dict[str, CachedProfile] = {}
    stats = {"reused": 0, "extracted": 0, "failed": 0}
    wanted_method = "llm" if llm_extractor else "heuristic"

    for entry in sandbox.list_resumes():
        cid = entry["candidate_id"]
        try:
            doc = sandbox.load(cid)
        except Exception as exc:  # one unreadable file shouldn't stop the run
            log.warning("profile_skip candidate_id=%s error=%s", cid, type(exc).__name__)
            stats["failed"] += 1
            continue
        sha = text_hash(doc.text)
        cached = cache.get(cid)
        if cached and cached.text_sha == sha and (cached.method == "llm" or not llm_extractor):
            fresh[cid] = cached
            stats["reused"] += 1
            continue

        method, profile = wanted_method, None
        if llm_extractor:
            try:
                profile = llm_extractor(doc, entry["file"])
            except Exception as exc:
                log.warning("llm_profile_failed candidate_id=%s error=%s", cid, type(exc).__name__)
        if profile is None:
            method, profile = "heuristic", extract_profile(doc, entry["file"], today=today)
        fresh[cid] = CachedProfile(profile, sha, method)
        stats["extracted"] += 1

    if fresh.keys() != cache.keys() or stats["extracted"]:
        save_profile_cache(cache_path, fresh)
    log.info("profiles_built %s", " ".join(f"{k}={v}" for k, v in stats.items()))
    return {cid: c.profile for cid, c in fresh.items()}, stats
