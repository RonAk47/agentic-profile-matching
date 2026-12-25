import json
from datetime import date

import pytest

from matcher.loaders import ExtractedDocument
from matcher.profiles import (
    EXTRACTOR_VERSION,
    CachedProfile,
    build_profiles,
    extract_profile,
    find_skills,
    load_profile_cache,
    save_profile_cache,
    split_sections,
)
from matcher.schemas import CandidateProfile, Seniority
from matcher.tools.fs_tools import FileSandbox

TODAY = date(2026, 1, 1)  # matches the generator's REFERENCE_YEAR


def _doc(text: str, doc_id: str = "jane_doe") -> ExtractedDocument:
    return ExtractedDocument(doc_id=doc_id, fmt="md", text=text, quality=1.0, low_quality=False)


SAMPLE = """Jane Doe
Senior Backend Engineer | Austin, TX | [EMAIL]

Summary
Backend engineer with 6+ years of professional experience building APIs.

Experience
Senior Engineer, Acme Corp  Jan 2022 - Present
- Built services in Python and FastAPI on AWS.
Software Engineer, Initech  03/2019 \u2013 Dec 2021
- Tech: Go, PostgreSQL, Docker

Skills
Python, FastAPI, Go, PostgreSQL, Docker, Kubernetes, CSS3

Education
B.S. Computer Science, State University
"""


@pytest.fixture(scope="module")
def generated(gen, tmp_path_factory):
    root = tmp_path_factory.mktemp("gen") / "data"
    specs = gen.generate(root / "resumes", root / "manifest.json", seed=42, count=90)
    return root, {s.candidate_id: s.manifest_entry() for s in specs}


def test_generated_resumes_extract_exactly(generated, make_settings) -> None:
    root, manifest = generated
    sandbox = FileSandbox(make_settings(data_dir=root))
    for entry in sandbox.list_resumes():
        expected = manifest[entry["candidate_id"]]
        p = extract_profile(sandbox.load(entry["candidate_id"]), entry["file"], today=TODAY)
        missing = set(expected["skills"]) - set(p.skills)
        assert not missing, (entry["candidate_id"], missing)
        assert p.total_years_experience == pytest.approx(expected["total_years"], abs=0.1)
        assert p.name == expected["name"]


def test_sample_fields() -> None:
    p = extract_profile(_doc(SAMPLE), "resumes/jane_doe.md", today=TODAY)
    assert p.name == "Jane Doe"
    assert p.headline == "Senior Backend Engineer"
    assert p.location == "Austin, TX"
    assert p.total_years_experience == 6  # stated years win over date ranges
    assert p.seniority is Seniority.SENIOR
    assert {"python", "fastapi", "go", "postgresql", "docker", "kubernetes", "css"} <= set(p.skills)
    assert p.education and "Computer Science" in p.education[0]


def test_years_fall_back_to_merged_date_ranges() -> None:
    text = SAMPLE.replace("with 6+ years of professional experience ", "")
    p = extract_profile(_doc(text), "resumes/jane_doe.md", today=TODAY)
    # 03/2019 .. Jan 2026, overlapping jobs counted once
    assert p.total_years_experience == pytest.approx(6.8, abs=0.1)


def test_aliases_and_longest_match() -> None:
    assert find_skills("ReactJS, k8s and Postgres") == ["react", "kubernetes", "postgresql"]
    assert find_skills("Built apps in React Native") == ["react native"]
    assert "node.js" in find_skills("Node.js services")


def test_ambiguous_words_only_count_in_skill_context() -> None:
    assert "go" not in find_skills("Ready to go live with a REST mindset")
    assert "go" in find_skills("Go, Rust", allow_ambiguous=True)
    p = extract_profile(_doc("Jim Bo\n\nSummary\nWe go fast.\n\nSkills\nGo"), "x.md", today=TODAY)
    assert p.skills == ["go"]


def test_split_sections_recognises_headings() -> None:
    header, sections = split_sections(SAMPLE)
    assert header[0] == "Jane Doe"
    assert {"summary", "experience", "skills", "education"} <= set(sections)


def test_garbage_text_still_gives_a_valid_profile() -> None:
    p = extract_profile(_doc("%%%% ????\n\x0c"), "x.pdf", today=TODAY)
    assert p.candidate_id == "jane_doe"
    assert p.skills == []
    assert p.total_years_experience == 0


def _cached(cid: str = "jane_doe") -> CachedProfile:
    profile = CandidateProfile(candidate_id=cid, name="Jane Doe", source_file="x.md")
    return CachedProfile(profile, "abc", "heuristic")


def test_cache_round_trip(tmp_path) -> None:
    path = tmp_path / "profiles.json"
    save_profile_cache(path, {"jane_doe": _cached()})
    assert load_profile_cache(path) == {"jane_doe": _cached()}


def test_cache_dropped_on_version_change_or_corruption(tmp_path) -> None:
    path = tmp_path / "profiles.json"
    save_profile_cache(path, {"jane_doe": _cached()})
    data = json.loads(path.read_text())
    data["extractor_version"] = EXTRACTOR_VERSION + "x"
    path.write_text(json.dumps(data))
    assert load_profile_cache(path) == {}

    path.write_text("{not json")
    assert load_profile_cache(path) == {}
    assert load_profile_cache(tmp_path / "missing.json") == {}


def test_cache_drops_invalid_entries_only(tmp_path) -> None:
    path = tmp_path / "profiles.json"
    save_profile_cache(path, {"jane_doe": _cached()})
    data = json.loads(path.read_text())
    data["profiles"]["bad"] = {"text_sha": "x", "method": "heuristic", "profile": {"name": 1}}
    path.write_text(json.dumps(data))
    assert set(load_profile_cache(path)) == {"jane_doe"}


@pytest.fixture
def small_sandbox(tmp_path, make_settings):
    root = tmp_path / "data"
    (root / "resumes").mkdir(parents=True)
    (root / "resumes" / "jane_doe.md").write_text(SAMPLE, encoding="utf-8")
    (root / "resumes" / "jim_bo.txt").write_text("Jim Bo\n\nSkills\nJava, Spring Boot\n")
    return FileSandbox(make_settings(data_dir=root)), root


def test_build_profiles_reuses_cache_and_drops_removed(small_sandbox) -> None:
    sandbox, root = small_sandbox
    cache = root / "profiles.json"
    profiles, stats = build_profiles(sandbox, cache, today=TODAY)
    assert set(profiles) == {"jane_doe", "jim_bo"}
    assert stats == {"reused": 0, "extracted": 2, "failed": 0}

    _, stats = build_profiles(sandbox, cache, today=TODAY)
    assert stats == {"reused": 2, "extracted": 0, "failed": 0}

    (root / "resumes" / "jim_bo.txt").unlink()
    (root / "resumes" / "jane_doe.md").write_text(SAMPLE + "\nRust\n", encoding="utf-8")
    profiles, stats = build_profiles(sandbox, cache, today=TODAY)
    assert set(profiles) == {"jane_doe"}
    assert stats["extracted"] == 1
    assert set(load_profile_cache(cache)) == {"jane_doe"}


def test_build_profiles_falls_back_when_llm_fails(small_sandbox) -> None:
    sandbox, root = small_sandbox

    def broken(doc, source_file):
        raise RuntimeError("provider down")

    _, stats = build_profiles(sandbox, root / "p.json", llm_extractor=broken, today=TODAY)
    assert stats["extracted"] == 2
    assert {c.method for c in load_profile_cache(root / "p.json").values()} == {"heuristic"}


def test_llm_run_upgrades_heuristic_cache(small_sandbox) -> None:
    sandbox, root = small_sandbox
    cache = root / "p.json"
    build_profiles(sandbox, cache, today=TODAY)

    def fake_llm(doc, source_file):
        return CandidateProfile(candidate_id=doc.doc_id, name="LLM", source_file=source_file)

    profiles, stats = build_profiles(sandbox, cache, llm_extractor=fake_llm, today=TODAY)
    assert stats["extracted"] == 2
    assert {p.name for p in profiles.values()} == {"LLM"}
    # a later heuristic run keeps the better LLM profiles
    _, stats = build_profiles(sandbox, cache, today=TODAY)
    assert stats["reused"] == 2
