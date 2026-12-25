"""Unit tests for the synthetic resume generator (scripts/generate_resumes.py)."""

import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

import docx
import pypdf
import pytest

from matcher.schemas import CandidateProfile

_PATH = Path(__file__).resolve().parents[2] / "scripts" / "generate_resumes.py"
_spec = importlib.util.spec_from_file_location("generate_resumes", _PATH)
gen = importlib.util.module_from_spec(_spec)
sys.modules["generate_resumes"] = gen  # dataclasses need the module registered
_spec.loader.exec_module(gen)


@pytest.fixture(scope="module")
def specs():
    return gen.build_specs(seed=42, count=90)


def test_same_seed_is_deterministic(specs) -> None:
    again = gen.build_specs(seed=42, count=90)
    assert [s.manifest_entry() for s in specs] == [s.manifest_entry() for s in again]
    assert [gen.render_markdown(s) for s in specs] == [gen.render_markdown(s) for s in again]
    assert [gen.render_text(s) for s in specs] == [gen.render_text(s) for s in again]


def test_different_seed_differs(specs) -> None:
    other = gen.build_specs(seed=7, count=90)
    assert [s.name for s in specs] != [s.name for s in other]


def test_ids_unique_and_valid(specs) -> None:
    ids = [s.candidate_id for s in specs]
    assert len(set(ids)) == len(ids)
    for s in specs:
        assert s.candidate_id.startswith(gen.PREFIX)
        # Must satisfy the CandidateId pattern used throughout the app.
        CandidateProfile(
            candidate_id=s.candidate_id,
            name=s.name,
            source_file=s.filename,
            total_years_experience=1,
        )


def test_formats_and_families_balanced(specs) -> None:
    fmts = Counter(s.fmt for s in specs)
    assert set(fmts) == set(gen.FORMATS)
    assert max(fmts.values()) - min(fmts.values()) <= 1
    assert Counter(s.family for s in specs) == Counter(gen.FAMILY_COUNTS)
    assert any(s.table_layout for s in specs)


def test_handcrafted_cases_come_first(specs) -> None:
    for spec, (family, ov) in zip(specs, gen.HANDCRAFTED, strict=False):
        assert spec.family == family
        assert spec.tags == list(ov.tags)
    tags = {t for s in specs for t in s.tags}
    assert {"golden", "borderline", "edge", "prompt_injection", "keyword_stuffing"} <= tags


def test_handcrafted_ground_truth(specs) -> None:
    by_tag = {t: s for s in specs for t in s.tags if t not in {"golden", "borderline", "edge"}}
    assert "typescript" not in by_tag["missing_typescript"].skill_years()
    assert by_tag["react_partial"].skill_years()["react"] < 1
    assert by_tag["years_short"].total_years < 3
    assert "aws" not in by_tag["missing_aws"].skill_years()
    assert gen.INJECTION_LINE in by_tag["prompt_injection"].extra_lines
    assert "ReactJS" in by_tag["alias_react"].skills


def test_contact_details_are_fictional(specs) -> None:
    for s in specs:
        assert s.email.endswith("@example.com")
        assert s.phone.startswith("+1-555-01")


def test_skill_years_bounded_by_total(specs) -> None:
    for s in specs:
        for skill, years in s.skill_years().items():
            assert 0 < years <= s.total_years + 0.1, (s.candidate_id, skill)


def test_generate_writes_all_formats(tmp_path: Path) -> None:
    out, manifest = tmp_path / "resumes", tmp_path / "manifest.json"
    out.mkdir()
    keep = out / "real_person.pdf"
    keep.write_bytes(b"%PDF-1.4 placeholder")
    (out / "syn_stale.md").write_text("old")

    specs = gen.generate(out, manifest, seed=1, count=8)

    assert keep.exists()  # never touches non-synthetic files
    assert not (out / "syn_stale.md").exists()
    data = json.loads(manifest.read_text())
    assert data["count"] == 8 and len(data["candidates"]) == 8

    for s in specs:
        path = out / s.filename
        if s.fmt == "pdf":
            text = "".join(p.extract_text() for p in pypdf.PdfReader(path).pages)
        elif s.fmt == "docx":
            d = docx.Document(path)
            text = "\n".join(p.text for p in d.paragraphs) + "\n".join(
                c.text for t in d.tables for r in t.rows for c in r.cells
            )
        else:
            text = path.read_text()
        assert s.name.lower() in text.lower(), s.filename


def test_invalid_count_rejected() -> None:
    with pytest.raises(ValueError, match="count"):
        gen.build_specs(count=0)
