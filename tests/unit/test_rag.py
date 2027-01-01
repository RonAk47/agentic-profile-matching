import json
from datetime import date

import pytest

from matcher.config import Settings
from matcher.profiles import build_profiles
from matcher.tools.fs_tools import FileSandbox
from matcher.tools.rag import ResumeIndex, SearchError, make_rag_tools


@pytest.fixture(scope="module")
def corpus(gen, tmp_path_factory):
    root = tmp_path_factory.mktemp("rag") / "data"
    gen.generate(root / "resumes", root / "manifest.json", seed=42, count=90)
    settings = Settings(_env_file=None, data_dir=root)
    profiles, _ = build_profiles(
        FileSandbox(settings), settings.profiles_path, today=date(2026, 1, 1)
    )
    index = ResumeIndex(settings)
    index.sync(profiles)
    manifest = json.loads((root / "manifest.json").read_text())["candidates"]
    react = {
        c["candidate_id"] for c in manifest if {"react_senior", "alias_react"} & set(c["tags"])
    }
    return index, profiles, react


def test_golden_react_candidates_rank_top(corpus) -> None:
    index, _, react = corpus
    ids = [m.candidate_id for m in index.search("React frontend engineer", k=8, min_years=3)]
    assert len(react) == 4
    assert react <= set(ids)


def test_scores_are_sorted_and_bounded(corpus) -> None:
    index, _, _ = corpus
    scores = [m.semantic_similarity for m in index.search("machine learning engineer", k=10)]
    assert len(scores) == 10
    assert scores == sorted(scores, reverse=True)
    assert all(0 <= s <= 1 for s in scores)


def test_filters_are_respected(corpus) -> None:
    index, profiles, _ = corpus
    matches = index.search("backend developer", k=20, min_years=5, skills=["Postgres", "python"])
    assert matches
    for m in matches:
        p = profiles[m.candidate_id]
        assert p.total_years_experience >= 5
        assert {"python", "postgresql"} <= set(p.skills)


def test_impossible_filter_returns_empty(corpus) -> None:
    index, _, _ = corpus
    assert index.search("engineer", skills=["cobol", "fortran", "haskell"]) == []


def test_resync_is_a_no_op(corpus) -> None:
    index, profiles, _ = corpus
    assert index.sync(profiles) == {"upserted": 0, "deleted": 0, "unchanged": len(profiles)}


@pytest.mark.parametrize(
    ("query", "kwargs"),
    [("", {}), ("x", {}), ("a" * 501, {}), ("react", {"k": 0}), ("react", {"k": 21}),
     ("react", {"min_years": -1}), ("react", {"min_years": 51})],
)  # fmt: skip
def test_bad_arguments_are_refused(corpus, query, kwargs) -> None:
    index, _, _ = corpus
    with pytest.raises(SearchError):
        index.search(query, **kwargs)


def test_tool_returns_json_and_reports_errors(corpus) -> None:
    index, _, _ = corpus
    (tool,) = make_rag_tools(index)
    out = json.loads(tool.invoke({"query": "React frontend engineer", "k": 3}))
    assert len(out) == 3
    assert set(out[0]) == {"candidate_id", "similarity"}

    err = tool.invoke({"query": "x"})
    assert "query must be" in err


def test_sync_updates_and_deletes(make_settings, corpus) -> None:
    _, profiles, _ = corpus
    index = ResumeIndex(make_settings())
    some = dict(list(profiles.items())[:5])
    assert index.sync(some)["upserted"] == 5

    first, _, *rest = some
    changed = some[first].model_copy(update={"headline": "Principal Rust Engineer"})
    stats = index.sync({first: changed, **{cid: some[cid] for cid in rest}})
    assert stats == {"upserted": 1, "deleted": 1, "unchanged": 3}
    assert index.count() == 4


def test_empty_index_returns_nothing(make_settings) -> None:
    assert ResumeIndex(make_settings()).search("react developer") == []
    assert ResumeIndex(make_settings()).similarities("react developer") == {}


def test_similarities_cover_every_resume_and_agree_with_search(corpus) -> None:
    index, profiles, _ = corpus
    similarities = index.similarities("machine learning engineer")
    assert similarities.keys() == profiles.keys()
    assert all(0 <= s <= 1 for s in similarities.values())
    for match in index.search("machine learning engineer", k=5):
        assert match.semantic_similarity == pytest.approx(
            similarities[match.candidate_id], abs=1e-3
        )


@pytest.mark.parametrize("query", ["", "x", "a" * 501])
def test_similarities_refuse_bad_queries(corpus, query) -> None:
    with pytest.raises(SearchError):
        corpus[0].similarities(query)
