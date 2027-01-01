import logging

import pytest

from matcher import drift
from matcher.config import Settings
from matcher.evaluation import load_cases, load_snapshot


@pytest.fixture(scope="module")
def frozen():
    return load_cases(), load_snapshot()


def check(frozen, **overrides):
    settings = Settings(_env_file=None, **overrides)
    return drift.compare(*frozen, settings, drift.load_baseline())


def test_same_inputs_do_not_drift(frozen):
    for d in check(frozen):
        assert not d.drifted
        assert (d.overlap, d.largest_move, d.decision_changes, d.ndcg_drop) == (1, 0, 0, 0)


@pytest.mark.parametrize(
    "overrides",
    [
        {"w_must": 0.20, "w_nice": 0.15, "w_exp": 0.20, "w_sem": 0.45},
        {"w_must": 0.15, "w_nice": 0.45, "w_exp": 0.20, "w_sem": 0.20},
        {"hire_threshold": 0.95},
    ],
)
def test_changed_settings_drift(frozen, overrides):
    assert any(d.drifted for d in check(frozen, **overrides))


def test_changed_similarities_drift(frozen):
    cases, snapshot = frozen
    flipped = {
        case: {cid: 1 - s for cid, s in sims.items()}
        for case, sims in snapshot.similarities.items()
    }
    changed = snapshot.model_copy(update={"similarities": flipped})
    assert any(d.drifted for d in check((cases, changed)))


def test_saved_baseline_matches_the_shipped_settings(frozen):
    assert drift.build_baseline(*frozen, Settings(_env_file=None)) == drift.load_baseline(), (
        "evals/baseline.json is stale; run: .venv/bin/python scripts/evaluate.py --write"
    )


def test_startup_check_warns_only_on_drift(caplog):
    caplog.set_level(logging.WARNING, logger="matcher.drift")
    assert drift.check_at_startup(Settings(_env_file=None)) is False
    assert not caplog.records
    assert drift.check_at_startup(Settings(_env_file=None, hire_threshold=0.95)) is True
    assert "event=ranking_drift outcome=drifted case=" in caplog.text


def test_startup_survives_missing_eval_files(caplog, monkeypatch):
    def missing():
        raise FileNotFoundError

    monkeypatch.setattr(drift, "load_baseline", missing)
    assert drift.check_at_startup(Settings(_env_file=None)) is None
    assert "outcome=skipped error=FileNotFoundError" in caplog.text
