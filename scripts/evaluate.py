"""Measure ranking quality and confidence calibration. No LLM calls.

.venv/bin/python scripts/evaluate.py             # frozen snapshot, shipped settings
.venv/bin/python scripts/evaluate.py --live      # current index, profiles and .env settings
.venv/bin/python scripts/evaluate.py --write     # also save evals/REPORT.md
.venv/bin/python scripts/evaluate.py --refreeze  # rebuild evals/snapshot.json
    .venv/bin/python scripts/evaluate.py --check-drift [--live]  # exit code 1 on drift
"""

import argparse
import json
import sys

from matcher.config import Settings, get_settings
from matcher.drift import BASELINE_PATH, build_baseline, compare, load_baseline
from matcher.evaluation import (
    EVALS_DIR,
    EvalCase,
    Snapshot,
    build_snapshot,
    evaluate,
    load_cases,
    load_snapshot,
    render_markdown,
)
from matcher.matching_agent import search_query
from matcher.profiles import load_profiles
from matcher.tools.rag import ResumeIndex

REPORT_PATH = EVALS_DIR / "REPORT.md"


def live_snapshot(cases: list[EvalCase], settings: Settings) -> Snapshot:
    manifest = json.loads((settings.data_dir / "synthetic_manifest.json").read_text())
    profiles = load_profiles(settings.profiles_path)
    index = ResumeIndex(settings)
    snapshot = build_snapshot(
        cases, manifest, profiles, lambda req: index.similarities(search_query(req))
    )
    if len(snapshot.facts) < len(manifest["candidates"]):
        raise SystemExit("Some synthetic resumes are not ingested; run scripts/ingest.py first.")
    return snapshot


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--live", action="store_true", help="use the current index and settings")
    parser.add_argument("--write", action="store_true", help="save the report and baseline")
    parser.add_argument("--refreeze", action="store_true", help="rebuild evals/snapshot.json")
    parser.add_argument("--check-drift", action="store_true", help="compare with the baseline")
    args = parser.parse_args()
    if args.check_drift and (args.write or args.refreeze):
        parser.error("check drift first, then save a new baseline in a separate run")
    if args.live and args.write:
        parser.error(
            "the saved report and baseline always describe the frozen snapshot; drop --live"
        )

    cases = load_cases()
    # The saved report describes the shipped defaults, not one machine's .env.
    settings = get_settings() if args.live else Settings(_env_file=None)
    if args.refreeze:
        snapshot = live_snapshot(cases, settings)
        (EVALS_DIR / "snapshot.json").write_text(
            json.dumps(snapshot.model_dump(mode="json"), separators=(",", ":")) + "\n"
        )
    snapshot = live_snapshot(cases, settings) if args.live else load_snapshot()

    text = render_markdown(evaluate(cases, snapshot, settings))
    if args.write:
        REPORT_PATH.write_text(text, encoding="utf-8")
        baseline = build_baseline(cases, snapshot, settings)
        BASELINE_PATH.write_text(
            json.dumps({k: v.model_dump(mode="json") for k, v in baseline.items()}, indent=1) + "\n"
        )
    print(text)
    return check_drift(cases, snapshot, settings) if args.check_drift else 0


def check_drift(cases: list[EvalCase], snapshot: Snapshot, settings: Settings) -> int:
    drifts = compare(cases, snapshot, settings, load_baseline())
    for d in drifts:
        print(
            f"{'DRIFT' if d.drifted else 'ok':<6}{d.case_id:<24}overlap {d.overlap:.2f}  "
            f"largest move {d.largest_move}  decisions changed {d.decision_changes}  "
            f"NDCG drop {d.ndcg_drop:+.4f}"
        )
    return int(any(d.drifted for d in drifts))


if __name__ == "__main__":
    sys.exit(main())
