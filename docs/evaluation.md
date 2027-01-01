# How ranking quality is measured

Current numbers: [evals/REPORT.md](../evals/REPORT.md). Reproduce them with
`.venv/bin/python scripts/evaluate.py` (no API keys, no LLM calls).

## Method

- **Data**: the 90 synthetic resumes and four jobs in `evals/cases.json`. Parsed profiles and
  similarities are frozen in `evals/snapshot.json`, so results repeat exactly. No real resume is in it.
- **Labels**: a rubric per job, applied to the facts the resume generator wrote, not to our parser's
  output or our score. 3 = meets everything, 2 = one shortfall, 1 = more than one, 0 = lacks the core
  skill or role, or only lists keywords.
- **Ranking**: NDCG@10 and precision@10. Few candidates are relevant (2 to 6 per job), so compare
  precision with the best possible value printed next to it.
- **Calibration**: each decision carries a confidence. Grade 3 should be HIRE, 2 BORDERLINE, 1 and 0
  NO_HIRE. Brier and ECE compare the confidence with how often the decision was right. Most candidates
  are easy rejections, so the shortlist row is the one to read.

`tests/unit/test_evaluation.py` fails when NDCG, precision, Brier or ECE gets worse than a fixed floor.

## What it changed

**Everyone now gets a similarity.** The agent used to keep the 20 nearest resumes and score the rest as
zero similarity, which pushed good candidates out of the shortlist.

| Job | NDCG@10 before | after |
|---|---|---|
| backend_python | 0.816 | 1.000 |
| devops_aws | 0.844 | 0.831 |
| ml_engineer | 1.000 | 1.000 |
| senior_frontend_react | 1.000 | 1.000 |
| **mean** | **0.915** | **0.958** |

Shortlist decision accuracy fell from 0.825 to 0.750. Three weak candidates had been rejected only
because their similarity was wrongly zero; they now come out as BORDERLINE.

**The confidence penalty for a missing LLM analysis was removed.** Each option was scored on the 40
shortlist decisions; the fitted ones were trained on three jobs and tested on the fourth.

| Confidence | Brier | ECE |
|---|---|---|
| with the 0.2 penalty (before) | 0.268 | 0.317 |
| constant base rate | 0.209 | 0.200 |
| **no penalty (now)** | **0.193** | **0.127** |
| Platt scaling | 0.210 | 0.168 |
| isotonic regression | 0.300 | 0.280 |

The fitted maps do not beat a constant, so none is used.

## Limits

- Synthetic resumes and our own rubric: this catches regressions, it does not show accuracy on real hiring.
- Four jobs and 40 shortlist decisions is a small sample. The penalty was dropped after looking at these
  same jobs, so its improvement is not held-out evidence.
- Decisions are measured without LLM analysis. Confidence with an analysis is not calibrated.
- The system is still slightly under-confident. Nine of its ten wrong shortlist decisions are BORDERLINE
  where the rubric says NO_HIRE; the tenth is HIRE where it says BORDERLINE.
- A requirement cannot say "FastAPI or Django", so the backend job asks for FastAPI while the rubric
  accepts either.

## Ranking drift

`evals/baseline.json` stores the top 10, their decisions and NDCG for each job.

| Check | Catches |
|---|---|
| App startup, log line `event=ranking_drift` | weights or thresholds changed in `.env` |
| `scripts/evaluate.py --check-drift` | changed scoring code, for CI (exit code 1) |
| `scripts/evaluate.py --check-drift --live` | changed embeddings, index or parsed profiles |

A job has drifted when more than one candidate left the top 10, someone moved more than two places, any
decision changed, or NDCG fell by more than 0.02. After an intended change, run `--write` and
review the new baseline in the pull request.
