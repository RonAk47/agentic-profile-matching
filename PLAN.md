# Agentic Profile Matching — Architecture & Implementation Plan

> Living reference document. Update the **Status** column and the **Decision Log** as phases complete.
> Scope: the assignment brief (Parts A, B, C + submission items). Not a production system, but built to production standards.

---

## 1. Goals & Non-Goals

**Goals**
- A LangGraph agent (`matching_agent.py`) that matches a job description (JD) against ~100 resumes, ranks candidates, explains its reasoning, and refines results through conversation.
- Multi-round screening (100 → 10 → deep analysis → hire/no-hire) with explainable, reproducible scores.
- A chat interface, a state-machine diagram, and 5+ scripted conversation scenarios.

**Non-Goals**
- Multi-user auth, deployment, horizontal scaling, real candidate data.
- A general-purpose ATS. We match and explain; we don't manage pipelines.

---

## 2. Key Architectural Decisions

| # | Decision | Rationale |
|---|----------|-----------|
| D1 | **Hybrid scoring: the LLM judges evidence, deterministic code computes the score.** | Rankings stay reproducible across runs, "Why did John rank higher than Jane?" is answered from a real score breakdown (not a post-hoc story), and re-ranking after a requirement change gives a diff we can trust. |
| D2 | **Pre-extract structured candidate profiles at ingest time** (skills, years, titles, education) and cache them as JSON. | Ranking 100 resumes must not mean 100 LLM calls per query. Round 1 runs on cached structure and embeddings. LLM calls go only to the top 10. |
| D3 | **One conversation = one LangGraph thread with a checkpointer**; human feedback uses `interrupt()` / `Command(resume=...)`. | Native LangGraph human-in-the-loop. State (requirements, shortlist, previous ranking) persists across turns without hand-rolled session code. |
| D4 | **Intent router at graph entry.** | One graph serves both the required linear pipeline and conversational turns (compare, explain, refine, interview questions) without re-running the whole pipeline every time. |
| D5 | **Pydantic schemas + structured output for every LLM step.** | Typed, validated contracts between nodes. Malformed output fails loudly and can be retried. |
| D6 | **Free-tier LLMs: Groq as primary, OpenRouter (`:free` models) as fallback.** Built in `llm.py` as `ChatGroq(...).with_fallbacks([ChatOpenAI(base_url=OpenRouter)])`, with model IDs from env. | Free to run. If Groq is rate-limited or down, requests fall back to OpenRouter automatically. Free model IDs change over time, so they are config, not code. Tests use a fake chat model. |
| D6a | **Designed for free-tier rate limits:** a client-side `InMemoryRateLimiter`, bounded Round 2 concurrency (`MAX_CONCURRENCY`, default 3), retry with backoff on HTTP 429, and resume text trimmed to relevant sections before LLM calls. | Free tiers cap requests and tokens per minute. Without these controls a 10-candidate deep analysis would hit 429 errors. |
| D7 | **Local vector store (Chroma, persistent) with Chroma's built-in ONNX MiniLM embeddings.** | No infrastructure and no embedding API (Groq has none). No PyTorch dependency. Works offline after the model's first download (~80 MB, cached). |
| D11 | **Multi-format resumes: `.pdf`, `.docx`, `.md`, `.txt`.** One loader (`loaders.py`) dispatches on file extension (`pypdf`, `python-docx`, plain read). | Matches the brief and real-world inputs. Text extraction is isolated, so the rest of the system sees only clean text. Out of scope: scanned PDFs (OCR). Legacy `.doc` is converted once to `.docx` (macOS `textutil`) and the original is kept in `data/originals/`. |
| D8 | **Dataset = 10 user-supplied resumes (dummy data, real-world layouts) + 90 synthetic resumes from a seeded script = 100.** | The real CVs test text extraction on real-world layouts. The synthetic set is deterministic, so tests assert on known "golden" candidates, and it fills the role families the JDs need. Unit tests use synthetic data only. |
| D12 | **Treat resumes as personal data, even though this dataset is fake.** The user confirmed the 10 supplied resumes are dummy data with fictitious details. They stay git-ignored (`data/resumes/*`, `data/originals/`, the derived `profiles.json` and index). Contact details are still **redacted at ingest** as hygiene, before text reaches any LLM, the vector index, or the logs. | It costs little and keeps the pipeline safe if real resumes are ever used. Logs reference `candidate_id`, never resume text. |
| D9 | **Resumes and JDs are untrusted input.** | Prompt-injection hygiene: content is delimited in prompts, the system prompt says to treat it as data, and FS tools are sandboxed to `data/`. |
| D10 | **Round 2 runs in parallel via LangGraph `Send` (map-reduce).** | 10 independent deep analyses: lower latency, isolated failures per candidate. Concurrency is capped by `max_concurrency` to stay within free-tier limits (D6a). |

---

## 3. Project Structure (kept deliberately flat)

```
agentic-profile-matching/
├── PLAN.md                    # this file
├── README.md                  # setup, run, demo instructions
├── pyproject.toml             # deps + ruff + pytest config
├── .env.example               # GROQ_API_KEY, OPENROUTER_API_KEY, model IDs (never commit .env)
├── data/
│   ├── resumes/               # 10 real (git-ignored) + 90 synthetic, mixed: .pdf / .docx / .md / .txt
│   ├── originals/             # untouched source files that needed conversion (git-ignored)
│   ├── jds/                   # sample job descriptions
│   └── profiles.json          # cached structured profiles (generated)
├── matcher/
│   ├── config.py              # pydantic-settings: model, weights, thresholds, paths
│   ├── logging_setup.py       # structured logging
│   ├── llm.py                 # Groq→OpenRouter fallback chain, rate limiter, retry/timeout policy
│   ├── loaders.py             # extract text from .pdf / .docx / .md / .txt
│   ├── schemas.py             # Pydantic: Requirements, CandidateProfile, CandidateScore, Report…
│   ├── profiles.py            # resume text → CandidateProfile (heuristic, optional LLM) + profile cache
│   ├── scoring.py             # deterministic scoring + ranking diff (pure functions)
│   ├── prompts.py             # all prompt templates in one place
│   ├── tools/
│   │   ├── fs_tools.py        # Milestone 1: sandboxed list/read/search/write
│   │   ├── rag.py             # Milestone 2: ingest + semantic search tool
│   │   └── matching_tools.py  # extract_requirements, compare_candidates, generate_interview_questions
│   ├── matching_agent.py      # State, nodes, graph build, checkpointer  ← assignment deliverable
│   └── app.py                 # Streamlit chat UI
├── scripts/
│   ├── generate_resumes.py    # seeded synthetic data
│   ├── ingest.py              # build profiles.json + vector index
│   ├── render_graph.py        # export state machine diagram
│   └── run_scenarios.py       # replay conversation flows from tests/scenarios
├── docs/
│   └── state_machine.md/.png  # generated diagram
└── tests/
    ├── unit/                  # scoring, schemas, fs sandbox, tools (fake LLM)
    ├── graph/                 # graph routing & state transitions (fake LLM)
    └── scenarios/             # 5+ YAML conversation flows (+ integration test, real LLM, opt-in)
```

---

## 4. Agent Design

### 4.1 State (`MatchingState`, TypedDict)

| Field | Type | Purpose |
|-------|------|---------|
| `messages` | `Annotated[list[AnyMessage], add_messages]` | Conversation history (Part A) |
| `jd_text` | `str \| None` | Raw JD or natural-language query |
| `requirements` | `Requirements \| None` | Must-have / nice-to-have skills with weights, min years, seniority, location (Part A) |
| `requirements_history` | `list[RequirementsChange]` | What changed, when, why. Drives "explain ranking changes". |
| `candidate_pool` | `list[CandidateMatch]` | Round 1 retrieval results (≤100) |
| `shortlist` | `list[CandidateScore]` | Ranked top-N with score breakdown + reasoning (Part A) |
| `previous_shortlist` | `list[CandidateScore]` | Snapshot before the last re-rank, for the diff |
| `deep_analyses` | `Annotated[list[DeepAnalysis], operator.add]` | Round 2 results (reducer collects parallel `Send` outputs) |
| `recommendations` | `list[Recommendation]` | Round 3 hire/no-hire + confidence + suggestions |
| `report` | `MatchReport \| None` | Last generated report |
| `intent` | `Intent` | Router output: `new_search \| refine \| compare \| explain \| interview \| chat \| done` |
| `errors` | `list[str]` | Non-fatal node errors shown to the user |

### 4.2 Graph

```mermaid
flowchart TD
    START([START]) --> route{route_intent}
    route -->|new_search| parse_jd[Parse JD]
    route -->|refine| update_req[Update Requirements]
    route -->|compare / explain / interview / chat| answer[Answer Query<br/>tool-calling]
    route -->|done| END([END])

    parse_jd --> extract[Extract Requirements]
    extract --> search[Search Resumes<br/>RAG + filters]
    update_req --> search
    search --> r1[Round 1: Initial Screen<br/>100 → top 10]
    r1 -->|Send ×10| r2[Round 2: Deep Analysis<br/>parallel per candidate]
    r2 --> r3[Round 3: Hire / No-Hire]
    r3 --> report[Generate Report<br/>+ ranking diff if refined]
    report --> feedback[[Human Feedback<br/>interrupt]]
    answer --> feedback
    feedback --> route
```

The required pipeline `START → Parse JD → Extract Requirements → Search Resumes → Rank Candidates → Generate Report → Human Feedback Loop → END` is the `new_search` path. "Rank Candidates" is three nodes, one per screening round (Part C).

### 4.3 Multi-Round Screening & Scoring

**Round 1, initial screen (no LLM; runs on cached profiles):**
```
score = w_must  * must_have_coverage        (0.45)
      + w_nice  * nice_to_have_coverage     (0.15)
      + w_exp   * experience_fit            (0.20)
      + w_sem   * semantic_similarity       (0.20)
knockout flag if any must-have is entirely absent → ranked below non-knockouts
```
Weights and thresholds live in `config.py`. Skills are matched through a normalisation/alias map (e.g. `reactjs → react`, `k8s → kubernetes`).

**Round 2, deep analysis (LLM, top 10, parallel):** for each requirement the LLM returns `met | partial | not_met` plus a short evidence quote from the resume. The score is then **recomputed deterministically** from those verdicts (D1). The output also has strengths, gaps, and risks.

**Round 3, recommendation:** decision rules are deterministic, and the LLM writes the rationale.
- `HIRE`: score ≥ 0.75 and no unmet must-haves
- `BORDERLINE`: 0.55–0.75, or exactly one partial must-have → **improvement suggestions** (Part C)
- `NO_HIRE`: otherwise

### 4.4 Tools

| Tool | Source | Notes |
|------|--------|-------|
| `list_resumes`, `read_resume`, `search_files`, `write_report` | Milestone 1 | Paths resolved and checked against the `data/` root (blocks path traversal). Size limits. |
| `search_resumes(query, k, filters)` | Milestone 2 | Chroma similarity + metadata filters (min years, skills) |
| `extract_requirements(jd)` | New | Structured output → `Requirements` (must vs nice-to-have) |
| `compare_candidates(candidate_ids)` | New | Side-by-side table from score breakdowns + LLM narrative |
| `generate_interview_questions(candidate_id)` | New | Targets that candidate's gaps and unverified claims |

The `answer` node is a tool-calling node bound to these tools. It answers "compare top 3", "why John > Jane" (reads both score breakdowns from state), and "interview questions for #2".

### 4.5 Iterative Refinement (Part B)
1. The user says "Make AWS a must-have and drop the Java requirement".
2. `update_requirements` applies a **structured patch** (`RequirementsPatch`: add/remove/reweight) instead of re-extracting from scratch, and appends to `requirements_history`.
3. The pipeline re-runs from `search`. `previous_shortlist` is snapshotted first.
4. `scoring.diff_rankings(old, new)` deterministically computes moved up/down, new entries, and dropped candidates, with the score deltas per component.
5. The report narrates the diff, e.g. "Priya moved from #5 to #2 because AWS is now must-have (+0.12 must-have coverage)."

---

## 5. Cross-Cutting Engineering Standards

- **Config:** `pydantic-settings`, `.env` (git-ignored), `.env.example` committed. No secrets in code or logs.
- **Errors:** LLM calls wrapped with retries + exponential backoff (`tenacity`) and timeouts. A failed Round 2 analysis for one candidate degrades to its Round 1 score with a visible warning instead of crashing the run.
- **Logging:** stdlib `logging` with a structured format; per-node start/end/duration and token usage at INFO; prompts only at DEBUG. Optional LangSmith tracing through standard env vars.
- **Validation:** Pydantic on all tool inputs and LLM outputs. Inputs are bounded (JD length, `k`, number of candidate IDs).
- **Security:** sandboxed FS, prompt-injection delimiters, synthetic data only, no PII in logs.
- **Quality gates:** `ruff` (lint + format), type hints throughout, `pytest` with a fake chat model for deterministic unit and graph tests. Real-LLM scenario tests are opt-in (`pytest -m integration`).
- **Environment:** Python **3.14** (checked: all dependencies ship ready-made packages for it. 3.15 lacks `onnxruntime`.) Setup is a standard `venv` + `pip install -e ".[dev]"`. Dependencies are pinned in `pyproject.toml`.
- **Core dependencies:** `langgraph`, `langchain`, `langchain-groq`, `langchain-openai` (OpenRouter is OpenAI-compatible), `chromadb`, `pydantic-settings`, `tenacity`, `pypdf`, `python-docx`, `fpdf2` (PDF generation), `streamlit`. Dev: `pytest`, `ruff`, `pyyaml`.

---

## 6. Implementation Phases

Each phase is small, independently testable, and has a clear exit criterion. Don't start a phase until the previous one's tests pass.

| Phase | Scope | Deliverables | Exit Criteria | Status |
|-------|-------|--------------|---------------|--------|
| **0. Scaffold** | Tooling & foundations | `pyproject.toml`, `.env.example`, `.gitignore`, `config.py`, `logging_setup.py`, `llm.py` (Groq → OpenRouter fallback + rate limiter), ruff/pytest config, git init | `pytest` runs, `ruff check` clean. A smoke script confirms both providers answer and that the chosen free models support tool calling / structured output. | ✅ |
| **1. Data & Schemas** | Domain model + dataset | `schemas.py`; `scripts/generate_resumes.py`: 90 seeded synthetic resumes (role families chosen to complement the 10 real ones) across ~6 role families with known golden and edge cases, written about 25% each as `.pdf` (fpdf2), `.docx` (python-docx), `.md`, `.txt`; 3–4 sample JDs | Generator is deterministic. Schema unit tests pass. | ✅ |
| **2. Loaders + FS Tools (M1)** | Text extraction + sandboxed file tools | `loaders.py`, `tools/fs_tools.py` | Each format round-trips: generated content → extracted text contains the expected skills. Tests cover path traversal (`../`, symlinks, absolute paths), size limits, unsupported or corrupt files. | ✅ |
| **3. RAG (M2)** | Ingestion + search | `scripts/ingest.py` (profile extraction → `profiles.json`, Chroma index), `tools/rag.py` | Golden-query tests: "React 3+ yrs" retrieves the expected golden candidates in top-k. Ingest is idempotent. | ✅ |
| **4. Matching Core** | Scoring + 3 new tools | `scoring.py` (score, knockout, diff), `matching_tools.py`, `prompts.py` | Scoring is pure and 100% unit-tested. Tools tested with fake LLM. Diff test covers up/down/new/dropped. | ✅ |
| **5. Agent Pipeline** | LangGraph linear path + 3 rounds | `matching_agent.py`: state, nodes, `Send` fan-out, report, checkpointer | Graph test: JD in → report with 10 ranked candidates + recommendations (fake LLM). Partial R2 failure degrades gracefully. | ⬜ |
| **6. Conversation Layer** | Router, HITL, refine, Q&A | `route_intent`, `human_feedback` (interrupt), `update_requirements`, `answer` node | Graph tests for every intent route. Refine produces a correct ranking diff. Multi-turn thread state persists. | ⬜ |
| **7. Chat UI** | Streamlit | `app.py`: chat, ranked table, expandable reasoning per candidate, node-progress trace | Manual run-through of all scenarios in the UI | ⬜ |
| **8. Submission** | Diagram, scenarios, docs | `render_graph.py` → `docs/state_machine.*`, 5+ YAML scenarios + runner, `README.md`, demo script outline | All scenarios pass against a real LLM. Diagram matches the code (generated, not hand-drawn). | ⬜ |

### Planned Test Scenarios (Phase 8)
1. **Cold start from JD:** paste a Senior Frontend JD → full 3-round screen → report.
2. **NL query:** "Find me candidates with React and 3+ years experience" → ranked list.
3. **Compare:** "Compare the top 3 matches side by side" → comparison table.
4. **Explain:** "Why did <A> rank higher than <B>?" → answer grounded in the score breakdown.
5. **Refine & re-rank:** "Make AWS a must-have" → new ranking + explained diff.
6. **Borderline coaching:** "What would make candidate #7 a hire?" → improvement suggestions.
7. **Interview prep:** "Generate screening questions for the top candidate" → gap-targeted questions.

### Demo Video Outline (5–6 min)
Architecture and diagram (1 min) → scenarios 1, 2, 3 (2 min) → refine + diff explanation (1.5 min) → explainability report and borderline suggestions (1 min) → tests passing (0.5 min).

---

## 7. Confirmed Constraints (2026-12-25)

1. **LLM:** free tiers only. Groq is primary and OpenRouter `:free` models are the fallback (D6, D6a). Confirmed in Phase 0: Groq `openai/gpt-oss-120b`, OpenRouter `nvidia/nemotron-3.5-super-vl:free`. Both pass chat, structured-output and tool-calling checks (`scripts/smoke_llm.py`). Re-run the smoke script if a free model is retired.
2. **Milestones 1 & 2:** built from scratch (Phases 2–3).
3. **Resumes:** generated in mixed formats, `.pdf` / `.docx` / `.md` / `.txt` (D11).
4. **UI:** Streamlit.
5. **Environment:** Python 3.14 + `venv` + `pip` (see §5).

**Known risk:** free-tier rate limits make a full 3-round screen slower (roughly tens of seconds). This is mitigated by D2 (Round 1 makes no LLM calls), D6a (throttling and fallback), and progress streaming in the UI.

---

## 8. Decision Log

| Date | Decision | Notes |
|------|----------|-------|
| 2026-12-25 | Initial architecture (D1–D10) | See §2 |
| 2026-12-25 | Groq + OpenRouter free tiers; local ONNX embeddings; multi-format resumes; Python 3.14 | D6, D6a, D7, D11; 3.15 rejected (no `onnxruntime` package) |
| 2026-12-25 | 10 user-supplied real resumes added (8 PDF, 1 DOCX, 1 DOC→DOCX); PII redaction at ingest | D8, D12. Files renamed to `firstname_lastname.ext`; the stem is the `candidate_id`. |
| 2026-12-25 | Model IDs: Groq `openai/gpt-oss-120b`, OpenRouter `nvidia/nemotron-3.5-super-vl:free` | The planned Llama 3.3 IDs returned 404 on both providers. `z-ai/glm-5.3:free` was rate-limited (429). Picked from each provider's live model list, then smoke-tested. |
| 2026-12-25 | The supplied resumes are dummy data (confirmed by the user) | D8, D12 updated; redaction kept as hygiene. Phase 0 complete. |
| 2026-12-25 | Synthetic dataset: 90 resumes (seed 42) with 17 handcrafted golden, borderline and edge cases (prompt injection, alias spellings, keyword stuffing, table layout), plus `data/synthetic_manifest.json` as ground truth; 4 JDs in `data/jds/` | D8, D11. Job durations use jittered even cuts so no job has zero length. Docx is checked for determinism at the spec level (zip timestamps vary). Phase 1 complete. |
| 2026-12-25 | Loaders and the file sandbox (M1) | D12. **Extraction:** a word-shape quality score; below 0.5 the file is flagged `low_quality_extraction` but kept (only `jatin_varlyani.pdf` is flagged, at 0.12; other resumes score ≥0.79). **Redaction:** moved into the loader so no tool ever sees raw contacts. Includes a local `NNN-NNNN` phone rule; one ISBN false positive is accepted. **Prompt injection:** resume text is wrapped in `<resume id=…>` delimiters, with any closing tags inside it escaped. **Sandbox:** paths are resolved and checked with `is_relative_to(data/)`, so `../`, absolute paths and symlink escapes are all rejected. Reports are written atomically (temp file, fsync, replace). Extractions are cached and keyed on mtime and size. **Limits in config:** file size, docx uncompressed size (zip bomb), PDF pages, text characters, report bytes, search results. **Tests:** the generator is imported from `tests/generator.py` (pytest `pythonpath=["."]`). Phase 2 complete; 143 tests pass. |
| 2026-12-25 | Profiles and RAG (M2) | D2, D7. **Profiles:** a heuristic extractor (skill lexicon, sections, date ranges with overlapping jobs merged) is the default. `ingest.py --llm` uses structured LLM output instead, but name and id always come from the file. `profiles.json` is keyed on the text sha256 plus `EXTRACTOR_VERSION`, so unchanged resumes are reused and better LLM profiles are not overwritten by a later heuristic run. **Index:** Chroma cosine collection `resumes`. It embeds the compact `profile_text` rather than raw text, because MiniLM truncates at ~256 tokens. `sync()` upserts changed resumes and deletes stale ones (idempotent). `min_years` is a metadata filter. Skills are post-filtered on canonical names, with over-fetch. **Pin:** `tokenizers<1`, because Chroma's ONNX embedder breaks on 1.x (`enable_truncation`). **Result:** all 4 golden React candidates rank in the top 8 for "React 3+ yrs". Exit codes: 1 = no resumes, 2 = some resumes failed. Comments trimmed project-wide. Phase 3 complete; 171 tests pass. |
| 2026-12-25 | Matching core: scoring, prompts and the 3 new tools | D1, D5, D9. **Scoring** is pure and deterministic: a must-have skill that falls short of `min_years` (when its years are known) gets 0.5 credit. Ranking order is knockouts last, then total descending, then id. **Round 2:** verdicts give MET 1 / PARTIAL 0.5 / NOT_MET 0. A requirement the LLM didn't assess falls back to its Round 1 hit or miss. A failed analysis keeps the Round 1 score. **Round 3:** HIRE needs no unmet *and* no partial must-haves. A lone partial must-have stays BORDERLINE even below 0.55. Confidence = 0.5 + 0.5·min(distance to nearest threshold / 0.2, 1), minus 0.2 without a usable analysis. **Tools:** a `MatchContext` is read through a callable on every call, so tools always see the current graph state. LLMs can be injected (fakes in tests) or are created lazily. Tool errors come back as text (`handle_tool_error`). The comparison table is computed in code and is authoritative; if the LLM narrative fails, a note says so and the table is still returned. `max_jd_chars` (20k) caps JD input. Phase 4 complete; 223 tests pass. |
