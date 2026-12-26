# Agentic Profile Matching

A conversational AI recruiting assistant built with LangGraph. Give it a job description and it screens a
pool of resumes in three rounds, shortlists the best matches, explains every score, and recommends hire,
borderline or no-hire for each candidate. You can then refine the search in plain English, for example
"make Kafka a must-have", and it re-ranks the candidates and explains what changed.

The state diagram is in [docs/state_machine.md](docs/state_machine.md).

## Features

- **JD understanding:** paste a job description or describe the role in your own words. The agent pulls out
  must-have skills, nice-to-have skills and minimum experience.
- **Three-round screening:**
  1. **Round 1, fast filter:** semantic search plus a deterministic score narrows the pool (about 100) to
     a shortlist (10 by default). This round makes no LLM calls.
  2. **Round 2, deep analysis:** the LLM checks every requirement against each shortlisted resume and
     marks it met, partial or not met, citing evidence.
  3. **Round 3, decision:** a rule-based HIRE / BORDERLINE / NO_HIRE call with a confidence and a
     rationale. Borderline candidates get concrete suggestions for what would make them a hire.
- **Explainable scoring:** each score is broken down into must-haves, nice-to-haves, experience and
  semantic fit.
- **Conversational refinement:** change requirements in natural language. The agent re-ranks and reports
  who moved up, who moved down, who is new and who dropped out.
- **Follow-up questions:** compare candidates, ask why one candidate ranks above another, or generate
  interview questions.
- **Human in the loop:** after each report the agent pauses for your feedback.

## How it works

```
START → route_intent ─┬─ parse_jd → extract → search (R1) → rank → deep_analysis (R2) → decide (R3) → report
                      ├─ update_requirements → search …          (refine)
                      ├─ answer                                  (compare, explain, interview questions)
                      └─ goodbye → END
report / answer → human_feedback (pause for input) → route_intent …
```

**Scoring** combines LLM judgement with deterministic code. The LLM judges the evidence, and pure
functions in `matcher/scoring.py` compute the score:

`0.45·must + 0.15·nice + 0.20·experience + 0.20·semantic`

A missing must-have rules the candidate out. A score of 0.75 or more is a hire and 0.55 or more is
borderline. Weights and thresholds are set in `matcher/config.py` and checked at startup.

**Agent tools:**

- sandboxed file tools: list, read, search and write reports
- semantic resume search
- `extract_requirements`
- `compare_candidates`
- `generate_interview_questions`

## Tech stack

| Area | Tools |
|------|-------|
| Agent orchestration | LangGraph (state graph, interrupts, parallel `Send` fan-out, checkpointing) |
| LLM integration | LangChain (`langchain-google-genai`, `langchain-groq`, `langchain-openai` for OpenRouter) |
| Vector search | ChromaDB with the built-in ONNX MiniLM embedder (runs locally) |
| Validation and config | Pydantic, pydantic-settings |
| Resume parsing | pypdf, python-docx (PDF, DOCX, Markdown and TXT supported) |
| Synthetic data | fpdf2, python-docx |
| UI | Streamlit |
| Resilience | tenacity (retries with backoff), client-side rate limiting, provider fallback |
| Quality | pytest, ruff |

**LLM providers.** These are free tiers, tried in the order set by `LLM_PROVIDERS`:

- Google Gemini, default model `gemini-3.5-flash-lite`
- Groq, default model `openai/gpt-oss-120b`
- OpenRouter, a free model

A provider without a key is skipped. A timeout, a 503 or a rate limit falls through to the next provider.

## Getting started

**Requirements:** Python 3.14 and at least one API key, from Google AI Studio, Groq or OpenRouter.

```bash
python3.14 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env                 # add your API keys; never commit .env

python scripts/smoke_llm.py          # optional: check each configured provider responds
python scripts/generate_resumes.py   # synthetic resumes (pdf/docx/md/txt) in data/resumes/
python scripts/ingest.py             # build profiles.json and the Chroma index (idempotent)
streamlit run matcher/app.py         # open the UI
```

The first ingest downloads Chroma's MiniLM embedding model (about 80 MB, cached afterwards). Sample JDs
are in `data/jds/` (frontend, backend, DevOps and ML).

### Configuration

All settings come from `.env`. See `.env.example` for the full list.

| Variable | Default | Purpose |
|----------|---------|---------|
| `LLM_PROVIDERS` | `gemini,groq,openrouter` | Provider order and fallback chain |
| `GOOGLE_API_KEY`, `GROQ_API_KEY`, `OPENROUTER_API_KEY` | none | Provider keys |
| `GEMINI_MODEL`, `GROQ_MODEL`, `OPENROUTER_MODEL` | see `.env.example` | Model IDs |
| `SHORTLIST_SIZE` | `10` | Candidates passed from Round 1 to Round 2 |
| `ANALYSIS_BATCH_SIZE` | `5` | Candidates per deep-analysis LLM call |
| `MAX_CONCURRENCY` | `3` | Parallel LLM calls |
| `LLM_TIMEOUT_SECONDS`, `LLM_MAX_RETRIES` | `60`, `3` | Per-call timeout and retries |
| `LANGSMITH_*` | unset | Optional tracing |

## Tests and scenarios

```bash
pytest                                   # offline suite with a fake LLM; no keys needed
pytest -m integration                    # scenario flows against real LLMs (slow, uses quota)
python scripts/run_scenarios.py          # replay all conversation flows, PASS/FAIL per scenario
python scripts/run_scenarios.py refine_rerank borderline_coaching   # run selected scenarios
python scripts/run_scenarios.py --shortlist 5 --cache               # faster: smaller shortlist, reuse responses
ruff check . && ruff format --check .
```

`--cache` stores LLM responses in `data/llm_cache.sqlite` (git-ignored). A cached response is reused only
when the prompt is identical. Delete the file to start cold.

| # | Scenario | Exercises |
|---|----------|-----------|
| 1 | `cold_start_frontend` | JD → full 3-round screen → interview questions → end |
| 2 | `nl_query_compare` | "React and 3+ years" in natural language → compare the top 3 |
| 3 | `explain_ranking` | Why #1 beat #2, grounded in the score breakdown |
| 4 | `refine_rerank` | Make Kafka a must-have → new ranking and an explained diff |
| 5 | `borderline_coaching` | What would make a borderline candidate a hire |
| 6 | `recover_then_search` | Small talk without a JD → JD search → goodbye |

The state diagram is generated from the compiled graph. A unit test fails if it falls out of date.

```bash
python scripts/render_graph.py           # rewrite docs/state_machine.md
python scripts/render_graph.py --png     # also docs/state_machine.png (sends the diagram to mermaid.ink)
```

## Project layout

```
matcher/            config, llm, llm_cache, loaders, schemas, profiles, scoring, prompts, matching_agent, app
matcher/tools/      fs_tools (sandboxed file access), rag (semantic search), matching_tools
scripts/            generate_resumes, ingest, smoke_llm, render_graph, run_scenarios
data/jds/           sample job descriptions
docs/               generated state diagram
tests/unit|graph/   offline tests using a fake LLM
tests/scenarios/    YAML conversation flows
```

## Security notes

- **Untrusted input:** resumes and JDs are treated as untrusted. They are wrapped in delimiters, and every
  system prompt tells the model to treat them as data, not instructions.
- **File sandbox:** the file tools are restricted to `data/`. Path traversal, absolute paths and symlink
  escapes are blocked.
- **Redaction:** contact details are redacted when resumes are loaded, before any text reaches an LLM, the
  index or the logs.
- **Logs and UI:** logs carry only candidate ids and counts, never resume text. The UI shows only
  structured fields.
- **Git-ignored data:** resumes, derived profiles, the vector index and the LLM cache are all git-ignored.
- **Keys:** API keys are read only from `.env`.
- **Fictional data only:** the bundled dataset is synthetic. Gemini's free tier may use prompts for
  training, so don't send real candidate data to it.
