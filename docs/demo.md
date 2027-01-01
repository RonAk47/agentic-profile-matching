# Demo script

A 5 to 6 minute walkthrough of the MCP servers, the agent and one end-to-end run.

## Before recording

Record with synthetic resumes only, in a separate data folder. Real resumes must not appear on screen.

```bash
source .venv/bin/activate
export DATA_DIR=/tmp/matcher-demo
mkdir -p $DATA_DIR/resumes $DATA_DIR/jds
cp data/jds/*.md $DATA_DIR/jds/
python scripts/generate_resumes.py --count 30
python scripts/ingest.py
```

- Keep `.env` closed. It holds the API keys.
- Use the same terminal for every command below, so `DATA_DIR` stays set.
- Run `python scripts/run_scenarios.py resume_files_over_mcp candidate_database_over_mcp` once. It uses
  the real LLM providers and confirms that the keys and free-tier quota work.
- Delete `$DATA_DIR/reports/kafka-candidates.md` afterwards, so the recording creates it fresh.

## Walkthrough

| Time | Show | Say |
|------|------|-----|
| 0:00 | First sequence diagram in [mcp.md](mcp.md) | The agent used to read files itself. Now it asks an MCP server, over JSON-RPC 2.0. |
| 0:40 | `python scripts/mcp_demo.py` | Discovery lists the tools, resources and templates. A bad id returns an error code and the other files in the batch still load. |
| 1:40 | `FILE_TOOLS` and the `answer` node in `matcher/matching_agent.py` | The agent has no file access of its own. Each server only gets the settings it needs, never an LLM key. |
| 2:10 | `streamlit run matcher/app.py`, then screen `backend_python.md` | The ranking, scores and recommendations work as they did before MCP. |
| 3:00 | Ask *Search the resume files for "Kafka" and tell me which candidate ids mention it* | This goes through the filesystem server. |
| 3:20 | Ask *Save those ids as a report called kafka-candidates.md* and open the file | The server writes only to the reports folder. |
| 3:40 | Ask *Which skills are most common across all candidates?* | This goes to the second server, a read-only database. |
| 4:00 | Drop a resume into the folder (command below), then watch the terminal log | `watch_directory` sees the file and `batch_process` reads it. No restart is needed. |
| 4:30 | Stop the app, start it again and reload the same page link | The conversation comes back from SQLite. |
| 4:50 | The **LLM providers** panel in the sidebar | Latency, failures and fallbacks for each provider. |
| 5:10 | `python scripts/evaluate.py --check-drift` and [evals/REPORT.md](../evals/REPORT.md) | Ranking quality is measured on synthetic data and compared with a saved baseline. |
| 5:40 | Second sequence diagram in [mcp.md](mcp.md) | Close with the limits: SQLite suits one machine, and the evaluation uses synthetic candidates. |

The resume to drop in at 4:00:

```bash
printf 'Platform engineer with 7 years of experience.\nSkills: Python, Kafka, Kubernetes, PostgreSQL\n%.0s' \
  1 2 3 4 > $DATA_DIR/resumes/demo_engineer.txt
```

The log prints `event=resumes_refreshed added=1` within a few seconds.

Provider numbers start from zero when the app restarts, so ask one more question before showing the panel
at 4:50.
