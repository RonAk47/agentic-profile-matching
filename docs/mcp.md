# MCP servers and client

The agent does not open files itself. It talks to two local servers over the Model Context Protocol
(JSON-RPC 2.0 on stdin and stdout):

| Server | Code | Used for |
|---|---|---|
| `resume-filesystem` | `matcher/filesystem_mcp_server.py` | Resumes, reports, folder watching, bulk reads |
| `candidate-database` | `matcher/candidate_db_mcp_server.py` | Read-only queries on candidate profiles (SQLite) |

`matcher/mcp_client.py` starts each server as a child process on first use, and starts it again if it
dies. The server gets storage settings only, never the LLM keys.

## How a question is answered

```mermaid
sequenceDiagram
    actor U as Recruiter
    participant A as LangGraph agent
    participant L as LLM
    participant F as resume-filesystem
    participant D as candidate-database

    U->>A: Who knows Kafka? Save a note.
    A->>F: initialize, tools/list
    A->>D: initialize, tools/list
    A->>L: question and tool schemas
    loop up to 4 steps
        L-->>A: tool call
        alt file tool
            A->>F: tools/call search_files, read_resume, write_report
            F-->>A: result, or isError with error_code
        else database tool
            A->>D: tools/call query_candidates, skill_statistics
            D-->>A: result, or isError with error_code
        end
        A->>L: tool result
    end
    L-->>A: answer
    A-->>U: answer, then pause for feedback
```

Only the `answer` node calls MCP tools. Screening a job description uses the profiles and the vector
index, which the next flow keeps up to date. The full state machine is in
[state_machine.md](state_machine.md).

## How a new resume is picked up

```mermaid
sequenceDiagram
    participant W as Background watcher
    participant F as resume-filesystem
    participant S as Profiles, Chroma, candidate DB

    loop while the app runs
        W->>F: tools/call watch_directory (cursor)
        F-->>W: added, changed, removed, new cursor
        opt something changed
            W->>F: resources/read resumes://index
            W->>F: tools/call batch_process (ids)
            F-->>W: one result or error per file
            W->>S: update all three
        end
    end
```

The watcher has its own connection, so a long wait never blocks a chat. New resumes get a rule-based
profile at once. Run `python scripts/ingest.py --llm` for LLM-extracted ones.

## Tools

| Server | Tool | What it does | Given to the LLM |
|---|---|---|---|
| `resume-filesystem` | `list_resumes` | Ids, types and sizes | yes |
| `resume-filesystem` | `read_resume` | Text of one resume, contact details redacted | yes |
| `resume-filesystem` | `search_files` | Keyword search across resumes | yes |
| `resume-filesystem` | `write_report` | Writes one `.md` or `.json` file in `data/reports/` | yes |
| `resume-filesystem` | `batch_process` | Reads many resumes at once. A bad file does not fail the rest | no |
| `resume-filesystem` | `watch_directory` | Waits for added, changed or removed resumes | no |
| `candidate-database` | `query_candidates` | Filters candidates by skills, years and more | yes |
| `candidate-database` | `skill_statistics` | How common each skill is | yes |

`batch_process` and `watch_directory` stay out of the chat because a turn should not block or read in
bulk.

`watch_directory` is a long poll. Call it with the `cursor` from the last reply and it returns as soon as
something changes, or with `timed_out` set. A file still being copied is reported as `pending` until its
size settles.

## Resources

| Server | URI | Content |
|---|---|---|
| `resume-filesystem` | `resumes://index` | All resumes |
| `resume-filesystem` | `resumes://candidate/{candidate_id}` | One resume |
| `resume-filesystem` | `resumes://search/{query}` | Search results |
| `resume-filesystem` | `reports://file/{filename}` | One saved report |
| `resume-filesystem` | `config://server` | Limits in force, with no paths or secrets |
| `candidate-database` | `candidates://summary` | Counts for the whole pool |
| `candidate-database` | `candidates://profile/{candidate_id}` | One profile |

Discovery uses the standard `tools/list`, `resources/list` and `resources/templates/list`.

## Errors

| `error_code` | JSON-RPC code | Meaning |
|---|---|---|
| `invalid_input` | -32602 | Bad argument or limit exceeded |
| `not_found` | -32002 | No such resume, report or candidate |
| `unreadable_document` | -32603 | The file exists but could not be parsed |
| `internal` | -32603 | Anything else. Details go to the server log, not the caller |

As MCP requires, a failing tool returns a normal result with `isError: true`, and the code is in
`_meta.error_code`. A failing resource returns a JSON-RPC error with the code in `data.error_code`.
Broken JSON and unknown methods get the standard -32700, -32600 and -32601.

## Run and inspect

```bash
python scripts/mcp_demo.py                    # tour of both servers, needs no API key
python -m matcher.filesystem_mcp_server       # start one by hand, it waits for JSON-RPC on stdin
python -m matcher.candidate_db_mcp_server
npx @modelcontextprotocol/inspector .venv/bin/python -m matcher.filesystem_mcp_server
```

The last line opens the official MCP Inspector, which needs Node.js. Limits and timeouts are set in
`.env`, see [.env.example](../.env.example). Security notes are in [security.md](security.md).

## Limits

- stdio only, so the servers run on the same machine as the app. Serving over HTTP would need login first.
- JSON-RPC batch arrays are refused. The current MCP version dropped them.
- A call that times out in the client may still finish on the server. The client then sends a
  ping, and replaces the server if that gets no answer.
- After a server restart old cursors are unknown, so the watcher does a full comparison instead.
