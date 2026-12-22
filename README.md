# MCP Filesystem Agent

Extends the "Agentic Profile Matching" agent by replacing its direct
filesystem calls with a standalone **MCP (Model Context Protocol) server**.
The LangGraph agent is an MCP client: it reaches files only over JSON-RPC 2.0.

## Architecture

```
                 matching_agent.py (LangGraph agent, MCP client)
                      |                              |
                      | JSON-RPC 2.0 over stdio      | JSON-RPC 2.0 over stdio
                      v                              v
        filesystem_mcp_server.py        candidate_db_mcp_server.py (bonus)
                      |                              |
                      v                              v
             resumes/ (sandbox)               screenings.db (SQLite)
```

The agent's state machine is in [diagrams/state_machine.mmd](diagrams/state_machine.mmd)
and the message sequence in [diagrams/workflow.mmd](diagrams/workflow.mmd).
Paste either into https://mermaid.live to view it.

## Setup

Python 3.10 or newer.

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Put a Groq key (from https://console.groq.com/keys) in `.env`. It is the only key needed:

```
GROQ_API_KEY=your_key
```

The agent uses the first chat key it finds:

| Key | Default model | Change it with |
|---|---|---|
| `GROQ_API_KEY` | `openai/gpt-oss-120b` | `GROQ_MODEL` |
| `OPENROUTER_API_KEY` | `openrouter/free` | `OPENROUTER_MODEL` |
| `GEMINI_API_KEY` | `gemini-3.8-flash` | `GEMINI_MODEL` |

Resume embeddings are computed on your computer with `all-MiniLM-L6-v2`, which
ChromaDB downloads on first use (about 80 MB). Set `COHERE_API_KEY` to use
Cohere's embeddings instead.

## Run

```bash
python matching_agent.py              # uses resumes/jd_01.txt
python matching_agent.py jd_02.txt    # any job description in resumes/
```

The agent starts both MCP servers itself. Resumes and job descriptions both go
in `resumes/`. The agent indexes new and changed resumes on its own, including
ones added while it is running.

After the first ranking, type things like `compare the top 2`, `why did X rank
higher`, `also require Docker`, `search again`, or `done`.

To test without any API key:

```bash
python -m unittest -v     # end-to-end tests against the real MCP servers
python test_client.py     # calls the filesystem server and prints the replies
npx -y @modelcontextprotocol/inspector python filesystem_mcp_server.py   # browser UI, needs Node.js
```

## Filesystem MCP server

### Tools and resources

| Milestone 1 tool | MCP tool | MCP resource |
|---|---|---|
| Read a file | `read_file` | `resumes://{filename}` |
| List files | `list_files` | `resumes://list` |
| Search in a file | `search_in_file` | `search://{filename}/{keyword}` |
| Write a file | `write_file` | none: MCP resources are read-only. A new top-level file becomes a `resumes://` resource |

New in this milestone:

- `watch_directory` reports files added, modified or removed since the last
  call. With `timeout_seconds` it waits until something changes. It also sends
  a `notifications/resources/list_changed` message.
- `batch_process` reads many files concurrently, from a list or a directory,
  with an optional keyword search. One bad file does not stop the rest, and
  progress notifications are sent as files finish.

Resource discovery uses the standard methods: `resources/list` returns one entry
per readable file in the root, and `resources/templates/list` returns the two
URI patterns. `config://server` shows the active configuration.

### Errors

A failed tool call returns `isError: true` with
`{"success": false, "status": 404, "code": "NOT_FOUND", "error": "..."}`.

| Status | Meaning |
|---|---|
| 200 / 201 / 207 | Success / file created / batch with some failures |
| 400 | Invalid argument or path |
| 403 | Path outside the sandbox |
| 404 | File or directory not found |
| 413 | File or batch too large |
| 415 | File type not allowed |
| 422 | File is damaged or unreadable |
| 500 / 501 | Server error / optional PDF or Word library missing |

Protocol-level failures are JSON-RPC errors: `-32002` for an unknown resource,
`-32602` for an unknown tool or a refused resource, `-32603` for an internal error.

### Configuration

Optional environment variables. The agent passes them on to the server.

| Variable | Default | Purpose |
|---|---|---|
| `FS_MCP_ROOT` | `resumes` next to the server | Sandboxed root directory |
| `FS_MCP_MAX_FILE_SIZE` | `5242880` (5 MB) | Largest file to read or write |
| `FS_MCP_ALLOWED_EXTENSIONS` | `.txt,.pdf,.docx` | File types that can be read |
| `FS_MCP_WRITABLE_EXTENSIONS` | `.txt,.md,.json,.csv` | File types that can be written |
| `FS_MCP_MAX_BATCH_SIZE` | `100` | Most files per `batch_process` call |
| `FS_MCP_BATCH_WORKERS` | `8` | Files read at the same time |

## Candidate database MCP server (bonus)

A second server that remembers screening results in SQLite. The agent looks up
each candidate's earlier results before writing reports (`get_candidate_history`)
and saves each round's verdicts (`save_screening`). `screenings://recent` lists
the latest 50. Set `CANDIDATE_DB_PATH` to move the database file. If this server
reports an error, the agent prints it and carries on.

## Project layout

```
├── filesystem_mcp_server.py     # Part A: filesystem MCP server
├── matching_agent.py            # Part B: LangGraph agent, MCP client
├── candidate_db_mcp_server.py   # Part B bonus: second MCP server
├── llm_config.py                # chat model and embeddings
├── rag_engine/                  # resume index and ranking (Milestone 2)
├── file_assistant/              # original Milestone 1 tools, no longer used
├── diagrams/                    # state machine and sequence diagrams
├── tests/                       # automated end-to-end tests
├── test_client.py               # small manual client
├── test_scenarios.md            # what is tested, and how
└── resumes/                     # the server's sandboxed root
```

## Limits

- `watch_directory` polls the folder rather than using operating system file events.
- Resumes need `SKILLS` and `EXPERIENCE` headings on their own lines. Other files
  are treated as "not a resume" and are not ranked.
