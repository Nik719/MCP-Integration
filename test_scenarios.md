# Test Scenarios

Run all of them with `python -m unittest -v`. The MCP servers are the real ones,
started as subprocesses over stdio. The LLM, the embeddings and the keyboard
input are faked, so no API key is needed. The code is in
`tests/test_mcp_integration.py`.

## Part A: filesystem MCP server

| Scenario | Request | Expected | Test |
|---|---|---|---|
| Discover tools | `tools/list` | The 6 tools | `test_discovery` |
| Discover resources | `resources/list` | `resumes://list`, `config://server` and one resource per file | `test_discovery` |
| Discover URI patterns | `resources/templates/list` | `resumes://{filename}`, `search://{filename}/{keyword}` | `test_discovery` |
| Read every listed resource | `resources/read` | Text, with accents and spaces in names intact | `test_discovery` |
| Missing or unknown resource | `resources/read resumes://nope.txt` | JSON-RPC error `-32002` | `test_resource_errors_are_jsonrpc_errors` |
| Refused resource (type, sandbox escape) | `resources/read resumes://..%2F..%2Fsecret.txt` | JSON-RPC error `-32602` | `test_resource_errors_are_jsonrpc_errors` |
| JSON-RPC 2.0 by hand | Raw lines on stdin | `jsonrpc: "2.0"`, matching `id`, either `result` or `error` | `test_raw_json_rpc` |
| Write, read back, list, search | `write_file`, `read_file`, `list_files`, `search_in_file` | Status 201, same text back, filter and match count correct | `test_read_list_write_search` |
| Missing file or directory | `read_file nope.txt` | `isError`, status 404 | `test_tool_errors_have_status_codes` |
| Path outside the sandbox | `read_file ../secret.txt`, absolute path | `isError`, status 403 | same |
| Wrong type, too large, damaged | `.exe`, over the limit, broken PDF | `isError`, status 415, 413, 422 | same |
| Bad arguments | Empty keyword, negative timeout, no batch input | `isError`, status 400 | same |
| Configuration | `FS_MCP_ROOT`, `FS_MCP_MAX_FILE_SIZE`, `FS_MCP_MAX_BATCH_SIZE` | Limits are applied | same |
| Unknown tool | `tools/call no_such_tool` | JSON-RPC error `-32602` | same |
| Watch: first call | `watch_directory` | Baseline recorded, no changes | `test_watch_directory` |
| Watch: wait for a resume | `timeout_seconds: 30`, then add a file | Returns early with the new file, sends `list_changed` | `test_watch_directory` |
| Watch: edit and delete | Change one file, delete another | Listed as modified and removed | `test_watch_directory` |
| Batch: mixed files | 1 good, 1 missing, 1 outside, 1 duplicate | Status 207, 1 succeeded, 2 failed, progress sent | `test_batch_process` |
| Batch: whole directory with keyword | `directory: ".", keyword: "python"` | Match count per file, no content | `test_batch_process` |

## Part B: agent and MCP

`test_agent_workflow` runs the whole graph once, as one conversation:

| Step | MCP calls | Expected |
|---|---|---|
| Load the job description | `read_file` | Text loaded through the server |
| Index the resumes | `watch_directory`, `list_files`, `batch_process` | Resumes indexed, job description left out |
| First round | `get_candidate_history`, `save_screening` | Candidates ranked, verdicts saved |
| User: "compare the candidates" | none | Comparison, then back to the user |
| User: "java instead", while a new resume arrives | `watch_directory`, `list_files`, `batch_process` | New resume found, ranking follows the changed requirement |
| Second round | `get_candidate_history` | First round's results come back from the database server |
| User: "done" | none | Graph ends |
| Job description does not exist | `read_file` | Run stops with a 404 message |

`test_agent_code_has_no_direct_file_access` checks that neither the agent nor
`rag_engine/` uses the old file tools or opens files itself.

## With a live model

1. `python matching_agent.py`: two or more candidates with reports and verdicts.
2. Copy a new resume into `resumes/`, then type `search again`: it is picked up.
3. Run the agent a second time: `[load_history]` reports candidates screened before.
