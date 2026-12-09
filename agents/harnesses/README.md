# DuckDB harness shortlist

The five new solvers run in the same private DuckDB task environment as the
existing SWE-agent, OpenHands, and Claude Agent SDK solvers. The task sources,
Airbyte gateway, artifact collection, and benchmark graders stay the same.
`codex-cli` is the actual CLI. It is distinct from the original `codex`
OpenAI Agents SDK runner.

| `--agent` | Pinned implementation | Model transport |
| --- | --- | --- |
| `pi` | Pi 1.8.0, read/write/edit/bash | Chat Completions |
| `mini-swe` | mini-SWE-agent 2.4.6, Bash only | Chat Completions |
| `opencode` | OpenCode 2.4.6, direct shell/file tools | Chat Completions |
| `codex-cli` | Codex CLI 0.175.0 with ordinary JSON shell tools | Responses |
| `deep-agents` | Deep Agents 0.7.46 with context offloading and no subagents | Chat Completions |

## Build and verify

From the `ELT-Environment` root, with the existing `elt-swe-duckdb` image built:

```bash
docker build -t elt-duckdb-shortlist:20261208 -f agents/harnesses/Dockerfile agents
.venv/bin/python runtime/shortlist_smoke.py
```

The smoke test uses every real client with a private bridge and scripted model
replies. Each client runs `dbt` in its task container, returns the tool result,
and submits a fixture mart for the unchanged ELT-Bench DuckDB Stage 2 check.
Deep Agents also has to retrieve an exact diagnostic beyond the shell's
output limit from the retained full log. Pass `--failure-cases` to check that
Pi's provider error fails the worker and mini-SWE records a format failure
without falsely marking it submitted.
It does not sample Inkling, start Airbyte jobs, or run training. To check one
client, pass `--agent deep-agents` (or any of the other IDs in the table).

## Run one benchmark attempt

Use the same installed task assets and Tinker configuration as other DuckDB
runs. Both `runtime/elt_bench_evaluation.py` and `runtime/duckdb_evaluation.py`
accept the agent IDs above. Select a fresh output directory for each harness.

```bash
../ELT-taskgen/.venv/bin/python runtime/elt_bench_evaluation.py \
  --agent deep-agents --model inkling-mini --task-id trains \
  --output .state/deep-agents-inkling-mini-pilot
```

`--model inkling-mini` is Inkling 2 Mini. `--model inkling` is Inkling 2 Small.
The coordinator chooses the real checkpoint and applies the context and model
call limits. `elt-inkling` is only the client-side model name. All requests,
including summary requests, go through the same bridge. Worker traces are
written to the attempt's private `worker.log`.

Deep Agents keeps context files and full oversized command logs outside the
submission tree, with a virtual `/elt-context/` path for retrieval. Its input
profile is derived from the evaluator budget so it can summarize early.
OpenCode uses only the direct shell and file tools, a fixed session title,
and no background compaction. The Codex CLI uses a custom provider model alias
without provider-specific freeform patches or server-side compaction.
