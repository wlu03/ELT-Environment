# DuckDB harness shortlist

Each client lives in its own `agents/<agent-id>/run.py`. Launch through the
evaluator so the worker mounts that script and [duckdb_client.py](duckdb_client.py)
read-only inside the solver container. The images supply the client dependencies.
Changing a runner or the shared helper does not require rebuilding the images.

The shortlist solvers run in the same private DuckDB task environment as the
existing SWE-agent, OpenHands, and Claude Agent SDK solvers. The task sources,
Airbyte gateway, artifact collection, and benchmark graders stay the same.
`codex-cli` runs the CLI. The `codex` runner uses the OpenAI Agents SDK.
See [submission and recovery](../../docs/harness-tax.md#submission-and-recovery)
for how each runner handles a reply with no tool call.

| `--agent` | Pinned implementation | Model transport |
| --- | --- | --- |
| `pi` | Pi 1.8.0, read/write/edit/bash | Chat Completions |
| `mini-swe` | mini-SWE-agent 2.4.6, Bash only | Chat Completions |
| `opencode` | OpenCode 2.4.6, direct shell/file tools | Chat Completions |
| `codex-cli` | Codex CLI 0.175.0 with ordinary JSON shell tools | Responses |
| `deep-agents` | Deep Agents 0.7.46 with context offloading and no subagents | Chat Completions |
| `minimax-code` | MiniMax Code 0.8.5 with the headless CLI and programmatic tool calling | Chat Completions |

## Build and verify

From the `ELT-Environment` root, with the existing `elt-swe-duckdb` image built:

```bash
docker build -t elt-duckdb-shortlist:20261208 -f agents/common/Dockerfile agents
docker build -t elt-minimax-code-duckdb:0.8.5 agents/minimax-code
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
.venv/bin/python runtime/elt_bench_evaluation.py \
  --agent deep-agents --model inkling-mini --task-id trains \
  --output .state/deep-agents-inkling-mini-pilot

.venv/bin/python runtime/elt_bench_evaluation.py \
  --agent minimax-code --model inkling-mini --task-id trains \
  --output .state/minimax-code-inkling-mini-pilot
```

`--model inkling-mini` is Inkling 2 Mini. `--model inkling` is Inkling 2 Small.
The coordinator chooses the real checkpoint and applies the context and model
call limits. `elt-inkling` is only the client-side model name. All requests,
including summary requests, go through the same bridge. Worker traces are
written to the attempt's private `worker.log`.

Deep Agents keeps context files and full oversized command logs outside the
submission tree, with a virtual `/elt-context/` path for retrieval. Its
harness profile excludes the summarization middleware.
OpenCode uses only the direct shell and file tools, a fixed session title,
and disables automatic and background compaction. The Codex CLI uses a custom provider model alias
without provider-specific freeform patches or server-side compaction.

MiniMax Code uses an attempt-local provider profile and the ELT relay token.
The CLI applies the evaluator's context and step limits and verifies the
provider and model recorded in its JSON result. `--model inkling-mini` selects
the coordinator's free Inkling 2 Mini checkpoint.
[MiniMax Code release](https://github.com/MiniMax-AI/minimax-code/tree/v0.8.5)
