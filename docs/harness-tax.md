# Paired harness evaluation

| Branch | What it runs |
| --- | --- |
| `harness-tax/original-elt-bench` | The five original runtimes, copied from the committed sibling `ELT-Bench/` at `55dcefcca9e51173c7871aca84c54b09f0137091`. |
| `harness-tax/fixed-and-new` | The corrected five and five additional DuckDB clients. |

For the original five-runner control, use a separate checkout pinned to
the historical revision. This keeps the original runner files and dependencies
independent of ongoing changes on `main`.

```bash
git fetch origin harness-tax/original-elt-bench
git worktree add --detach ../ELT-Environment-control d11217e4b53de5c3a6f85384a29832fc95250541
```

The original fixed-and-new run uses **10 harnesses**.

- Fixed legacy runners: `spider`, `swe`, `openhands`, `codex` (Agents SDK), `claude`.
- New DuckDB clients: `pi`, `mini-swe`, `opencode`, `codex-cli`, `deep-agents`.

The DuckDB evaluator also supports `minimax-code` for a separate run using
the same task inputs and verifier. See the [shortlist build instructions](../agents/common/README.md).

The control retains the original bodies, configs, wrappers, and requirement
files in the five runner directories. It does not include cached Python
files, logs, or unrelated demonstration traces from ELT-Bench. The
ELT-Environment glue in both branches provides the same model bridge endpoint
structure, isolation, seeded task staging, artifact collection, and grader.
The original arm keeps historical harness behavior, including its tool-call
IDs and execution loops. Both arms adapt the destination instructions for
DuckDB. OpenHands pins the original `1.19.1` SDK and compatible
ACP and `lmnr` versions outside the imported runner files. The fixed arm uses
`1.66.0`, so its paired delta includes the SDK and transport change.

Namespace reset failures are treated as infrastructure failures in both arms
when using the ELT-Environment coordinator. Do not use standalone legacy
cloud entrypoints for the paired evaluation.

## Submission and recovery

The submission changes apply to new runs from this checkout. Keep their
results separate from the original study. The worker mounts the selected
DuckDB client and its shared helper read-only from the checkout so a new run
can reuse the pinned client images.

| Harness | Required submission | How the harness continues after a progress update |
| --- | --- | --- |
| OpenHands | A native `finish` action with a successful matching observation | Send a follow-up in the same conversation. Set its title before the first request so naming the conversation costs no model call. |
| Codex SDK | A call to the `submit` function in OpenAI Agents SDK 0.22.3 | Carry the SDK input history forward, including tool calls and results. |
| Codex CLI | A successful standalone `/tmp/elt-submit` command through `exec_command`, then a final report | Resume the exact thread ID from the attempt. Thread storage disappears with the task container. |

These runners allow up to three consecutive follow-ups without tool activity.
All requests count against the same model and time limits. Look for
`submission_continuations` and `solver_exit_status/submitted` or
`solver_exit_status/incomplete` in the task metrics. A reported blocker
can be submitted. The grader still replays saved work, including partial
work when turns run out. A submission alone earns no credit.

The bridge allows one retry per malformed or truncated response, shared
between both conditions. A discarded action never reaches the worker.
When sampling itself times out, the attempt is unscored and the usual
infrastructure retry policy applies.

Grader revision 3 ignores newly created diagnostic CSVs, text notes and
selected helper files outside the project. It still checks supplied inputs
and only collects declarative pipeline files. Spider's DuckDB instructions
now direct the agent to verify tables in place. If a 2 GiB dbt replay reports
a DuckDB memory error, the grader reloads an empty warehouse, rechecks the
source counts, and retries the same submission once at 5 GiB. SQL errors
and timeouts do not trigger this retry. Use fresh output directories for
this revision.

## Setup and run

Use the existing worktrees or check out both branches in a fresh clone. Use
one immutable ELT-Bench source and one asset directory for both. The starting
benchmark snapshot is the ELT-Bench commit in the table plus the shared
task-input patch below. Use ELT-taskgen at `45a43311e67e130f8bafd58f24dca9385bd0f53b`
and ELT-Eval at `c485a2e715bbb2557babb80b4500bd7d8baee1a4`. Pin the same
Airbyte/connector versions and DuckDB toolchain for all paired runs.

From either environment checkout, apply the patch once to a dedicated
ELT-Bench worktree at the pinned commit. This corrects an invalid YAML
description in `world_development_indicators` and the database name in
`works_cycles`. It is identical in both arms and does not change scoring.
The prepared local benchmark snapshot already has it applied.

```bash
git -C "$BENCH" apply --unidiff-zero "$PWD/docs/elt-bench-study-inputs.patch"
```

Set up the ordinary coordinator and worker environments for each checkout as
described in the root README. Reuse the same SWE-agent, Codex SDK, and Claude
SDK worker versions across arms. Keep per-arm OpenHands host and server
versions paired. From the **original** checkout, after building the common
`elt-swe-duckdb` image:

```bash
uv venv --python 3.12 .state/openhands-1.19.1
uv pip install --python .state/openhands-1.19.1/bin/python \
  -r agents/openhands/requirements.txt -c agents/openhands/constraints-1.19.1.txt
docker build -t elt-swe-openhands:1.19.1-upstream agents/openhands/elt-swe-openhands
docker build -t elt-swe-openhands:1.19.1 \
  -f agents/openhands/elt-swe-openhands/Compatibility.Dockerfile agents/openhands
docker build -t elt-openhands-duckdb:1.19.1 \
  -f agents/openhands/elt-swe-openhands/DuckDB.Dockerfile agents/openhands/elt-swe-openhands
```

On the **fixed** checkout, follow the OpenHands 1.66.0 instructions in
`agents/openhands/README.md`. The versioned images can coexist. The same
checkout has the shortlist build and smoke instructions in
`agents/common/README.md`.

Use the fixed checkout's Claude SDK pin (0.2.160) on both arms without changing
the original runner files. The tool menu, structured-output compaction, and
other reliability fixes are part of the fixed arm only.

For Inkling 2 Mini, use the same H200k-compatible bridge dependencies in both
coordinator environments. The fixed checkout locks these versions. Install the
same versions into the original checkout's coordinator when running a pair.

```bash
uv pip install --python .venv/bin/python tinker==0.38.0 tinker-cookbook==0.7.1 tml-renderers==0.4.2
```

All five legacy harnesses use the built-in DuckDB evaluator on the fixed arm.
The published original arm can pair SWE-agent, Claude, and OpenHands on
DuckDB. Pairing Codex or Spider on DuckDB requires the matching compatibility
adapter in the control checkout, with the original runner behavior intact.
Codex uses the
Agents SDK's shell and patch tools. Spider uses its existing `LOCAL_DB_SQL`
action against the attempt's DuckDB file. Both use `elt-swe-duckdb` and
connect to Tinker through the host, without a cloud warehouse or a custom
grader. Spider's cloud target is still Snowflake.

Use the same worker versions on both arms. Give `--agent-python` the path
to the selected agent's environment if it differs from the default shared
worker. The Codex worker needs `openai-agents` with native shell and patch
support and `PyYAML`. A worker for Spider's DuckDB path can be installed
without its cloud connector dependencies:

```bash
uv venv --python 3.12 .state/spider-duckdb
uv pip install --python .state/spider-duckdb/bin/python \
  docker==7.2.0 gymnasium==0.28.1 openai pandas requests PyYAML
```

Run from each worktree with the same `BENCH`, `ASSETS`, agent and task
list. Set `ARM` to `original` or `fixed` and use a fresh output directory
per repeat:

```bash
../ELT-taskgen/.venv/bin/python runtime/elt_bench_evaluation.py \
  --bench "$BENCH" --assets "$ASSETS" --agent swe --model inkling-mini \
  --task-id trains --output "$RESULTS/$ARM/swe/repeat-01"
```

For Codex or Spider, set `AGENT` to `codex` or `spider` and `WORKER` to
that agent's Python interpreter:

```bash
../ELT-taskgen/.venv/bin/python runtime/elt_bench_evaluation.py \
  --bench "$BENCH" --assets "$ASSETS" --agent "$AGENT" --agent-python "$WORKER" \
  --model inkling-mini --task-id trains --output "$RESULTS/$ARM/$AGENT/repeat-01"
```

Codex CLI (`codex-cli`) is a different harness from the Codex SDK. The five
treatment-only clients are comparisons against other harnesses, not
estimates of a paired fix effect.

## Report the effect

- Use the same grading revision on both arms. The DuckDB grader requires a
  successful development sync for each submitted connection before it replays
  the load. Its mart comparison preserves duplicate rows and literal text
  values, and compares identifiers exactly while retaining numeric measure
  tolerance. Each harness gets one retry for a malformed reply within its
  existing budget, followed by grading of the saved workspace if it cannot
  continue.
- Freeze the task roster, model checkpoint, renderer, sampling settings,
  token and turn limits, and retry rules before collecting scores. Alternate
  arms or randomize their order across matched tasks and repeat if inference is
  stochastic.
- Record both environment commits, the benchmark and taskgen commits, asset
  digests, worker versions, actual container image IDs, and each command.
  Never reuse a previous arm's attempt or output directory.
- Report fixed minus original reward within each matched task. Show EL pass
  rate, transformation score, model calls, and elapsed time separately when
  available. Pair only like-for-like attempts. Report unmatched tasks and
  unscored outcomes with their reasons, separately from graded failures.
- Describe the result as the effect of the whole harness change. Isolate
  individual bugs with a one-change ablation if claiming their separate effects.

## Warehouse replay checks

Replay the same frozen input through each warehouse, using the same logical
transformations. In DuckDB, project typed fields from the connector's JSON
`_airbyte_data` column in `<schema>._airbyte_raw_<stream>`. For example,
`human_resources` loads raw `employee`, `position`, and `location` streams
and the JSON keys preserve their source spelling.

Record both official stage grades and compare the exported marts with
`ELT-taskgen/tools/elt_bench/compare_replays.py`. Declare numeric columns from
the task schema. Use the same frozen gold set for every backend in a pair and
record differences if published vendor references disagree. The `trains`
reference covers one frozen input population across the four warehouses.
