# Starting and comparing DuckDB agents

This is an operator guide. Keep it, the benchmark scripts, traces, expected
outputs and grading instructions outside the solver mount. The solver gets
the [workspace reference](../src/elt_environment/duckdb_start.md), the
[task instruction](../src/elt_environment/agent_worker.py), the public
task inputs and scoped development services.

## Choose the run

| Workload | Launcher | Solver choices | Feedback |
| --- | --- | --- | --- |
| 100 published ELT-Bench tasks on DuckDB | `runtime/elt_bench_evaluation.py` | All 11 below | Standard |
| Generated full-pipeline tasks on DuckDB | `runtime/duckdb_evaluation.py` | All 11 below | Standard or `--agent-feedback` |
| Native cloud warehouses | [Cloud runners](../agents/README.md#cloud-runners) in this repository | Codex SDK, Claude, OpenHands, SWE | Separate cloud setup and evaluator |

Run the commands below from `ELT-Environment/`. Keep the sibling ELT-taskgen
and ELT-Bench trees available. Use the Environment interpreter for
both DuckDB launchers and the coordinator. The worker interpreters depend
on the client as shown below. Spider also imports its Snowflake client on DuckDB runs.
Check the [installation and image instructions](../README.md#duckdb-development-target)
and the [tested benchmark revision, task patch and Airbyte requirements](../README.md#inkling-on-elt-bench).
The historical snapshot is sufficient for DuckDB. Standalone cloud runs
require a separate compatible installation.

| `--agent` | Solver image | Host worker for a model run |
| --- | --- | --- |
| `swe` (default) | `elt-swe-duckdb` | `../elt_agent_eval_run/agentvenv/bin/python` with SWE-agent and SWE-ReX |
| `claude` | `elt-claude-duckdb` | Same path with the Claude Agent SDK |
| `openhands` | `elt-openhands-duckdb:1.66.0` | [OpenHands 1.66.0](../agents/openhands/README.md#setup) in `.state/openhands-1.66.0` |
| `codex` | `elt-swe-duckdb` | Worker with the OpenAI Agents SDK |
| `spider` | `elt-swe-duckdb` | Worker with Spider dependencies and the Snowflake connector |
| `minimax-code` | [`elt-minimax-code-duckdb:0.8.5`](../agents/harnesses/README.md#build-and-verify) | Coordinator with the client installed in the image |
| `pi`, `mini-swe`, `opencode`, `codex-cli`, `deep-agents` | [`elt-duckdb-shortlist:20261208`](../agents/harnesses/README.md#build-and-verify) | Coordinator and clients installed in the image |

Select `codex-cli` for the CLI or `codex` for the Agents SDK. Use
`--agent-python` to select the worker interpreter and `--model` for the model.
Keep the task roster, model, renderer, turn and token budgets, image
versions, feedback mode and retry policy fixed for comparative runs.
Record the revision of each checkout and the installed images with the run.

## Check the inputs and clients without inference

Start with the following offline checks. They need the local task assets.
The second command also needs the generated bundle.

```bash
.venv/bin/python runtime/elt_bench_evaluation.py --check
.venv/bin/python benchmarks/agent_inputs.py \
  --reference benchmarks/results/agent-inputs.json
```

For another generated suite, supply `--bundle /path/to/suite/bundle_duckdb`
to the second command. Omit the saved reference when auditing a different
roster. The audit expects the published 100 and a generated set of 50.
The [client tests](../benchmarks/README.md#agent-startup-and-reward-isolation)
use Docker, local scripted model responses and synthetic data. They exercise
the actual clients, tool requests, file submission and dbt. No Tinker key
or live Airbyte workspace is needed for those tests.

For an installation check with **local Airbyte and Docker**, run a smoke
test. These commands create temporary runtime resources and contact the
configured Airbyte service. Use the dedicated test installation, its scoped
gateway and the mounted DuckDB storage. The generated suite needs
`bundle_duckdb/` and a sibling `../elt_bench_gpt4o/readiness.json`.

```bash
.venv/bin/python runtime/elt_bench_evaluation.py \
  --smoke --agent swe --task-id amplitude --output .state/checks/original
suite=../ELT-taskgen/runs/new50_population_ablation_20261119/tinker_elt_environment_suite
.venv/bin/python runtime/duckdb_evaluation.py \
  --suite "$suite" --smoke --agent swe --output .state/checks/generated
```

Smoke checks use the selected solver image. They verify the mounted guide,
source startup, gateway scope, Terraform initialization and workspace plan, then
materialize and read a diagnostic dbt model. They skip model inference,
a full Terraform apply and scoring. A passing smoke test alone says nothing
about the model's ability to solve the task.

## Keep comparisons interpretable

- Choose the task list, model, tool permissions, token and time budgets,
  retry policy and success measure before looking at scores. Use the same
  selection and resource limits for each guide being compared. Record
  unavoidable client differences. A short `--limit` run is a startup
  diagnostic, since the order is deterministic and can favor some tasks.
- Develop instructions against public interfaces and synthetic fixtures.
  Keep evaluation examples, hidden outcomes and grader internals out of
  the writing process. After a revision based on observed failures, use
  untouched tasks for the next estimate of generalization. Never select
  the most favorable attempt or guide on the reporting set.
- Give each new condition a **fresh `--output` directory**. The launchers
  check existing scored summaries before provisioning a task. A missing or
  different `agent_startup` record blocks reuse. Preserve the old run for
  comparison. Each saved completion must also match the expected model,
  renderer and single task with one consistent reward. Unscored attempts
  can still be retried. The generated launcher counts only completed
  attempts for the requested models and tasks toward `--checkpoint-after`.
- The record identifies the agent, worker code, feedback mode, helper code,
  source file rules, task and tool text, the Terraform evidence check and
  both DuckDB replay implementations. The probe compares the record before
  and after execution. A change prevents publishing a new score. The record
  omits credentials. Track image digests, runtime versions and task release
  separately.
- For generated tasks, `--agent-feedback` adds `check_streams.py` and one
  instruction. It compares the public roster with applied state. All agents
  get the same standard guide and scoped runtime error messages. Keep these
  two conditions separate in any comparison.
- Keep the original business rules, models, schemas and provider declaration.
  An installation can supply scoped credentials, connector IDs and runtime
  paths. The startup check rejects extra notes and changed stream settings.
  Never store examples, traces, solutions or credentials in the guide.
- Check the staged README as well as the guide. The DuckDB installer replaces
  the cloud index and the instruction to use the raw schema. It removes
  original catalog sizes from generated source descriptions. The
  [roster check](../benchmarks/results/agent-inputs.json) verifies all 50
  schema corrections and 30 annotations across five tasks. It compares the
  remaining specification and source text with the public release. The
  release itself stays unchanged.
- Inspect message and tool differences, the released files and the expected
  control outcomes before updating a reference hash. A hash change alone
  cannot establish that a new guide is fair. Compare versions on the same
  task set and record incomplete attempts and infrastructure failures.

### Reading a partial run

In the published suite, `suite_summary.json` reports `mean_reward` for
scored tasks, `coverage` as the fraction of the full roster scored, and
`missing_tasks` for every task still without a score. The
`full_roster_mean_bounds` field uses 0 and 1 for each missing task to
show the possible range of the final mean. These bounds express missing
data. They do not quantify statistical uncertainty or impute a score.

For example, if one of four tasks has scored 1 and three are missing,
coverage is 25% and the mean can still finish anywhere from 0.25 to 1.
Report partial results with their denominators. Compare agents on the
same tasks, retain missing cases in the coverage report, and discuss any
difference in the likelihood of finishing.

## What the evidence establishes

The guide is a fixed file. The installer copies it without interpolating a
score, answer, source rows or task-specific parameters. It explains how
to reach the assigned services and where to find public requirements. The
solver still chooses the pipeline and derives the outputs. Native clients
have different tools and control protocols. SWE has an explicit submit step.
The common request checks cover the model-visible instructions before the
first tool call. Agents can subsequently read the assigned task inputs.
The scoped Airbyte API preserves the assigned workspace ID and uses a
neutral display name. Operator labels stay outside the workspace response.

The runner protects supplied files and collects pipeline source. Local
state and parsed declarations must agree with the registered connections
and their endpoints. The checker uses the applied HCL root and follows
declared local module paths in the submitted source. It treats an indexed
instance as part of its module declaration. See Terraform's
[configuration structure](https://developer.hashicorp.com/terraform/language/files)
and [resource addressing](https://developer.hashicorp.com/terraform/cli/state/resource-addressing).
It does not download modules or read a directory outside the captured files.
The private grader rebuilds the warehouse, replays the
sources and runs submitted dbt offline. Agent claims, existing tables and a
starter file alone do not establish a solution. This evidence corroborates
the submission without running untrusted Terraform on the grader. It
cannot prove the history of every resource or the provenance of every value.

The two DuckDB graders mount each completed load at a fresh path during
offline checks. A [synthetic rotation test](../benchmarks/results/warehouse-mounts.json)
found that rapid replacement at the same path could expose an earlier
file to Docker Desktop. To compare a historical run with current results,
replay the relevant submissions in a separate run using the current
grader. The test does not identify which past runs, if any, were affected.

The [synthetic controls](../benchmarks/results/reward-isolation.json)
exercise four different source values. A computed model matched all four.
A constant matched one and a prefilled development table matched none.
Only the computed model received transformation credit. The
[local Airbyte check](../benchmarks/results/agent-live-isolation.json)
also verified that a development marker disappeared and that loading
alone did not earn transformation credit.

The original 100-task suite compares one published dataset, so a memorized
answer may still match. Report that score separately from generated tasks
with independent populations. Neither scripted client checks nor those
controls measure solve rates, model neutrality or every possible shortcut.
The reward weights are unchanged. The new startup instructions and the
stronger connection requirement make historical runs a separate condition.
