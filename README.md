# ELT-Environment

Run ELT-Bench agents on Tinker, grade submitted ELT pipelines by replaying
them in a fresh warehouse, and train on multi-turn trajectories.

## Setup

1. Put the [tested ELT-taskgen checkout](https://github.com/wlu03/ELT-taskgen/tree/6686ddffce97afb7ef9bb74b868cbff7d05dcd81)
   beside this repository. Run `uv sync --frozen` in `ELT-Environment/` with
   Python 3.12.
2. For model runs, copy [`.env.example`](.env.example) to `.env` and set
   `TINKER_API_KEY` and `TINKER_PROJECT_ID` locally. Offline checks need no key.
3. Follow the [agent setup guide](docs/AGENT_STARTUP.md) to select a worker
   interpreter and build the solver image for your harness.

### DuckDB development target

Both DuckDB launchers support 11 harnesses. The original five are `swe`
(default), `openhands`, `claude`, `codex` and `spider`. The
[additional six](agents/harnesses/README.md) are `pi`, `mini-swe`, `opencode`,
`codex-cli`, `deep-agents` and `minimax-code`. Follow the
[DuckDB evaluation guide](docs/DUCKDB_EVALUATION.md) for local Airbyte,
solver images, generated bundles and replay.

The [cloud runners](agents/README.md#cloud-runners) use `codex` for the
OpenAI Agents SDK. SWE-agent, Claude, Codex SDK and OpenHands support
Snowflake, Databricks and Redshift. Spider supports Snowflake only.
Cloud probes and training require an external grader.

### Inkling on ELT-Bench

Prepare the [benchmark checkout, assets and Inkling packages](docs/DUCKDB_EVALUATION.md#run-the-100-task-benchmark).
The first command checks the inputs offline. The second runs one task.

```bash
.venv/bin/python runtime/elt_bench_evaluation.py --check
PYTHONPATH="$PWD/.state/inkling-mini-evaluation/tinker" .venv/bin/python \
  runtime/elt_bench_evaluation.py --agent swe --model inkling-mini \
  --task-id trains --output .state/trains
```

Each attempt gets a fresh development workspace. The grader replays the
submitted pipeline against hidden data and scores extraction/load and dbt
marts separately. Infrastructure failures leave the attempt unscored.

## Parallel pilot grading

[Check the worker graders](docs/worker-graders/README.md) to use one Airbyte
instance per worker. The shared grader remains the default. Start a fresh
pilot directory when changing grading modes.

## Probe and train

For direct probes and training, install development inputs and supply a
[release and grader](docs/DUCKDB_EVALUATION.md#use-a-generated-bundle-or-custom-grader)
for the target warehouse. Point `agent_python` at the worker interpreter.

```bash
.venv/bin/python -m elt_environment.probe \
  agent=codex agent_python=/path/to/worker/bin/python \
  inputs_root=/path/to/installed-development-tasks \
  grader_command='/path/to/hidden-replay-grader' \
  tasks=1 samples=1 eval_families=0
```

For training, use `elt_environment.train` with the same runtime arguments
and replace the last line with `max_turns=100 max_steps=20`. Keep held-out
task families separate from training. Probes save sampled turns, tokens,
log probabilities, and rewards.

## Harness comparisons

See the [comparison rules](docs/AGENT_STARTUP.md#keep-comparisons-interpretable),
[measured improvements and limits](docs/PERFORMANCE.md) and
[reproduction commands](benchmarks/README.md) for startup and replay.

Use the [original ELT-Bench control](https://github.com/wlu03/ELT-Environment/tree/harness-tax/original-elt-bench)
and [fixed-and-new branch](https://github.com/wlu03/ELT-Environment/tree/harness-tax/fixed-and-new)
for the harness-tax study. The [paired evaluation protocol](docs/harness-tax.md)
holds the tasks, model, and grader constant across arms.

## Verification

```bash
.venv/bin/python -m unittest discover -s tests -v
```

The [offline replay checks](benchmarks/README.md#quick-check) also exercise
the source loaders and grader against the local ELT-Bench assets. With the
[generated inputs and solver images](benchmarks/README.md#agent-startup-and-reward-isolation)
installed, use `.venv/bin/python benchmarks/verify.py --generated-inputs --agents`
to include scripted client sessions.

See the [architecture](docs/ARCHITECTURE.md), [task layout](docs/TASK_ANATOMY.md),
and [Tinker integration](docs/TINKER_INTEGRATION.md) for implementation details.
