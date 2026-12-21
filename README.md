# ELT-Environment

Run ELT-Bench agents on Tinker, grade their submitted ELT pipelines with
hidden replay, and train on multi-turn trajectories.

## Setup

1. Put `ELT-taskgen/` beside this checkout and run `uv sync` with Python 3.12.
2. Copy [`.env.example`](.env.example) to `.env` and set `TINKER_API_KEY` and
   `TINKER_PROJECT_ID` locally.
3. Install the selected [agent runner and Docker image](agents/README.md) in
   a separate worker environment.
4. Place frozen bundles under `training-data/` or pass `releases_root`. Each
   task needs `public/<task_id>/` and `private/<task_id>/`. Provision Airbyte
   and the source services, then install the matching development inputs.

The DuckDB evaluator accepts all 11 harnesses. The five original runners
are `swe`, `openhands`, `codex`, `claude` and `spider`. See the
[additional DuckDB runners](agents/harnesses/README.md) for the other six.
Cloud runs need an external grader. Spider supports Snowflake. The other
four original runners also support Databricks and Redshift.

## Run one task

Follow the [DuckDB evaluation guide](docs/DUCKDB_EVALUATION.md) to prepare
the benchmark assets and local Airbyte images. With `ELT-Bench/` beside this
checkout, validate the inputs before starting a run.

```bash
../ELT-taskgen/.venv/bin/python runtime/elt_bench_evaluation.py --check
../ELT-taskgen/.venv/bin/python runtime/elt_bench_evaluation.py \
  --agent swe --model inkling-mini --task-id trains --output .state/trains
```

Each attempt gets a fresh development workspace. The grader replays the
submitted pipeline against hidden data and scores extraction/load and dbt
marts separately. Infrastructure failures leave the attempt unscored.

## Parallel pilot grading

[Check the worker graders](docs/worker-graders/README.md) to use one Airbyte
instance per worker. The shared grader remains the default. Start a fresh
pilot directory when changing grading modes.

## Probe and train

Point `agent_python` at the worker interpreter and `grader_command` at a
hidden replay grader matching the task destination.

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

Use the [original ELT-Bench control](https://github.com/wlu03/ELT-Environment/tree/harness-tax/original-elt-bench)
and [fixed-and-new branch](https://github.com/wlu03/ELT-Environment/tree/harness-tax/fixed-and-new)
for the harness-tax study. The [paired evaluation protocol](docs/harness-tax.md)
holds the tasks, model, and grader constant across arms.

## Verification

```bash
.venv/bin/python -m unittest discover -s tests -v
```

See the [architecture](docs/ARCHITECTURE.md), [task layout](docs/TASK_ANATOMY.md),
and [Tinker integration](docs/TINKER_INTEGRATION.md) for implementation details.
