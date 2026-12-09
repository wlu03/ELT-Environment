# DuckDB evaluation

## Prepare the local runtime

Keep `ELT-Bench/` and `ELT-taskgen/` beside `ELT-Environment/`. Install both
Python environments and start the local Airbyte control plane. Build `elt-swe`
using the [agent setup](../agents/README.md), then build the DuckDB solver
image. On `main`, the evaluator accepts `swe` and `openhands`.

```bash
docker build -t elt-swe-duckdb \
  -f agents/SWE-agent/docker/elt-swe/DuckDB.Dockerfile \
  agents/SWE-agent/docker/elt-swe

docker build -t local/elt-destination-duckdb:0.6.0-state-alias-bounded-v4 runtime/airbyte-duckdb
docker save local/elt-destination-duckdb:0.6.0-state-alias-bounded-v4 \
  | docker exec -i airbyte-abctl-control-plane ctr -n k8s.io images import -

docker build -t local/elt-source-postgres:3.8.5-bounded-fetch runtime/airbyte-postgres
docker save local/elt-source-postgres:3.8.5-bounded-fetch \
  | docker exec -i airbyte-abctl-control-plane ctr -n k8s.io images import -
```

Use the patched DuckDB destination with sources that emit global checkpoints,
including MongoDB. For OpenHands, use matching `1.19.1` SDK, tools, and server
versions. The [original control's setup](https://github.com/wlu03/ELT-Environment/blob/harness-tax/original-elt-bench/docs/harness-tax.md#setup-and-run)
documents compatible pins. Use the `elt-openhands-duckdb` image tag on `main`.

## Run the 100-task benchmark

By default, the launcher reads `.state/elt-bench-100/assets`. Provide
`data_db.zip` and `data_api.zip` from ELT-Bench's `setup/elt_setup.sh`,
`gt_snowflake` from the v5 release, and `flat_files/<Drive ID>.<format>`
for the files referenced by task configs. Add `dbt_utils` 1.3.0 under
`assets/dbt_utils` for tasks that declare it. The grader installs local dbt
packages offline. [ELT-Bench v5 assets](https://huggingface.co/datasets/tttjjj/elt_bench)
· [dbt-utils release](https://github.com/dbt-labs/dbt-utils/releases/tag/1.3.0)

Use `--assets` to point at an existing asset directory and `--check` to
validate files and expected marts without Docker or inference. After
`uv sync`, install the Inkling-specific packages to a separate target if
your coordinator does not already support the H200k tokenizer.

```bash
uv pip install --python .venv/bin/python --target .state/elt-bench-100/tinker --no-deps \
  tinker==0.38.0 tinker-cookbook==0.6.0 tml-renderers==0.4.2

PYTHONPATH="$PWD/.state/elt-bench-100/tinker" ../ELT-taskgen/.venv/bin/python \
  runtime/elt_bench_evaluation.py --agent swe --task-id trains --output .state/trains
```

`--smoke` starts the selected task runtime without inference. Omit `--task-id`
for the full roster. Results are written to `suite_summary.json` and
`<model>/<task_id>/summary.json` under the output directory. Reusing an
output directory skips scored tasks. Use a separate output directory and
`--runtime-namespace` when running alongside another queue.

## Use a generated bundle or custom grader

For generated suites, use `runtime/duckdb_evaluation.py --suite <suite>`
with `--agent`, `--model`, and a new `--output` directory. For an individual
probe or training run, set `duckdb.config.definition_id` to the registered
Airbyte DuckDB destination and set its `schema` in both the public and
installed configs. Keep the corresponding `data_model.yaml` and schemas
identical. Source settings and scoped credentials belong in development
inputs. Do not put real credentials in the frozen public bundle.

Set `duckdb_local_root` to the host directory mounted at `/local` by the
Airbyte worker. Both the worker and host need write access. Only the attempt's
storage is mounted at `/duckdb` in the solver. Let each Airbyte sync finish
before opening dbt against `/duckdb/warehouse.duckdb`. Raw JSON arrives in
`_airbyte_raw_<stream>` in the `_airbyte_data` column. Use the `elt_environment`
profile and `dbt run --profiles-dir /workspace`.

The built-in grader command is

```bash
grader_command='/path/to/.venv/bin/python -m elt_environment.duckdb_grader --runtime /path/to/runtime.json'
```

The private runtime JSON contains `release_dir`, `task_id`, `workspace_id`,
`definition_id`, `local_root`, `airbyte_url`, and `airbyte_credentials_file`.
`development` is the serialized taskgen `SourceEnvironment` for the seeded
workspace. Give each runtime one live rollout at a time. The grader uses the
task workspace's registered connection IDs, resets replay storage, and runs
dbt offline. The benchmark reward averages the Stage 1 pass indicator and
the fraction of Stage 2 marts that match the reference CSVs.

A custom `grader_command` receives one extra argument, the path to a private
JSON request containing `task_id`, `release_dir`, `destination`, and `files`.
DuckDB also includes a `runtime` receipt with the storage path and connection
IDs. Grade the submitted files on fresh hidden populations and write the
result as one JSON object on stdout. Send diagnostics to stderr.

```json
{"label_valid":true,"reward":0.75,"metrics":{"r_el":1.0,"r_t":0.5}}
```

Return `{"label_valid":false,"reason_code":"warehouse_unavailable"}` for
an infrastructure failure. Such failures discard the entire GRPO group
rather than counting as zero reward. Admission checks public and installed
inputs, but the grader must check private replay assets.

## Worker and training notes

- For Claude and OpenHands cloud runs, use `bridge_bind_host=0.0.0.0` and set
  `bridge_container_host` to a host reachable from the solver container.
  Docker Desktop defaults to `host.docker.internal`. Only the per-attempt
  bridge token goes to the worker. Real model keys stay with the coordinator.
- Attempts on the same `inputs_root` are serialized through grading and
  cleanup. A cloud namespace reset does not delete old Airbyte jobs or dbt
  artifacts. Provision separate resources for concurrent runtimes.
- `max_turns` includes condenser calls. `max_tokens` bounds each model reply,
  and `max_steps` bounds training updates. Checkpoint resumes retain progress.
  Pass `progress_bar=false` to disable the overall bar.
- Standard unit tests use scripted provider replies. Live sampling and cloud
  replay require configured infrastructure and an end-to-end canary.
