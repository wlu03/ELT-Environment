# DuckDB evaluation

## Prepare the local runtime

Run these commands from `ELT-Environment/` after the
[coordinator setup](../README.md#setup). Keep `ELT-Bench/` and `ELT-taskgen/`
beside it. Use the coordinator's Python interpreter for both DuckDB launchers.
The [agent setup guide](AGENT_STARTUP.md#choose-the-run) lists the 11
clients and their worker environments.

Start the local Airbyte control plane and build the base `elt-swe` image
using the [agent setup](../agents/README.md#cloud-runners). The DuckDB image
provides the Terraform mirror for the other clients.

For parallel pilot runs, [check the worker graders](worker-graders/README.md).
Each worker can reuse a dedicated Airbyte instance between tasks.

```bash
docker build -t elt-swe-duckdb \
  -f agents/SWE-agent/docker/elt-swe/DuckDB.Dockerfile \
  agents/SWE-agent/docker/elt-swe
```

To use the Claude Agent SDK with the same DuckDB evaluator, install the
Claude SDK requirements in the agent worker environment and build the
Claude Code and DuckDB images.

```bash
docker build -t elt-swe-claude agents/claude_agent/elt-swe-claude
docker build -t elt-claude-duckdb -f agents/claude_agent/elt-swe-claude/DuckDB.Dockerfile agents
```

For OpenHands, build the [1.66.0 worker and versioned images](../agents/openhands/README.md#setup).
For Pi, mini-SWE, OpenCode, Codex CLI, Deep Agents and MiniMax Code, follow the
[shared image setup](../agents/harnesses/README.md#build-and-verify).

Use the patched DuckDB destination for sources that emit global checkpoints,
including MongoDB.

Build and load the DuckDB destination and PostgreSQL source with bounded batches
before running ELT-Bench against the local Airbyte control plane.

```bash
docker build -t local/elt-destination-duckdb:0.6.0-state-alias-bounded-v4 runtime/airbyte-duckdb
docker save local/elt-destination-duckdb:0.6.0-state-alias-bounded-v4 \
  | docker exec -i airbyte-abctl-control-plane ctr -n k8s.io images import -
docker build -t local/elt-source-postgres:3.8.5-bounded-fetch runtime/airbyte-postgres
docker save local/elt-source-postgres:3.8.5-bounded-fetch \
  | docker exec -i airbyte-abctl-control-plane ctr -n k8s.io images import -
```

The default destination remains v4. To use the faster local RECORD parser,
build and load the separate v5 image, then add `--fast-destination` to
`runtime/elt_bench_evaluation.py`. Keep v4 available for existing runs.

```bash
tag=local/elt-destination-duckdb:0.6.0-state-alias-bounded-v5
docker build --build-arg ELT_FAST_DESTINATION=1 -t "$tag" runtime/airbyte-duckdb
docker save "$tag" | docker exec -i airbyte-abctl-control-plane ctr -n k8s.io images import -
```

## Run the 100-task benchmark

`runtime/elt_bench_evaluation.py` runs the 100 tasks in the sibling `ELT-Bench/`
checkout using the selected agent harness and Inkling model on Tinker. It
preserves the checked-out data models and schemas. The grader replays the
submitted Airbyte connections into a fresh DuckDB file, checks the upstream
Stage 1 counts, runs dbt, and uses the [versioned mart comparator](../src/elt_environment/elt_bench_comparison.py) with the
v5 Snowflake reference CSVs. The harness reward averages Stage 1 pass and the
fraction of matching marts. A full solve requires all of the original checks
to pass on the published source data.

For the 100-task DuckDB replay, use a dedicated sibling checkout of
[ELT-Bench at `55dcefc`](https://github.com/wlu03/ELT-Bench/tree/55dcefcca9e51173c7871aca84c54b09f0137091).
Apply the existing [study input corrections](elt-bench-study-inputs.patch)
once to this checkout. They fix task YAML and database names. Use the same
snapshot in both conditions. From `ELT-Environment/`, with that clean
checkout at `../ELT-Bench`, run the following.

```bash
git -C ../ELT-Bench apply --check --unidiff-zero "$PWD/docs/elt-bench-study-inputs.patch"
git -C ../ELT-Bench apply --unidiff-zero "$PWD/docs/elt-bench-study-inputs.patch"
```

Skip this step on an already prepared checkout. This setup supplies the
DuckDB task inputs and sort keys for the Stage 2 comparison. It does not provision
a live cloud installation.

The default assets directory is `.state/elt-bench-100/assets`. It contains
`data_db.zip` and `data_api.zip` from ELT-Bench's `setup/elt_setup.sh`,
`gt_snowflake` from [the v5 release on Hugging Face](https://huggingface.co/datasets/tttjjj/elt_bench),
and `flat_files/<Drive ID>.<format>` for the flat-file URLs in the task configs.
Use `--assets` for a different asset directory and `--check` to validate the
full roster before starting Docker. The launcher imports taskgen from the sibling checkout.

For tasks that call for dbt_utils, the launcher provides a local copy of
[dbt_utils 1.3.0](https://github.com/dbt-labs/dbt-utils/releases/tag/1.3.0) from
`assets/dbt_utils` at `/workspace/vendor/dbt_utils`. The grader installs
declared local packages inside the offline replay container.

For repeated attempts, `--rest-cache .state/elt-bench-100/rest-cache` reuses
compressed pages and `--mongo-cache .state/elt-bench-100/mongo-cache` reuses
prepared MongoDB inputs. Both flags are optional. The full 100-task roster
adds about 179 MB and 1.31 GB respectively. Store these private caches in
trusted local directories outside solver workspaces. They have no automatic
eviction. Without the flags, staged data lives only for the run.

The default [MongoDB loader](../benchmarks/README.md#mongodb-binary-imports)
uses compressed BSON when the source can be represented exactly. Other
inputs take the JSON path. Use `--mongo-json` to select that path throughout
and omit `--mongo-cache`.

The default [PostgreSQL loader](../benchmarks/README.md#postgresql-bulk-loading)
keeps large inputs compressed and builds supported primary keys after
loading the rows. Use `--postgres-original` for the original staging and
import path.

The local source stack now mounts staged S3 and MongoDB inputs read-only.
Keep the run directory accessible to Docker. ELT-Bench removes the temporary
import files after successful seeding. Generated runs reuse their original
inputs and omit services that the task and solver network do not need.
See [source service checks](../benchmarks/README.md#source-services) for
readiness, fixture validation and Docker requirements.

### Install the Inkling packages and run a task

Install the Inkling dependencies in a separate directory and add it to
`PYTHONPATH` for this run. Cookbook 0.7.1 selects
the required H200k tokenizer for both Small and Mini. The older 0.6.0
installation selects O200k for Mini and fails the launcher's tokenizer check.
The pinned versions below also enable incremental text prompts within each
attempt. The default training environment stays separate.

```bash
uv pip install --python .venv/bin/python --target .state/inkling-mini-evaluation/tinker --no-deps \
  tinker==0.38.0 tinker-cookbook==0.7.1 tml-renderers==0.4.2

.venv/bin/python runtime/elt_bench_evaluation.py --check
PYTHONPATH="$PWD/.state/inkling-mini-evaluation/tinker" .venv/bin/python \
  runtime/elt_bench_evaluation.py --agent swe --model inkling-mini \
  --task-id trains --output .state/trains
```

Use `--smoke` to start the selected runtime without inference. Omit
`--task-id` for the full roster. For the example above, results appear in
`.state/trains/suite_summary.json` and `.state/trains/inkling-mini/trains/summary.json`.

Use a fresh `--output` when you change instructions, agent or feedback
mode. A matching run can reuse completed scores. See [comparison rules](AGENT_STARTUP.md#keep-comparisons-interpretable).
The default SWE Inkling output is `.state/elt-bench-100/run`, with results in
`suite_summary.json` and `inkling/<task_id>/summary.json`.
In the suite report, `mean_reward` covers scored tasks only. Check
`coverage`, `missing_tasks` and `full_roster_mean_bounds` before comparing
incomplete runs. See [how to read a partial run](AGENT_STARTUP.md#reading-a-partial-run).
To rerun selected tasks while the main queue is active, use a separate
`--runtime-namespace` and `--output` directory.

## Use a generated bundle or custom grader

For generated suites, use `runtime/duckdb_evaluation.py` with a fresh output
directory. Both DuckDB launchers provision task services.

From this directory, use the [Inkling evaluation packages](#run-the-100-task-benchmark)
for both launchers. Keep the absolute path on `PYTHONPATH` for the probe process.

```bash
PYTHONPATH="$PWD/.state/inkling-mini-evaluation/tinker" .venv/bin/python \
  runtime/duckdb_evaluation.py \
  --suite /path/to/generated-suite --agent claude --model inkling-mini \
  --limit 1 --output .state/claude-generated
```

Here `claude` selects the agent harness and `--model` selects the model. Inkling inference
uses Tinker through the per-attempt model relay, without an Anthropic API key.

### Configure a direct probe or training run

Place frozen bundles under `training-data/<name>/`
or point `releases_root` at a bundle. Each task needs `public/<task_id>/` and
`private/<task_id>/`. Discovery reads `family_id` from private `task_ir.json`
or `semantic/task_ir.json` and the destination from public `config.yaml`.
Install matching development inputs under `inputs_root/<task_id>/`. Keep
`data_model.yaml` and the schemas identical across both copies. Store
credentials only in the development installation.

For a SWE-agent probe, set `agent=swe` and use the same DuckDB block in
the public and installed development configs. Replace the example ID with
the destination definition ID registered in your Airbyte workspace.

```yaml
duckdb:
  config:
    definition_id: 94bd199c-2ff0-4aa2-b98e-17f0acb72610
    schema: main
```

Keep Airbyte workspace and source settings in the installed development
config. Seed the development data before running a probe.

Set `duckdb_local_root` to a dedicated host directory mounted as `/local` in
the Airbyte destination worker. The host user and the Airbyte worker need
write access through the mount. The solver receives only its attempt's
subdirectory at `/duckdb`. Use Airbyte access scoped to the development
workspace and restrict destination writes to the attempt directory.

Airbyte and the solver use the same `warehouse.duckdb` file. Finish each
Airbyte sync before starting the next sync or running dbt. With the DuckDB
destination, source rows land in `_airbyte_raw_<stream>` as JSON in
`_airbyte_data`. Use `profile: elt_environment` and `dbt run --profiles-dir
/workspace` to build the models in `elt_models`.

Run the bundled DuckDB replay grader with the same Python environment as the
coordinator.

```bash
grader_command='/absolute/path/to/.venv/bin/python -m elt_environment.duckdb_grader --runtime /private/attempt-runtime.json'
```

The private runtime JSON describes one provisioned task. Set `release_dir`,
`task_id`, `workspace_id`, `definition_id`, `local_root`, `airbyte_url`, and
`airbyte_credentials_file` (a file containing the Airbyte client ID and
secret). Set `development` to the serialized taskgen `SourceEnvironment`
used to seed that workspace. The grader reuses the attempt's Terraform
connections in the task-owned workspace. It stops development, syncs each
hidden population into a fresh DuckDB file, checks raw row counts, and runs
dbt without network access. Give this runtime one live rollout at a time.

## Grading

A custom `grader_command` receives the path to a private JSON request as
its final argument.

```json
{"task_id":"...","release_dir":"/absolute/release","destination":"snowflake","files":{"elt/main.tf":"...","elt/models/mart.sql":"..."}}
```

It must replay the submitted source on fresh hidden populations and print one
JSON outcome to stdout, with diagnostics on stderr.

```json
{"label_valid":true,"reward":0.75,"metrics":{"r_el":1.0,"r_t":0.5}}
```

Return an invalid label for an infrastructure or harness fault.

```json
{"label_valid":false,"reason_code":"warehouse_unavailable"}
```

Faults discard the GRPO group and permit a retry. DuckDB requests include
a private `runtime` object with the storage path, `connection_ids` and
`terraform_connections`. The runner extracts managed, active instances
from local state. Replay checks their labels against submitted Terraform
blocks and the endpoint IDs against the task's Airbyte registry. Direct
callers should use the runner's receipt. A list of IDs alone is insufficient.
The grader request, release private tree and results stay outside the agent mount.
The agent sees only the installed task workspace and its development services.

`grader_command` is required for training and probes. Admission checks task
metadata and installed development inputs. The grader must validate the
private replay assets and return an invalid label for missing or invalid
assets. Keep bundles immutable during a run.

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

Family holdouts remain separate from training. Probes save every sampled turn,
its token IDs, log probabilities and terminal reward. Each turn includes
`input_tokens` and `output_tokens` for attempt-level accounting. In `summary.json`,
`token_usage` gives total input and output tokens and the longest input
(`max_input_tokens`) across scored rollouts. `metrics_by_task` includes the
same counts per rollout. Inputs count the entire observation at each step,
including repeated prefixes. These are logical token counts, excluding
discarded groups and any provider-specific billing or caching adjustments.
Set `compress_trajectories=True` to store gzip traces. The default remains JSON.

The bridge supports text, function tools, Responses shell and patch tools,
streaming and Anthropic token counting. It rejects unsupported multimodal
inputs, hosted tools and forced tool choice. See the
[Responses streaming format](https://developers.openai.com/api/reference/resources/responses/streaming-events)
and [Messages streaming format](https://platform.claude.com/docs/en/build-with-claude/streaming).
