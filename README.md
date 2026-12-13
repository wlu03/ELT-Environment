# ELT-Environment

See the [measured improvements and limits](docs/PERFORMANCE.md) and the
[reproduction commands](benchmarks/README.md) for workload and replay results.

Run ELT-Bench agents with a model served by Tinker and train on multi-turn
trajectories. Start with the [agent setup and comparison guide](docs/AGENT_STARTUP.md).
For DuckDB, `swe` is the default. Eight clients share task instructions and
keep their native tools. The Codex CLI uses `codex-cli` on DuckDB. The
separate cloud SDK runner uses `codex`.

## Setup

1. Put the [tested ELT-taskgen revision](https://github.com/wlu03/ELT-taskgen/tree/6686ddffce97afb7ef9bb74b868cbff7d05dcd81)
   next to `ELT-Environment`. The coordinator uses Python 3.12. From the
   parent directory, install the coordinator. It includes the sibling
   taskgen package. To work on task generation separately, follow
   [taskgen setup](https://github.com/wlu03/ELT-taskgen/blob/6686ddffce97afb7ef9bb74b868cbff7d05dcd81/README.md#1-setup).

```bash
cd ELT-Environment
uv sync --frozen
```

2. For model runs, set `TINKER_API_KEY` and `TINKER_PROJECT_ID` in the
   private `.env` file. The scripted checks do not need a Tinker key.

3. Put taskgen bundles under `training-data/<name>/`, with matching `public/<task_id>/` and `private/<task_id>/` directories. Discovery reads `family_id` from private `task_ir.json` (or `semantic/task_ir.json`) and the destination from public `config.yaml`. Public EL/T variants without a private parent record are not separate training examples. You can also point `releases_root` at a single bundle.

4. Install the selected worker's dependencies and build its solver image.
   For direct probes, pass the worker interpreter as `agent_python`.

5. The two DuckDB launchers manage task provisioning. For a direct probe,
   start the services and install development inputs under
   `inputs_root/<task_id>/`. Keep public files aligned with the release and
   supply only the runtime settings needed by the installation.

6. Direct cloud probes and training require a separate grader. The
   [standalone cloud clients](agents/README.md#cloud-runners) require a
   matching input release and warehouse installation.

Agent choices:

- `spider`: original Spider PromptAgent and Snowflake tools; image `elt_agent-image`.
- `swe`: original SWE-agent framework and `elt_fc.yaml`; image `elt-swe`.
- `codex`: original OpenAI Agents SDK runner; image `elt-swe`.
- `claude`: original Claude Agent SDK runner; image `elt-swe-claude`.
- `openhands`: OpenHands 1.66.0 with its condenser. See the [worker and image setup](agents/openhands/README.md).
- `pi`, `mini-swe`, `opencode`, `codex-cli`, `deep-agents`: additional DuckDB solvers. See the [shortlist setup and model-free smoke test](agents/harnesses/README.md).

The original agents other than Spider support Snowflake, Databricks and Redshift.
The additional shortlist solvers are DuckDB-only.


```bash
.venv/bin/python -m elt_environment.probe \
  agent=codex agent_python=/absolute/path/to/agent-env/bin/python \
  inputs_root=/absolute/path/to/installed-development-tasks \
  grader_command='/absolute/path/to/hidden-replay-grader' \
  tasks=1 samples=1 eval_families=0

.venv/bin/python -m elt_environment.train \
  agent=codex agent_python=/absolute/path/to/agent-env/bin/python \
  inputs_root=/absolute/path/to/installed-development-tasks \
  grader_command='/absolute/path/to/hidden-replay-grader' \
  max_turns=100 max_steps=20
```

- `max_turns` bounds model calls per attempt, including condenser calls.
- `max_steps` bounds training updates. 
- `max_tokens` applies to each sampled reply.

Training shows an overall progress bar with completed steps, elapsed time and
estimated time remaining, alongside the per-batch sampling bar. It respects
`max_steps` and resumes from the checkpoint's completed step count. Add
`progress_bar=false` to disable the overall bar.

Family holdouts remain separate from training. Probes save every sampled turn,
its token IDs, log probabilities and terminal reward. Each turn includes
`input_tokens` and `output_tokens` for attempt-level accounting. In `summary.json`,
`token_usage` gives total input and output tokens and the longest input
(`max_input_tokens`) across scored rollouts. `metrics_by_task` includes the
same counts per rollout. Inputs count the entire observation at each step,
including repeated prefixes. These are logical token counts, excluding
discarded groups and any provider-specific billing or caching adjustments.
Set `compress_trajectories=True` to store gzip traces. The default remains JSON.

Claude and OpenHands call the model from their containers. Set
`bridge_bind_host=0.0.0.0`; `bridge_container_host` defaults to
`host.docker.internal` for Docker Desktop. On Linux, supply a host address
reachable from the configured Docker network. Each bridge requires a random
per-attempt token. Real provider keys and the Tinker key are not passed to workers.

The original runners reset the configured warehouse namespace. Attempts sharing
an `inputs_root` are serialized using a host file lock, through grading and cleanup.
Use one installed input root per runtime; separate hosts need separate runtime
resources. Parallel warehouse provisioning is not implemented.

### DuckDB development target

Use `agent=swe` and replace the warehouse section of both the task's public
config and installed development config with:

```yaml
duckdb:
  config:
    definition_id: 94bd199c-2ff0-4aa2-b98e-17f0acb72610
    schema: main
```

Use the DuckDB connector definition ID in your Airbyte workspace. For sources
that emit global checkpoints, including MongoDB, build and register the
patched connector at `runtime/airbyte-duckdb/Dockerfile`. Use that custom
definition ID in both the public and installed configs. Keep the Airbyte
workspace and source settings in the installed development config.
Install the scoped workspace credentials and seed development data before
running a probe. The public bundle contains task inputs and templates.

Build the DuckDB solver image from the existing `elt-swe` image.

```bash
docker build -t elt-swe-duckdb -f agents/SWE-agent/docker/elt-swe/DuckDB.Dockerfile agents/SWE-agent/docker/elt-swe
```

To use the Claude Agent SDK with the same DuckDB evaluator, install the
Claude SDK requirements in the agent worker environment and build the
Claude Code and DuckDB images:

```bash
docker build -t elt-swe-claude agents/claude_agent/elt-swe-claude
docker build -t elt-claude-duckdb -f agents/claude_agent/elt-swe-claude/DuckDB.Dockerfile agents
```

From this directory, use the [Inkling evaluation packages](#inkling-on-elt-bench)
for both launchers. Keep the absolute path on `PYTHONPATH` for the probe process.

```bash
export PYTHONPATH="$PWD/.state/inkling-mini-evaluation/tinker"
.venv/bin/python runtime/elt_bench_evaluation.py \
  --agent claude --model inkling-mini --task-id trains --output .state/claude-elt-bench

.venv/bin/python runtime/duckdb_evaluation.py \
  --suite /path/to/generated-suite --agent claude --model inkling-mini \
  --limit 1 --output .state/claude-generated
```

Here `claude` selects the agent harness and `--model` selects the model. Inkling inference
uses Tinker through the per-attempt model relay, without an Anthropic API key.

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

### Inkling on ELT-Bench

`runtime/elt_bench_evaluation.py` runs the 100 tasks in the sibling `ELT-Bench/`
checkout using the selected agent harness and Inkling model on Tinker. It
preserves the checked-out data models and schemas. The grader replays the
submitted Airbyte connections into a fresh DuckDB file, checks the upstream
Stage 1 counts, runs dbt, and uses the upstream Stage 2 comparator with the
v5 Snowflake reference CSVs. The harness reward averages Stage 1 pass and the
fraction of matching marts. A full solve requires all of the original checks
to pass on the published source data.

For the 100-task DuckDB replay, use a dedicated sibling checkout of
[ELT-Bench at `55dcefc`](https://github.com/wlu03/ELT-Bench/tree/55dcefcca9e51173c7871aca84c54b09f0137091).
Apply the existing [study input corrections](docs/elt-bench-study-inputs.patch)
once to this checkout. They fix task YAML and database names. Use the same
snapshot in both conditions. From `ELT-Environment/`, with that clean
checkout at `../ELT-Bench`, run the following.

```bash
git -C ../ELT-Bench apply --check --unidiff-zero "$PWD/docs/elt-bench-study-inputs.patch"
git -C ../ELT-Bench apply --unidiff-zero "$PWD/docs/elt-bench-study-inputs.patch"
```

Skip this step on an already prepared checkout. This setup supplies the
DuckDB task inputs and the original Stage 2 evaluator. It does not provision
a live cloud installation.

The default assets directory is `.state/elt-bench-100/assets`. It contains
`data_db.zip` and `data_api.zip` from ELT-Bench's `setup/elt_setup.sh`,
`gt_snowflake` from [the v5 release on Hugging Face](https://huggingface.co/datasets/tttjjj/elt_bench),
and `flat_files/<Drive ID>.<format>` for the flat-file URLs in the task configs.
Use `--assets` for a different asset directory and `--check` to validate the
full roster before starting Docker. The launcher uses the Environment interpreter
and imports the sibling taskgen source. It shares the Airbyte and
SWE-agent runtime described above.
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

The default [MongoDB loader](benchmarks/README.md#mongodb-binary-imports)
uses compressed BSON when the source can be represented exactly. Other
inputs take the JSON path. Use `--mongo-json` to select that path throughout
and omit `--mongo-cache`.

The default [PostgreSQL loader](benchmarks/README.md#postgresql-bulk-loading)
keeps large inputs compressed and builds supported primary keys after
loading the rows. Use `--postgres-original` for the original staging and
import path.

The local source stack now mounts staged S3 and MongoDB inputs read-only.
Keep the run directory accessible to Docker. ELT-Bench removes the temporary
import files after successful seeding. Generated runs reuse their original
inputs and omit services that the task and solver network do not need.
See [source service checks](benchmarks/README.md#source-services) for
readiness, fixture validation and Docker requirements.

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

After `uv sync`, install the Inkling evaluation dependencies into a separate
directory and add it to `PYTHONPATH` for this run. Cookbook 0.7.1 selects
the required H200k tokenizer for both Small and Mini. The older 0.6.0
installation selects O200k for Mini and fails the launcher's tokenizer check.
The pinned versions below also enable incremental text prompts within each
attempt. The default training environment stays separate.

```bash
uv pip install --python .venv/bin/python --target .state/inkling-mini-evaluation/tinker --no-deps \
  tinker==0.38.0 tinker-cookbook==0.7.1 tml-renderers==0.4.2

PYTHONPATH="$PWD/.state/inkling-mini-evaluation/tinker" .venv/bin/python \
  runtime/elt_bench_evaluation.py
```

Pass `--task-id trains` to run one task. Use a fresh `--output` for the
updated instructions, agent or feedback mode. A matching run can reuse
completed scores. See [comparison rules](docs/AGENT_STARTUP.md#keep-comparisons-interpretable).
The default SWE Inkling output is `.state/elt-bench-100/run`, with results in
`suite_summary.json` and `inkling/<task_id>/summary.json`.
In the suite report, `mean_reward` covers scored tasks only. Check
`coverage`, `missing_tasks` and `full_roster_mean_bounds` before comparing
incomplete runs. See [how to read a partial run](docs/AGENT_STARTUP.md#reading-a-partial-run).
To rerun selected tasks while the main queue is active, use a separate
`--runtime-namespace` and `--output` directory.

## Grading

The command receives one extra argument: a private JSON request filename:

```json
{"task_id":"...","release_dir":"/absolute/release","destination":"snowflake","files":{"elt/main.tf":"...","elt/models/mart.sql":"..."}}
```

It must replay the submitted source on fresh hidden populations and print one
JSON outcome to stdout, with diagnostics on stderr:

```json
{"label_valid":true,"reward":0.75,"metrics":{"r_el":1.0,"r_t":0.5}}
```

For an infrastructure or harness fault:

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

`grader_command` is required for training and probes. The grader owns validation
of private replay assets and must report missing or invalid assets as an
unlabelled outcome. Admission checks task metadata and installed development
inputs; it does not certify hidden replay assets. Keep bundles immutable during
a run. There is no bundled offline diagnostic scorer.

## Checks and limits

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python benchmarks/verify.py --generated-inputs --agents
```

The second command needs the [local assets and solver images](benchmarks/README.md#agent-startup-and-reward-isolation).
The tests use scripted completions without calling paid models or warehouses.
The unit suite reports missing optional dependencies as skips. Check the
list of skipped cases before interpreting a result.

The bridge supports text, function tools, Responses shell/apply-patch tools,
streaming and Anthropic token counting. Unsupported multimodal, hosted tools or
forced tool-choice requests fail explicitly. The wire formats follow
[OpenAI Responses streaming](https://developers.openai.com/api/reference/resources/responses/streaming-events)
and [Anthropic Messages streaming](https://platform.claude.com/docs/en/build-with-claude/streaming).
Live Tinker sampling and cloud replay still require a configured run.

```text
agents/                        native runners, local integrations and image definitions
training-data/                 frozen public/private releases (ignored)
src/elt_environment/
  agent_worker.py              launch original agents and redirect model transport
  protocol.py                 translate provider messages and streaming responses
  bridge.py                   provider requests <-> Tinker observations/actions
  runner.py                   workspace, runtime lock, process and container cleanup
  env.py                      multi-turn Cookbook environment and group retries
  grading.py                  trusted hidden-replay grader command
  admission.py, tasks.py      verify inputs, discover tasks and split families
  train.py, probe.py          training and evaluation entry points
.state/                        private attempts, worker logs and training output
```
