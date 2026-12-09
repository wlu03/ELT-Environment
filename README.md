# ELT-Environment

This is the fixed-and-expanded arm. See the [paired evaluation protocol](docs/harness-tax.md)
for the matching original-harness control and how to compare results.

Run ELT-Bench agents with a model served by Tinker and train on multi-turn trajectories.

## Setup

1. Keep `ELT-taskgen` in the same root directory as `ELT-Environment`, then install the dependencies

```Python
cd ELT-Environment
uv sync
```

2. Create `.env` in the repo and add your Tinker API key and project ID
```markdown
TINKER_API_KEY=urapikey
TINKER_PROJECT_ID=urprojectid
```
3. Put taskgen bundles under `training-data/<name>/`, with matching `public/<task_id>/` and `private/<task_id>/` directories. Discovery reads `family_id` from private `task_ir.json` (or `semantic/task_ir.json`) and the destination from public `config.yaml`. Public EL/T variants without a private parent record are not separate training examples. You can also point `releases_root` at a single bundle.

4. Install the Codex runner's requirements in a separate Python env. Build its `elt-swe` Docker image using the instructions under `agents/`. Pass the environment's Python interpreter as `agent_python`. 

5. Start the source services, Airbyte, and configured warehouses. Use taskgen's runtime installer to install development inputs under `input_roots/<task_id>/` with runtime credentials. schemas and `data_model.yaml` must match the training-data. 

6. A real cloud grader is not included. 

Agent choices:

- `spider`: Spider PromptAgent. Uses `elt-swe-duckdb` for DuckDB or `elt_agent-image` for Snowflake.
- `swe`: original SWE-agent framework and `elt_fc.yaml`; image `elt-swe`.
- `codex`: OpenAI Agents SDK. Uses `elt-swe-duckdb` for DuckDB or `elt-swe` for cloud targets.
- `claude`: original Claude Agent SDK runner; image `elt-swe-claude`.
- `openhands`: OpenHands 1.66.0 with its condenser. See the [worker and image setup](agents/openhands/README.md).
- `pi`, `mini-swe`, `opencode`, `codex-cli`, `deep-agents`: additional DuckDB solvers. See the [shortlist setup and model-free smoke test](agents/harnesses/README.md).

All five ELT-Bench agents support DuckDB. On cloud targets, Spider supports
Snowflake and the other four support Snowflake, Databricks and Redshift.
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
- The bridge shortens older structured tool outputs only when the rendered
  input would overflow the context window. It keeps tool IDs and message order.

Training shows an overall progress bar with completed steps, elapsed time and
estimated time remaining, alongside the per-batch sampling bar. It respects
`max_steps` and resumes from the checkpoint's completed step count. Add
`progress_bar=false` to disable the overall bar.

Family holdouts remain separate from training. Probes save every sampled turn,
its token IDs, log probabilities and terminal reward.

Claude and OpenHands call the model from their containers. Set
`bridge_bind_host=0.0.0.0`; `bridge_container_host` defaults to
`host.docker.internal` for Docker Desktop. On Linux, supply a host address
reachable from the configured Docker network. Each bridge requires a random
per-attempt token. Real provider keys and the Tinker key are not passed to workers.

The cloud runners reset the configured warehouse namespace. Attempts sharing
an `inputs_root` are serialized using a host file lock, through grading and cleanup.
Use one installed input root per runtime; separate hosts need separate runtime
resources. Parallel warehouse provisioning is not implemented.

### DuckDB development target

For custom bundles, set the warehouse section of both the task's public
config and installed development config to:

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

Build the common DuckDB solver image for SWE-agent, Codex and Spider from
the existing `elt-swe` image.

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

From this directory, run one task using the same Tinker setup as the other harnesses:

```bash
../ELT-taskgen/.venv/bin/python runtime/elt_bench_evaluation.py \
  --agent claude --model inkling-mini --task-id trains --output .state/claude-elt-bench

../ELT-taskgen/.venv/bin/python runtime/duckdb_evaluation.py \
  --suite /path/to/generated-suite --agent claude --model inkling-mini \
  --limit 1 --output .state/claude-generated
```

Here `claude` selects the agent harness, not the model. Inkling inference
uses Tinker through the per-attempt model relay, without an Anthropic API key.
Both evaluator scripts also accept `--agent codex` or `--agent spider` and
`--agent-python /path/to/worker/bin/python`. See the
[paired setup](docs/harness-tax.md#setup-and-run) for worker requirements.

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

The default assets directory is `.state/elt-bench-100/assets`. It contains
`data_db.zip` and `data_api.zip` from ELT-Bench's `setup/elt_setup.sh`,
`gt_snowflake` from [the v5 release on Hugging Face](https://huggingface.co/datasets/tttjjj/elt_bench),
and `flat_files/<Drive ID>.<format>` for the flat-file URLs in the task configs.
Use `--assets` for a different asset directory and `--check` to validate the
full roster before starting Docker. The launcher uses the ELT-taskgen virtual
environment and the Airbyte and SWE-agent runtime described above.
For tasks that call for dbt_utils, the launcher provides a local copy of
[dbt_utils 1.3.0](https://github.com/dbt-labs/dbt-utils/releases/tag/1.3.0) from
`assets/dbt_utils` at `/workspace/vendor/dbt_utils`. The grader installs
declared local packages inside the offline replay container.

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

After `uv sync`, install the Inkling evaluation dependencies into a separate
directory and add it to `PYTHONPATH` for this run.

```bash
uv pip install --python .venv/bin/python --target .state/elt-bench-100/tinker --no-deps \
  tinker==0.38.0 tinker-cookbook==0.6.0 tml-renderers==0.4.2

PYTHONPATH="$PWD/.state/elt-bench-100/tinker" ../ELT-taskgen/.venv/bin/python \
  runtime/elt_bench_evaluation.py
```

Pass `--task-id trains` to run one task. Reuse the output directory to skip
scored tasks. The default output is `.state/elt-bench-100/run`, with results in
`suite_summary.json` and `inkling/<task_id>/summary.json`.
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

Faults discard and resample the entire GRPO group; they never become zero rewards.
DuckDB requests include a private `runtime` object with the attempt storage
path and the Airbyte connection IDs found in Terraform state. The grader
intersects those IDs with the task workspace's registered connections.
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
.venv/bin/python testing/test_agent_folders.py
.venv/bin/python testing/test_tinker_integration.py
.venv/bin/python testing/test_tinker_renderer.py
```

`testing/` follows the local unittest script style and stays ignored by Git.
SDK protocol checks additionally use `.state/sdk-tests/bin/python` when installed
with `openai-agents` and `anthropic`; otherwise those cases report a skip.
These checks use scripted completions and do not call paid models or warehouses.
The renderer check uses the locally cached Qwen tokenizer with Hub access disabled.

The bridge supports text, function tools, Responses shell/apply-patch tools,
streaming and Anthropic token counting. Unsupported multimodal, hosted tools or
forced tool-choice requests fail explicitly. The wire formats follow
[OpenAI Responses streaming](https://developers.openai.com/api/reference/resources/responses/streaming-events)
and [Anthropic Messages streaming](https://platform.claude.com/docs/en/build-with-claude/streaming).
Live Tinker sampling, all five Docker runners and full cloud replay still require
an end-to-end canary with configured infrastructure.

```text
agents/                        unchanged upstream agents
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
