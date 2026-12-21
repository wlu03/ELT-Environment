# OpenHands Agent for ELT-Bench

> **Cloud setup** requires the [matching input release](../README.md#cloud-runners)
> and a provisioned warehouse. The scripted DuckDB checks do not certify
> a live warehouse deployment.

Drives an OpenHands agent against ELT-Bench tasks using the
[`openhands-sdk`](https://pypi.org/project/openhands-sdk/) Python SDK.
Uses one Docker container per task, copies the selected destination's input
bundle into the mount point, and resets that warehouse namespace before each
run. The host connects to the OpenHands agent server in the task container.
The terminal, file editor, grep, and glob tools work in its `/workspace`.
Only a successful `finish` tool invocation counts as submission. A plain
message triggers a bounded follow-up in the same conversation. See
[submission and recovery](../../docs/harness-tax.md#submission-and-recovery).

## Setup

From the ELT-Environment repository root, install OpenHands in a separate
worker environment. The SDK requires a newer Pydantic than the ELT scoring
environment pins.

```bash
python3.12 -m venv .state/openhands-1.66.0
.state/openhands-1.66.0/bin/python -m pip install -r agents/openhands/requirements.txt
docker build -t elt-swe-openhands:1.66.0 agents/openhands/elt-swe-openhands
docker build -t elt-openhands-duckdb:1.66.0 \
  -f agents/openhands/elt-swe-openhands/DuckDB.Dockerfile agents/openhands/elt-swe-openhands
```

The DuckDB image also needs the `elt-swe-duckdb` Terraform mirror image
described in the [environment README](../../README.md). The generated-task
and ELT-Bench DuckDB evaluation launchers select the versioned worker and image
with `--agent openhands`. Give new evaluations a separate `--output` directory
from results produced with older OpenHands versions.

For standalone provider runs, set `LLM_API_KEY`, `ANTHROPIC_API_KEY`, or
`OPENAI_API_KEY` for the selected model. Use the worker Python from the setup
above to launch `agents/openhands/run.py`.

Before first run, make sure the ELT-Bench setup is complete (Docker network
`elt-docker_elt_network`, image `elt-swe-openhands:1.66.0`, Airbyte, and generated destination
inputs). See the top-level `../../README.md`.

## Run

First add `--dry-run` to check a matching installation. A live run resets
the selected schema and can incur costs.

```bash
source .state/openhands-1.66.0/bin/activate

# Snowflake, one task
python agents/openhands/run.py --destination snowflake --only books \
  --test_path ../ELT-Bench/inputs --elt_bench ../ELT-Bench/elt-bench/snowflake

# Databricks, one task
python agents/openhands/run.py --destination databricks --only books \
  --test_path ../ELT-Bench/inputs_databricks --elt_bench ../ELT-Bench/elt-bench/databricks

# Redshift, one task
python agents/openhands/run.py --destination redshift --only books \
  --test_path ../ELT-Bench/inputs_redshift --elt_bench ../ELT-Bench/elt-bench/redshift
```

The `--model` flag takes a LiteLLM-style `provider/model` string
(e.g. `anthropic/claude-opus-4-7`, `openai/gpt-4o`).

The no-summary pilot sets `ELT_PILOT_TRACE` to the trace directory. In that
mode the client and remote agent run with the condenser disabled.

Outside the pilot, OpenHands compacts history after 48 events or an estimated 32,000 input
tokens. The SDK keeps the original instructions and recent complete tool rounds
during ordinary compaction. Generating a summary uses a model call. Each
terminal observation waits up to two minutes without killing the command. Poll
with an empty terminal command if it reports that the process is still running.

Results go to
`agents/output/openhands-<model>-<suffix>-<destination>/<db>/openhands/result.json`
(with `stats.json` alongside), and logs go to `agents/logs/openhands/`.

## Evaluation

Use the [DuckDB launchers](../../docs/AGENT_STARTUP.md) for private replay.
For standalone cloud runs, see the [ELT-Bench evaluation instructions](https://github.com/wlu03/ELT-Bench/blob/55dcefcca9e51173c7871aca84c54b09f0137091/README.md)
and select the destination used by the agent.
