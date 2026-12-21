# OpenHands Agent for ELT-Bench

> **Runtime status:** the commands below expose implemented destination paths;
> they require real destination provisioning and do not by themselves prove a
> certified Airbyte/warehouse/dbt matrix. See
> [`../../docs/RUNTIME_STATUS.md`](../../docs/RUNTIME_STATUS.md).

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
`elt-docker_elt_network`, image `elt-swe`, Airbyte, and generated destination
inputs). See the top-level `../../README.md`.

## Run

```bash
source .state/openhands-1.66.0/bin/activate

# Snowflake
python agents/openhands/run.py --destination snowflake --model anthropic/claude-opus-4-7

# Databricks, one task
python agents/openhands/run.py --destination databricks --only books

# Redshift, rerun an existing result
python agents/openhands/run.py --destination redshift --only books --overwrite
```

The `--model` flag takes a LiteLLM-style `provider/model` string
(e.g. `anthropic/claude-opus-4-7`, `openai/gpt-4o`).

OpenHands compacts rolling history after 48 events or an estimated 32,000 input
tokens. The SDK keeps the original instructions and recent complete tool rounds
during ordinary compaction. Generating a summary uses a model call. Each
terminal observation waits up to two minutes without killing the command. Poll
with an empty terminal command if it reports that the process is still running.

Results go to
`../output/openhands-<model>-<suffix>-<destination>/<db>/openhands/result.json`
(with `stats.json` alongside), and logs go to `../logs/openhands/`.

## Evaluation

Use the top-level evaluation scripts and select the same destination as the
agent run. See `../../README.md` for the current evaluation command.
