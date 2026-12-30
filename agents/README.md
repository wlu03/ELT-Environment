# Agent runners

For a DuckDB task, start with the [operator guide](../docs/AGENT_STARTUP.md).
It lists all 11 clients, worker interpreters, image tags and checks.
The two runtime launchers select the DuckDB instructions automatically.
The shared [workspace reference](../src/elt_environment/duckdb_start.md)
is installed in `/workspace/documentation/`. Keep this operator README
outside the solver mount.

Each registered agent has its own directory. Pass the agent ID to the
benchmark evaluator with `--agent`.

| Agent ID | Entry point |
| --- | --- |
| `swe` | [swe-agent/run_elt.py](swe-agent/run_elt.py) |
| `claude` | [claude-agent/run.py](claude-agent/run.py) |
| `codex` | [codex-agent/run.py](codex-agent/run.py) |
| `openhands` | [openhands/run.py](openhands/run.py) |
| `spider` | [spider-agent/spider_agent/agent/agents.py](spider-agent/spider_agent/agent/agents.py) |
| `pi` | [pi/run.py](pi/run.py) |
| `mini-swe` | [mini-swe/run.py](mini-swe/run.py) |
| `opencode` | [opencode/run.py](opencode/run.py) |
| `codex-cli` | [codex-cli/run.py](codex-cli/run.py) |
| `deep-agents` | [deep-agents/run.py](deep-agents/run.py) |
| `minimax-code` | [minimax-code/run.py](minimax-code/run.py) |

The benchmark worker loads Spider's `PromptAgent` directly. The standalone
`spider-agent/run.py` requires the separate Snowflake setup.
For the six DuckDB-only clients, see the [shared build and smoke test](common/README.md).

## Cloud runners

The standalone `agents/run.py` dispatches `codex`, `claude`, `openhands`
and `swe` to Snowflake, Databricks or Redshift. The
[legacy Spider client](spider-agent/README.md) supports Snowflake only.
A live run resets the assigned namespace and can incur model and warehouse
charges. The offline tests do not establish live warehouse compatibility.

Start with a matching task release and a fresh installation. For a
self-contained release, use the public task directories as the release
root. For a split release, the benchmark root must provide
`setup/agent_workspace.md` and `setup/check_job_status.py`. The job helper
must declare the `--timeout` option used in the prompt. The
[historical ELT-Bench snapshot](https://github.com/wlu03/ELT-Bench/tree/55dcefcca9e51173c7871aca84c54b09f0137091)
used for DuckDB lacks these cloud prerequisites. Do not reuse a legacy
installation or insert notes into a solver workspace to bypass validation.

The [roster check](common/warehouse.py) verifies the installed assignments,
schemas, workspace references, helper and starter against the release.
It checks the helper's option declaration without executing task code.
A dry run cannot verify service connectivity or prove that a job terminates.

Use `--only` with a comma-separated list of task names. The launcher
validates the requested names before applying `--limit` in sorted order.
Use `--limit 0` for the complete selection. Record the selection, model,
budget and retry policy before the first run. Report skipped and failed
attempts separately. Keep the same retry policy in every condition.

Run cloud commands from `ELT-Environment/` and pass the sibling task paths
explicitly. All four accept `--dry-run` to check the installed task list.
Use the selected SDK's worker environment. SWE's dry run only needs
Python and PyYAML. The paths below assume a compatible cloud release.
This example uses the SWE dry run to print its command without
resetting the warehouse or requesting inference.

```bash
python agents/run.py swe --destination snowflake --only books \
  --test_path ../ELT-Bench/inputs --elt_bench ../ELT-Bench/elt-bench/snowflake \
  --dry-run
```

To test the shared prompt and dry runs on disposable local inputs, use
`.venv/bin/python -m unittest discover -s tests -p test_agent_prompts.py`.
These tests need no cloud release, credentials, Docker or model endpoint.

Build the base image for Codex and SWE-agent, then the Claude image if
needed. This checkout uses [OpenHands 1.66.0](openhands/README.md#setup)
with a versioned tag and a separate worker environment.

```bash
docker build -t elt-swe agents/swe-agent/docker/elt-swe
docker build -t elt-swe-claude agents/claude-agent/elt-swe-claude
docker build -t elt-swe-openhands:1.66.0 agents/openhands/elt-swe-openhands
```

Keep each condition's inputs, output directory and model budget separate.
Start each attempt with a clean workspace. Never reuse a previous run's
Airbyte objects, Terraform state, dbt output or staging prefix. The
host-only reset file stays outside the solver mount. The solver's
`config.yaml` and state contain scoped connection details and must
also stay private.
