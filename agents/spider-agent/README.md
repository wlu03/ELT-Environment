# Spider-Agent for Snowflake

This is the legacy ELT-Bench adaptation of [xlang-ai's Spider-Agent](https://github.com/xlang-ai/Spider2).
It runs Snowflake tasks separately from the [unified launcher](../README.md).
Changing the input path cannot select Databricks or Redshift. Review
the [cloud release requirements](../README.md#cloud-runners) before use.

## Check one task without running a model

Use a matching Snowflake release and a fresh installation. The historical
checkout used for DuckDB does not supply the required cloud workspace.
Run the following commands from this directory. The dry run uses only
Python and PyYAML. It checks the selected files and assignments against
the release without using Docker, resetting a schema or calling a model.

```bash
python -m pip install PyYAML
python run.py --dry-run --example_name books
python run.py --dry-run --example_index "0-2,7"
```

Use either an exact task name or zero-based indices in the sorted release.
Ranges include both ends. The default selection is **all tasks**. Use
`--test_path` for the installed root and `--elt_bench` for the matching
release directory containing the task subdirectories. The defaults locate
the ELT-Bench checkout and its `inputs` and `elt-bench/snowflake` directories.

## Run a live attempt

Use an isolated Python environment. Python 3.12 was tested. Install the
[host requirements](requirements.txt) and use the local image and network
from the benchmark deployment. If the image is absent, the build context
is [spider_agent/images/elt_agent-image](spider_agent/images/elt_agent-image/Dockerfile).

```bash
python -m pip install -r requirements.txt
docker image inspect elt_agent-image --format '{{.Id}}'
docker network inspect elt-docker_elt_network --format '{{.Name}}'
```

Provide only the selected model's credential to the host. The default
`gpt-4o` uses `OPENAI_API_KEY`. The other [transport choices](spider_agent/agent/models.py)
include `claude` models with `ANTHROPIC_API_KEY` and `accounts/fireworks/`
models with `FIREWORKS_API_KEY`. Check availability in the chosen account.
The following example **resets the assigned Snowflake schema and can incur
model, warehouse and connector costs**. Use a disposable deployment with
fresh Airbyte resources. Keep run outputs and credentials private.

```bash
python run.py --example_name books --model gpt-4o --suffix trial1 \
  --max_steps 100 --max_tokens 2500 --max_memory_length 25
```

The launcher checks the credential variable, Docker image and network
before resetting a selected schema. It uses the same namespace preparation
as the other cloud runners. A host credential override can be passed via
`--credential`. The solver receives its assigned `config.yaml`, the public
requirements, field references, provider file and job checker in a fresh
workspace. Administrative `*_credential.json` files and earlier attempts
stay outside that workspace. SQL actions use the assigned credentials.
See Snowflake's [key-pair connection settings](https://docs.snowflake.com/en/developer-guide/python-connector/python-connector-connect)
and [fixed-size samples](https://docs.snowflake.com/en/sql-reference/constructs/sample).

## Compare attempts

- Use a fresh suffix for any change to model, instructions, image or
  budget. Run the same task list and retry policy for each condition.
- The client exposes eight actions. A parsed action runs once. Repeating a
  poll consumes another step. Reference plans are disabled. A provider
  refusal ends the request without additional wording. Transient calls
  get at most three attempts. Context overflow can trim earlier complete
  turns once, retaining the instruction and current observation.
- `Terminate(output="/workspace/elt")` ends the session. Only independent
  evaluation determines task correctness. Keep unfinished and failed
  attempts in the run report.
- Outputs live under `output/<model>-<suffix>/<task>/` by default. An
  existing `spider/result.json` skips that task before reset on a live run.
  A dry run validates the full selection even when prior results exist.
  `--retry_failed` retries unfinished or explicitly failed sessions.
  `--overwriting` reruns all selected tasks. A previous directory is moved
  to `.previous` under the output root when the new workspace is ready.
  Neither option restores the previous warehouse.

## Offline checks

From `ELT-Environment/`, run the shared prompt and release checks.

```bash
.venv/bin/python -m unittest discover -s tests -p test_agent_prompts.py
```

They compare the task wording with the other cloud clients and exercise
the actual Spider and SWE dry runs with temporary inputs. The tests reject
extra files and incompatible releases without needing a warehouse.

The transports use the providers' documented endpoints for
[Claude](https://platform.claude.com/docs/en/api/messages/create),
[Azure](https://learn.microsoft.com/en-us/azure/ai-foundry/openai/api-version-lifecycle),
[Gemini](https://ai.google.dev/gemini-api/docs/openai),
[DeepSeek](https://api-docs.deepseek.com/),
[Fireworks](https://docs.fireworks.ai/tools-sdks/openai-compatibility),
[Groq](https://console.groq.com/docs/openai) and
[Together](https://docs.together.ai/docs/openai-api-compatibility).
The offline checks cannot establish live provider access, pricing or model availability.
