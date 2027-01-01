"""Launch an agent in the attempt's workspace with its scoped model transport.

Run by runner.py; not imported into the training process. Provider keys here
are per-attempt gateway tokens, never Tinker or commercial provider keys.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import secrets
import shutil
import subprocess
import sys
import time
import types
import urllib.request
from pathlib import Path
from tempfile import TemporaryFile

SHORTLIST_AGENTS = ("pi", "mini-swe", "opencode", "codex-cli", "deep-agents", "minimax-code")
FOLDERS = {
    "spider": "spider-agent",
    "swe": "swe-agent",
    "codex": "codex-agent",
    "claude": "claude-agent",
    "openhands": "openhands",
    **{agent: agent for agent in SHORTLIST_AGENTS},
}

SWE_STARTUP_FAILURES = frozenset({
    "swe_rex_docker_start_failed",
    "swe_rex_container_unavailable",
    "swe_rex_relay_unavailable",
})
SWE_SHELL_RECOVERY_FAILED = "swe_shell_recovery_failed"
SWE_TOOL_STATE_FAILED = "swe_tool_state_failed"
SWE_RUNTIME_FAILURES = frozenset({SWE_SHELL_RECOVERY_FAILED, SWE_TOOL_STATE_FAILED})
PRIVATE_SDK_DOCKER_FLAGS = ("--cap-drop=ALL", "--security-opt=no-new-privileges", "--read-only")
DUCKDB_AGENTS = ("swe", "openhands", "claude", "codex", "spider", *SHORTLIST_AGENTS)
SHORTLIST_IMAGE = "elt-duckdb-shortlist:20261208"
MINIMAX_CODE_IMAGE = "elt-minimax-code-duckdb:0.8.5"
UNIQUE_CHAT_TOOL_ID_AGENTS = frozenset({"openhands", "minimax-code"})
SHORTLIST_RESULT_PREFIX = "ELT_HARNESS_RESULT "
OPENHANDS_RELEASE = "1.66.0"
OPENHANDS_DUCKDB_IMAGE = f"elt-openhands-duckdb:{OPENHANDS_RELEASE}"


DUCKDB_TASK = """Build and run an Airbyte → DuckDB → dbt pipeline in /workspace.
Read documentation/duckdb_start.md for the workspace layout, then
documentation/README.md, data_model.yaml and schemas/ for the task.
Use the settings in config.yaml. Preserve the supplied inputs and provider
declaration in elt/main.tf. Work under /workspace/elt and keep credentials
out of messages and source files.

1. Configure the assigned sources, DuckDB destination and connections in
   Terraform. Include all configured streams in configurations.streams.
   Validate and apply your configuration. Keep elt/terraform.tfstate.
{check}2. Sync one connection at a time. Use python /workspace/wait_for_job.py
   with the returned job ID. Confirm success before triggering the next sync.
   Start dbt only after all syncs succeed.
3. Derive the requested outputs from the loaded data using one dbt project
   and profile elt_environment. Use the Python duckdb package for inspection.
   Run dbt run --profiles-dir /workspace from the project, verify the final
   tables in elt_models and leave your working source files in place."""

# Tool directions are the only runner-specific preamble. Keep task IDs, container
# names and model metadata out of the client-visible instructions.
DUCKDB_TOOLS = {
    "swe": "Your shell starts in /workspace. Use one tool call per response and wait for its result.",
    "claude": (
        "Your working directory is /workspace. Use Read, Write, Edit, Glob and Grep "
        "for files and Bash for commands. Wait for each tool result."
    ),
    "openhands": (
        "Your working directory is /workspace. Use file_editor, grep and glob for files "
        "and terminal for commands. Wait for each tool result."
    ),
}


def duckdb_task_prompt(*, agent_feedback: bool = False, swe: bool = False) -> str:
    """Keep the task contract identical across the private DuckDB workers."""
    check = ""
    if agent_feedback:
        check = "   Run python /workspace/check_streams.py and correct any missing streams.\n"
    finish = "\nFinish with the submit tool after verifying the pipeline." if swe else ""
    return DUCKDB_TASK.format(check=check) + finish


def configure_swe_duckdb(templates: dict, *, agent_feedback: bool = False) -> None:
    # Keep the native Jinja state footer and one-call protocol.
    templates["system_template"] = DUCKDB_TOOLS["swe"]
    _, footer, state = templates["instance_template"].partition("(Open file:")
    templates["instance_template"] = (
        duckdb_task_prompt(agent_feedback=agent_feedback, swe=True) + "\n\n" + footer + state
    ).rstrip()


class SWEStartupError(RuntimeError):
    pass


def write_swe_status(spec: dict, **status) -> None:
    target = Path(spec["result_file"])
    temporary = target.with_suffix(".tmp")
    temporary.touch(mode=0o600)
    temporary.write_text(json.dumps(status))
    temporary.replace(target)


def recover_swe_shell(interrupt, communicate) -> None:
    """Wait for the interrupted shell to acknowledge a fresh command."""
    interrupt()
    for _ in range(2):
        marker = secrets.token_hex(16)
        output = communicate(
            f"printf '\\n%s%s\\n' '{marker[:16]}' '{marker[16:]}'", timeout=5, check="warn",
        )
        if marker in output.splitlines():
            return
    raise RuntimeError(SWE_SHELL_RECOVERY_FAILED)


def read_swe_tool_state(state_command: str, communicate) -> dict:
    """Read a JSON state record even when a background job writes to the terminal."""
    for _ in range(2):
        marker = secrets.token_hex(16)
        output = communicate(
            "printf '\\n%s%s%s%s%s\\n' "
            f"'SWE_STATE_BEGIN' '{marker}' \"$({state_command})\" 'SWE_STATE_END' '{marker}'",
            check="warn",
        )
        _, start, rest = output.partition("SWE_STATE_BEGIN" + marker)
        payload, end, _ = rest.partition("SWE_STATE_END" + marker)
        if start and end:
            try:
                state = json.loads(payload)
            except ValueError:
                continue
            if isinstance(state, dict):
                return state
    raise RuntimeError(SWE_TOOL_STATE_FAILED)


def load(path: Path):
    spec = importlib.util.spec_from_file_location("elt_vendored_runner", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def start_duckdb_host_solver(spec: dict, name: str, workspace: Path) -> None:
    network = subprocess.check_output(
        ["docker", "network", "inspect", "--format", "{{.Internal}}", spec["network"]],
        text=True, timeout=20,
    ).strip()
    if network != "true":
        raise ValueError("DuckDB workers require the private solver network")
    subprocess.run([
        "docker", "run", "--rm", "--detach", "--pull=never", "--name", name,
        "--network", spec["network"], "--network-alias", "elt-solver",
        *PRIVATE_SDK_DOCKER_FLAGS, "--pids-limit=256", "--memory=4g", "--cpus=2",
        "--tmpfs", "/tmp:rw,exec,nosuid,size=512m", "--tmpfs", "/root:rw,exec,nosuid,size=128m",
        "-v", f"{workspace.resolve()}:/workspace", "-v", f"{spec['duckdb_storage']}:/duckdb",
        "-w", "/workspace", "--entrypoint", "sleep", spec["image"], "infinity",
    ], capture_output=True, check=True, timeout=180)


def spider_duckdb_environment(base, spec: dict):
    import docker
    from spider_agent.envs.spider_agent import DEFAULT_TIME_OUT

    class DuckDBSpiderEnvironment(base):
        def _construct_container(self):
            host = os.environ.get("DOCKER_HOST")
            if host and not os.environ.get("DOCKER_CONTEXT"):
                self.docker_client = docker.from_env(timeout=DEFAULT_TIME_OUT + 10)
            else:
                endpoint = subprocess.check_output(
                    ["docker", "context", "inspect", "--format", "{{.Endpoints.docker.Host}}"],
                    text=True, timeout=10,
                ).strip()
                self.docker_client = docker.DockerClient(base_url=endpoint, timeout=DEFAULT_TIME_OUT + 10)
            start_duckdb_host_solver(spec, self.container_name, Path(self.mnt_dir))
            self.container = self.docker_client.containers.get(self.container_name)
            return self.container

        def create_file_action(self, action):
            return self.controller.create_file(action.filepath, action.code) or f"Created {action.filepath}"

        def edit_file_action(self, action):
            return self.controller.edit_file(action.filepath, action.code) or f"Edited {action.filepath}"

    return DuckDBSpiderEnvironment


def configure_spider_duckdb(agent, spec: dict) -> None:
    from spider_agent.agent.action import Bash, CreateFile, EditFile, LOCAL_DB_SQL, Terminate

    agent._AVAILABLE_ACTION_CLASSES = [Bash, Terminate, CreateFile, EditFile, LOCAL_DB_SQL]
    descriptions = {
        Terminate: """
## Terminate Action
After verifying the pipeline, use Terminate(output="SUCCESS"). If blocked after
retries, use Terminate(output="FAIL"). Leave the SQL models in the dbt project
and the tables in DuckDB. No separate export is needed.
""",
        LOCAL_DB_SQL: """
## SQL Action
Inspect DuckDB after the syncs have finished. To list tables use
LOCAL_DB_SQL(file_path="/duckdb/warehouse.duckdb", command="SHOW ALL TABLES", output="direct")
Use output="direct" and limit row previews.
""",
    }
    actions = "".join(descriptions.get(action) or action.get_action_description()
                      for action in agent._AVAILABLE_ACTION_CLASSES)
    agent.system_message = (
        f"Your working directory is {agent.work_dir}. Use one action per step. "
        f"You have at most {agent.max_steps} steps. Use the available actions below.\n\n"
        f"{actions}\n\n{duckdb_task_prompt(agent_feedback=spec.get('agent_feedback', False))}\n\n"
        "Put Terraform resources in /workspace/elt/resources.tf. "
        'Prefix a brief progress update with "Thought: " and the next action with '
        '"Action: ". Wait for its result before issuing another action.'
    )
    agent.history_messages[0]["content"][0]["text"] = agent.system_message


def run_spider(spec: dict, root: Path):
    module = types.ModuleType("spider_agent.agent.models")

    def call_llm(body):
        request = urllib.request.Request(
            spec["host_url"] + "/chat/completions",
            json.dumps(body).encode(),
            {"Content-Type": "application/json", "Authorization": "Bearer " + spec["token"]},
        )
        with urllib.request.urlopen(request, timeout=spec["timeout_s"]) as response:
            reply = json.load(response)
        return True, reply["choices"][0]["message"]["content"], 0.0

    module.call_llm = call_llm
    sys.modules[module.__name__] = module
    sys.path.insert(0, str(root / FOLDERS["spider"]))
    from common import prepare_destination
    from common.attempts import copy_solver_input
    from spider_agent.agent.agents import PromptAgent
    from spider_agent.envs.spider_agent import Spider_Agent_Env

    duckdb = spec["destination"] == "duckdb"
    source = Path(spec["inputs_root"]) / spec["task_id"]
    if duckdb:
        public_input = Path(spec["workspace"])
        environment = spider_duckdb_environment(Spider_Agent_Env, spec)
        setup = []
    else:
        prepare_destination(spec["destination"], source)
        public_input = Path(spec["attempt_root"]) / "spider-input"
        environment = Spider_Agent_Env
        setup = [{"type": "copy_all_subfiles", "parameters": {"dirs": [str(public_input)]}}]
        copy_solver_input(source, public_input)
    if duckdb:
        shutil.copytree(source, public_input, ignore=shutil.ignore_patterns("*_credential.json"))
    instruction = (
        "You are required to build an ELT pipeline by extracting data from multiple sources, "
        "such as custom APIs, Postgres, MongoDB, flat files and cloud service S3. The extracted "
        "data will be loaded into a target system, Snowflake, followed by writing transformation "
        "queries to construct final tables for downstream use."
    )
    if duckdb:
        instruction = duckdb_task_prompt(agent_feedback=spec.get("agent_feedback", False))
    options = {"max_tokens": spec["max_tokens"]}
    agent = PromptAgent(model="tinker", max_memory_length=25, max_steps=spec["max_turns"], **options)
    env = None
    try:
        env = environment(
            env_config={
                "init_args": {
                    "name": spec["container_name"],
                    "work_dir": "/workspace",
                    "network": spec["network"],
                },
                "image_name": spec["image"],
            },
            task_config={"instance_id": spec["task_id"], "instruction": instruction, "config": setup},
            cache_dir=str(Path(spec["attempt_root"]) / "cache"),
            mnt_dir=spec["workspace"],
        )
        agent.set_env_and_task(env)
        if duckdb:
            configure_spider_duckdb(agent, spec)
        done, result = agent.run()
        trajectory = agent.get_trajectory()
        if not duckdb:
            env.post_process()
        Path(spec["result_file"]).write_text(
            json.dumps({"finished": done, "result": result, **trajectory}, default=str)
        )
    finally:
        subprocess.run(
            ["docker", "rm", "-f", spec["container_name"]], capture_output=True, check=False
        )
        if duckdb and env is not None:
            env.docker_client.close()


def run_swe(spec: dict, root: Path):
    import yaml

    if os.environ.get("ELT_PILOT_TRACE"):
        # SWE calls this submodule directly. LiteLLM 1.114 does not load it on import.
        import litellm.cost_calculator  # noqa: F401

    swe_root = root / FOLDERS["swe"]
    sys.path.insert(0, str(swe_root))
    upstream = load(swe_root / "run_elt.py")
    from common import prepare_destination
    from sweagent.run.hooks.abstract import RunHook
    from sweagent.run.run_single import RunSingle, RunSingleConfig

    inputs = Path(spec["inputs_root"]) / spec["task_id"]
    duckdb = spec["destination"] == "duckdb"
    if not duckdb:
        prepare_destination(spec["destination"], inputs)
    upstream.copy_task_input(inputs, Path(spec["workspace"]))
    config_path = Path(spec["attempt_root"]) / "swe.yaml"
    upstream.write_destination_config(spec["destination"], config_path)
    config = yaml.safe_load(config_path.read_text())
    docker_args = ["--network", spec["network"], "-v", spec["workspace"] + ":/workspace"]
    if duckdb:
        docker_args.extend(["-v", spec["duckdb_storage"] + ":/duckdb"])
        # A single sync routinely outlasts SWE's 30 s default. Keep explicit
        # command limits and the existing per-attempt wall and model budgets.
        config["agent"]["tools"].setdefault("execution_timeout", 120)
        configure_swe_duckdb(config["agent"]["templates"], agent_feedback=spec.get("agent_feedback", False))
    if spec.get("agent_feedback"):
        from sweagent.tools.parsing import FunctionCallingParser

        parser = config["agent"]["tools"]["parse_function"]
        parser["error_message"] = parser.get("error_message", FunctionCallingParser().error_message) + """
Send one tool call per turn, using only its advertised arguments.
The bash tool takes command only. To edit a file, call open with its path first,
then call edit with search, replace, and replace-all.
"""
    config.setdefault("agent", {})["model"] = {
        "name": "openai/gpt-4.1",
        "api_base": spec["host_url"],
        "api_key": spec["token"],
        "per_instance_cost_limit": 0,
        "total_cost_limit": 0,
        "completion_kwargs": {"max_tokens": spec["max_tokens"]},
    }
    deployment = {"type": "docker", "image": spec["image"], "docker_args": docker_args}
    if duckdb and spec.get("duckdb_control_port"):
        try:
            deployment = start_private_swe(spec, docker_args)
        except SWEStartupError as failure:
            write_swe_status(spec, startup_failure=str(failure))
            raise
    config["env"] = {
        "repo": {"type": "preexisting", "repo_name": "workspace"},
        "deployment": deployment,
    }
    config["problem_statement"] = {"type": "empty", "id": spec["task_id"]}
    config["output_dir"] = str(Path(spec["attempt_root"]) / "swe-results")
    empty_env = Path(spec["attempt_root"]) / "empty.env"
    empty_env.touch()
    config["env_var_path"] = str(empty_env)
    os.chdir(swe_root)
    run = RunSingle.from_config(RunSingleConfig.model_validate(config))
    runtime_failure = None

    def record_runtime_failure(reason):
        nonlocal runtime_failure
        if runtime_failure is None:
            runtime_failure = reason
            write_swe_status(spec, runtime_failure=reason)

    if duckdb:
        upstream_interrupt = run.env.interrupt_session

        def interrupt_session():
            try:
                recover_swe_shell(upstream_interrupt, run.env.communicate)
            except Exception:
                record_runtime_failure(SWE_SHELL_RECOVERY_FAILED)
                raise

        def get_tool_state(state_command, env):
            try:
                return read_swe_tool_state(state_command, env.communicate)
            except Exception:
                record_runtime_failure(SWE_TOOL_STATE_FAILED)
                raise

        run.env.interrupt_session = interrupt_session
        run.agent.tools._get_state = get_tool_state

    class ExitStatusHook(RunHook):
        def on_instance_completed(self, *, result):
            write_swe_status(spec, exit_status=result.info.get("exit_status"), runtime_failure=runtime_failure)

    run.add_hook(ExitStatusHook())
    if deployment["type"] == "docker":
        run.env.deployment._get_container_name = lambda: spec["container_name"]
    try:
        run.run()
    finally:
        run.env.close()


def start_private_swe(spec: dict, docker_args: list[str]) -> dict:
    token = secrets.token_urlsafe(32)
    name = spec["container_name"]
    server = ["--entrypoint", "swerex-remote", spec["image"]]
    if spec["image"] == "elt-swe-duckdb":
        launcher = Path(__file__).with_name("swe_rex_server.py").read_text(encoding="utf-8")
        server = ["--entrypoint", "python", spec["image"], "-I", "-c", launcher]
    command = [
        "docker", "run", "--rm", "--detach", "--pull=never",
        "--name", name, "--network-alias", "elt-solver",
        "--cap-drop=ALL", "--security-opt=no-new-privileges", "--pids-limit=256",
        "--memory=4g", "--cpus=2", "--read-only",
        "--tmpfs", "/tmp:rw,exec,nosuid,size=512m",
        "--tmpfs", "/root:rw,exec,nosuid,size=64m",
        *docker_args, *server, "--auth-token", token,
    ]
    host, port = "http://127.0.0.1", spec["duckdb_control_port"]
    request = urllib.request.Request(f"{host}:{port}/is_alive", headers={"X-API-Key": token})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for _ in range(2):
        try:
            result = subprocess.run(command, capture_output=True, timeout=180)
        except (OSError, subprocess.TimeoutExpired):
            raise SWEStartupError("swe_rex_docker_start_failed") from None
        if result.returncode:
            raise SWEStartupError("swe_rex_docker_start_failed")
        deadline = time.monotonic() + 45
        while time.monotonic() < deadline:
            try:
                with opener.open(request, timeout=2) as response:
                    if response.status == 200:
                        return {"type": "remote", "host": host, "port": port, "auth_token": token,
                                "timeout": 30}
            except OSError:
                pass
            time.sleep(0.5)
        failure = (
            "swe_rex_relay_unavailable" if local_swe_is_ready(name, token)
            else "swe_rex_container_unavailable"
        )
        subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=20)
    raise SWEStartupError(failure)


def local_swe_is_ready(name: str, token: str) -> bool:
    script = """
import sys
from urllib.request import Request, urlopen
request = Request("http://127.0.0.1:8000/is_alive", headers={"X-API-Key": sys.stdin.read()})
with urlopen(request, timeout=2) as response:
    sys.exit(response.status != 200)
"""
    try:
        result = subprocess.run(
            ["docker", "exec", "-i", name, "python", "-c", script],
            input=token.encode(), capture_output=True, timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0


async def run_sdk(spec: dict, root: Path):
    agent = spec["agent"]
    upstream = load(root / FOLDERS[agent] / "run.py")
    upstream.IMAGE_NAME = spec["image"]
    upstream.NETWORK_NAME = spec["network"]
    if spec["destination"] != "duckdb":
        task_dir = Path(spec["inputs_root"]) / spec["task_id"]
        namespace = upstream.prepare_destination(spec["destination"], task_dir, None)
        upstream.prepare_destination = lambda *_: namespace
    model = "tinker"
    if agent == "codex":
        from openai import AsyncOpenAI

        from agents import set_default_openai_client, set_tracing_disabled

        if spec["destination"] == "duckdb":
            configure_codex_duckdb(upstream, spec)
        set_tracing_disabled(True)
        set_default_openai_client(
            AsyncOpenAI(
                base_url=spec["host_url"],
                api_key=spec["token"],
                max_retries=0,
                timeout=spec["timeout_s"],
            ),
            use_for_tracing=False,
        )
    elif agent == "claude":
        model_url = spec["container_url"]
        if spec["destination"] == "duckdb":
            configure_claude_duckdb(upstream, spec)
            model_url = "http://elt-model:7802/v1"
        os.environ["ANTHROPIC_BASE_URL"] = model_url.removesuffix("/v1")
        os.environ["ANTHROPIC_API_KEY"] = spec["token"]
        os.environ["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] = "1"
        model = "claude-sonnet-4-5"
    else:
        original_llm = upstream.LLM
        model_url = spec["container_url"]
        if spec["destination"] == "duckdb":
            configure_openhands_duckdb(upstream, spec)
            model_url = "http://elt-model:7802/v1"
        else:
            upstream.AGENT_SERVER_PORT = spec["openhands_port"]

        def llm(**kwargs):
            return original_llm(**kwargs, base_url=model_url)

        upstream.LLM = llm
        model = "openai/gpt-4.1"
    out_dir = Path(spec["workspace"])
    out_dir.mkdir(parents=True, exist_ok=True)
    result = out_dir / (agent if agent != "codex" else "codex") / "result.json"
    await upstream._run_task_body(
        db=spec["task_id"],
        destination=spec["destination"],
        credential=None,
        instance_id=spec["attempt_id"] + "/" + spec["task_id"],
        experiment_id=spec["attempt_id"],
        out_dir=out_dir,
        result_path=result,
        inputs_root=Path(spec["inputs_root"]),
        model=model,
        max_turns=spec["max_turns"] + 1,
    )
    result_data = json.loads(result.read_text())
    Path(spec["result_file"]).write_text(json.dumps(result_data))
    incomplete = agent in {"openhands", "codex"} and result_data.get("exit_status") == "incomplete"
    if not result_data.get("finished", False) and not incomplete:
        raise RuntimeError("vendored SDK reported an unsuccessful session")


def start_duckdb_model_relay(spec: dict) -> None:
    relay = spec["model_relay_name"]
    subprocess.run([
        "docker", "run", "--rm", "--detach", "--pull=never", "--name", relay,
        "--network", "bridge", *PRIVATE_SDK_DOCKER_FLAGS, "--pids-limit=64", "--memory=128m",
        "--entrypoint", "python", spec["image"], "/opt/elt/model_relay.py", str(spec["model_bridge_port"]),
    ], capture_output=True, check=True, timeout=180)
    subprocess.run([
        "docker", "network", "connect", "--alias", "elt-model", spec["network"], relay,
    ], capture_output=True, check=True, timeout=120)


def run_shortlist(spec: dict) -> None:
    """Use the checkout's launcher with the image's pinned client binaries."""
    if spec["destination"] != "duckdb":
        raise ValueError("the shortlist workers require a DuckDB task")
    root = Path(spec["agents_root"])
    launcher = (root / FOLDERS[spec["agent"]] / "run.py").resolve(strict=True)
    helper = (root / "common/duckdb_client.py").resolve(strict=True)
    network = subprocess.check_output(
        ["docker", "network", "inspect", "--format", "{{.Internal}}", spec["network"]],
        text=True, timeout=20,
    ).strip()
    if network != "true":
        raise ValueError("the shortlist workers require the private solver network")
    workspace = Path(spec["workspace"])
    source = Path(spec["inputs_root"]) / spec["task_id"]
    shutil.copytree(source, workspace, ignore=shutil.ignore_patterns("*_credential.json"))
    start_duckdb_model_relay(spec)
    prompt = duckdb_task_prompt(agent_feedback=spec.get("agent_feedback", False))
    command = [
        "docker", "run", "--rm", "-i", "--pull=never", "--name", spec["container_name"],
        "--network", spec["network"], "--network-alias", "elt-solver", *PRIVATE_SDK_DOCKER_FLAGS,
        "--pids-limit=256", "--memory=4g", "--cpus=2",
        "--tmpfs", "/tmp:rw,exec,nosuid,size=768m", "--tmpfs", "/root:rw,exec,nosuid,size=128m",
        "-v", f"{workspace}:/workspace", "-v", f"{spec['duckdb_storage']}:/duckdb",
        "-v", f"{launcher}:/opt/elt/run_harness.py:ro",
        "-v", f"{helper}:/opt/elt/common/duckdb_client.py:ro",
        "-w", "/workspace", "-e", "ELT_BRIDGE_TOKEN",
        "--entrypoint", "/opt/elt/harness-python/bin/python", spec["image"], "/opt/elt/run_harness.py",
    ]
    settings = {key: spec[key] for key in ("agent", "max_turns", "context_length", "max_tokens")}
    receipt = None
    with TemporaryFile(mode="w+t", encoding="utf-8") as request:
        json.dump({**settings, "prompt": prompt, "native_summary": os.getenv("ELT_PILOT_ARM") == "original"}, request)
        request.seek(0)
        with subprocess.Popen(
            command, env={**os.environ, "ELT_BRIDGE_TOKEN": spec["token"]}, stdin=request,
            stdout=subprocess.PIPE, text=True, errors="replace",
        ) as process:
            for line in process.stdout:
                print(line, end="", flush=True)
                if line.startswith(SHORTLIST_RESULT_PREFIX):
                    receipt = line.removeprefix(SHORTLIST_RESULT_PREFIX)
            code = process.wait()
    if receipt is not None:
        result = json.loads(receipt)
        if (not isinstance(result, dict) or not isinstance(result.get("finished"), bool)
                or not isinstance(result.get("exit_status"), str)):
            raise RuntimeError("invalid shortlist harness result")
        Path(spec["result_file"]).write_text(json.dumps({
            "agent": spec["agent"], "finished": code == 0 and result["finished"],
            "exit_status": result["exit_status"],
            **({"continuations": result["continuations"]} if "continuations" in result else {}),
        }))
    if code:
        raise subprocess.CalledProcessError(code, command)
    if receipt is None:
        raise RuntimeError("shortlist harness did not report a result")


def configure_codex_duckdb(upstream, spec: dict) -> None:
    upstream.prepare_destination = lambda *_: "elt_models"
    upstream.get_destination = lambda _: types.SimpleNamespace(display_name="DuckDB")
    upstream.TASK_INSTRUCTION = duckdb_task_prompt(agent_feedback=spec.get("agent_feedback", False))
    upstream.ensure_container = lambda name, workspace: start_duckdb_host_solver(spec, name, workspace)


def configure_claude_duckdb(upstream, spec: dict) -> None:
    upstream.prepare_destination = lambda *_: "elt_models"
    upstream.get_destination = lambda _: types.SimpleNamespace(display_name="DuckDB")
    upstream.TASK_INSTRUCTION = duckdb_task_prompt(agent_feedback=spec.get("agent_feedback", False))
    upstream.SYSTEM_PROMPT_TEMPLATE = DUCKDB_TOOLS["claude"]

    def start_container(name, workspace):
        start_duckdb_model_relay(spec)
        env = {**os.environ, "CLAUDE_CONFIG_DIR": "/tmp/claude"}
        subprocess.run([
            "docker", "run", "--rm", "--detach", "--pull=never", "--name", name,
            "--network", spec["network"], "--network-alias", "elt-solver", *PRIVATE_SDK_DOCKER_FLAGS,
            "--pids-limit=256", "--memory=4g", "--cpus=2",
            "--tmpfs", "/tmp:rw,exec,nosuid,size=512m", "--tmpfs", "/root:rw,exec,nosuid,size=128m",
            "-v", f"{workspace.resolve()}:/workspace", "-v", f"{spec['duckdb_storage']}:/duckdb",
            "-w", "/workspace", "-e", "ANTHROPIC_API_KEY", "-e", "ANTHROPIC_BASE_URL",
            "-e", "CLAUDE_CONFIG_DIR",
            *([] if os.getenv("ELT_PILOT_ARM") == "original" else
              ["-e", "DISABLE_AUTO_COMPACT=1", "-e", "DISABLE_COMPACT=1"]),
            *(arg for key, value in upstream.CONTAINER_ENV_FIXED.items() for arg in ("-e", f"{key}={value}")),
            "--entrypoint", "sleep", spec["image"], "infinity",
        ], env=env, capture_output=True, check=True, timeout=180)

    upstream.ensure_container = start_container


def configure_openhands_duckdb(upstream, spec: dict) -> None:
    upstream.AGENT_SERVER_PORT = spec["duckdb_control_port"]
    upstream.prepare_destination = lambda *_: "elt_models"
    upstream.get_destination = lambda _: types.SimpleNamespace(display_name="DuckDB")
    upstream.TASK_INSTRUCTION = duckdb_task_prompt(agent_feedback=spec.get("agent_feedback", False))
    upstream.SYSTEM_PROMPT_TEMPLATE = DUCKDB_TOOLS["openhands"]

    def start_container(name, workspace, port, session_key, env_extra=None):
        start_duckdb_model_relay(spec)
        image = spec["image"]
        network = spec["network"]
        credentials = {"SESSION_API_KEY": session_key, **(env_extra or {})}
        ephemeral_env = {**os.environ, **credentials}
        env_flags = [arg for key in credentials for arg in ("-e", key)]
        subprocess.run([
            "docker", "run", "--rm", "--detach", "--pull=never", "--name", name,
            "--network", network, "--network-alias", "elt-solver", *PRIVATE_SDK_DOCKER_FLAGS,
            "--pids-limit=256", "--memory=4g", "--cpus=2",
            "--tmpfs", "/tmp:rw,exec,nosuid,size=512m", "--tmpfs", "/root:rw,exec,nosuid,size=128m",
            "-v", f"{workspace.resolve()}:/workspace", "-v", f"{spec['duckdb_storage']}:/duckdb",
            "-w", "/workspace", *env_flags,
            "-e", "OH_CONVERSATIONS_PATH=/tmp/openhands/conversations",
            "-e", "OH_BASH_EVENTS_DIR=/tmp/openhands/bash_events",
            "--entrypoint", "python", image,
            "-m", "openhands.agent_server", "--host", "0.0.0.0", "--port", "8000",
        ], env=ephemeral_env, capture_output=True, check=True, timeout=180)
        upstream._wait_for_agent_server(f"http://127.0.0.1:{port}/", max(300, upstream.AGENT_SERVER_READY_TIMEOUT_SEC))

    upstream.ensure_container = start_container


def main():
    spec = json.loads(Path(sys.argv[1]).read_text())
    if os.getenv("ELT_PILOT_TRACE"):
        import pilot_trace
        pilot_trace.secrets.add(spec["token"])
        pilot_trace.emit("trajectory",stage="worker",container=spec["container_name"])
    root = Path(spec["agents_root"])
    sys.path.insert(0, str(root))
    os.environ.update(
        {
            "OPENAI_API_KEY": spec["token"],
            "LLM_API_KEY": spec["token"],
            "OPENAI_BASE_URL": spec["host_url"],
            "OPENAI_API_BASE": spec["host_url"],
        }
    )
    if spec["agent"] == "spider":
        run_spider(spec, root)
    elif spec["agent"] == "swe":
        run_swe(spec, root)
    elif spec["agent"] in SHORTLIST_AGENTS:
        run_shortlist(spec)
    else:
        asyncio.run(run_sdk(spec, root))


if __name__ == "__main__":
    main()
