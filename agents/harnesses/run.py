"""Run a pinned shortlist harness inside the attempt's private DuckDB container."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
from uuid import UUID, uuid4

URL = "http://elt-model:7802/v1"
MODEL = "elt-inkling"
WORKSPACE = "/workspace"
RESULT_PREFIX = "ELT_HARNESS_RESULT "
OPENCODE_TOOLS = ("read", "write", "edit", "glob", "grep", "shell")


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def cli(args: list[str], *, prompt: str | None = None, env: dict | None = None) -> None:
    io = {"stdin": subprocess.DEVNULL} if prompt is None else {"input": prompt}
    subprocess.run(args, text=True, cwd=WORKSPACE, env=env, check=True, **io)


def pi_exit_status(args: list[str]) -> str:
    status = None
    with subprocess.Popen(args, cwd=WORKSPACE, stdin=subprocess.DEVNULL,
                          stdout=subprocess.PIPE, text=True, errors="replace") as process:
        for line in process.stdout:
            print(line, end="", flush=True)
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if isinstance(event, dict) and event.get("type") == "message_end":
                message = event.get("message", {})
                if message.get("role") == "assistant":
                    status = message.get("stopReason")
        if code := process.wait():
            raise subprocess.CalledProcessError(code, args)
    if status not in {"stop", "length", "error", "aborted"}:
        raise RuntimeError(f"Pi exited without a terminal assistant message: {status!r}")
    return status


def run_pi(config: dict) -> dict:
    with TemporaryDirectory(prefix="elt-pi-") as directory:
        root = Path(directory)
        write_json(root / "models.json", {"providers": {"elt": {
            "api": "openai-completions", "baseUrl": URL, "apiKey": "$ELT_BRIDGE_TOKEN",
            "models": [{"id": MODEL, "name": MODEL, "input": ["text"],
                        "contextWindow": config["context_length"], "maxTokens": config["max_tokens"]}],
        }}})
        write_json(root / "settings.json", {"compaction": {
            "enabled": False,
            "reserveTokens": min(config["max_tokens"] + 6144, config["context_length"] // 2),
        }})
        status = pi_exit_status([
            "pi", "--agent-dir", directory, "--mode", "json", "--no-session", "--offline",
            "--provider", "elt", "--model", MODEL, "--tools", "read,write,edit,bash",
            "--no-approve", "--no-extensions", "--no-mcp", "--no-skills", "--no-context-files",
            config["prompt"],
        ])
        return {"finished": status == "stop", "exit_status": status}


def run_mini_swe(config: dict) -> dict:
    import yaml
    from minisweagent import package_dir
    from minisweagent.agents.default import DefaultAgent
    from minisweagent.environments.local import LocalEnvironment
    from minisweagent.models.litellm_model import LitellmModel

    defaults = yaml.safe_load((package_dir / "config/mini.yaml").read_text())
    os.environ["OPENAI_API_KEY"] = os.environ["ELT_BRIDGE_TOKEN"]
    model = LitellmModel(
        **{key: defaults["model"][key] for key in ("observation_template", "format_error_template")},
        model_name=f"openai/{MODEL}", cost_tracking="ignore_errors",
        model_kwargs={"api_base": URL, "timeout": 300, "num_retries": 0,
                      "max_tokens": config["max_tokens"]},
    )
    env = LocalEnvironment(cwd=WORKSPACE, timeout=120, env=defaults["environment"]["env"])
    agent = DefaultAgent(
        model, env, system_template=defaults["agent"]["system_template"],
        instance_template=defaults["agent"]["instance_template"],
        step_limit=config["max_turns"] + 1, cost_limit=0,
    )
    status = agent.run(config["prompt"])["exit_status"]
    print(json.dumps(agent.serialize(), default=str), flush=True)
    return {"finished": status == "Submitted", "exit_status": status}


def run_opencode(config: dict) -> None:
    selected = f"elt/{MODEL}"
    write_json(Path("/root/.config/opencode/opencode.json"), {
        "model": selected,
        "update": "disable",
        "automations": False,
        "plugins": ["-opencode.tools"],
        "providers": {"elt": {
            "package": "@opencode/ai/providers/openai-compatible",
            "settings": {"baseURL": URL, "apiKey": "{env:ELT_BRIDGE_TOKEN}"},
            "models": {MODEL: {"capabilities": {"tools": True, "input": ["text"], "output": ["text"]},
                               "limit": {"context": config["context_length"],
                                         "input": config["context_length"] - config["max_tokens"],
                                         "output": config["max_tokens"]}}},
        }},
        "agents": {"build": {"steps": config["max_turns"] + 1}},
        "compaction": {"background": False, "auto": False},
        "permissions": [{"action": "*", "resource": "*", "effect": "deny"}] + [
            {"action": name, "resource": "*", "effect": "allow"} for name in OPENCODE_TOOLS
        ],
    })
    cli(["opencode", "run", "--standalone", "--format", "json", "--model", selected,
         "--title", "ELT benchmark task", config["prompt"]])


CODEX_SUBMIT = "/tmp/elt-submit"
CODEX_INSTRUCTIONS = (
    "Continue working with tools until both stages are verified or you cannot proceed. "
    "To submit, run /tmp/elt-submit as the entire exec_command command, then give a brief "
    "final report. A text reply alone does not submit the task."
)


def codex_submitted(item: dict) -> bool:
    if item.get("status") != "completed" or item.get("exit_code") != 0:
        return False
    # Check the actual command, never a string in a model reply or a command's output.
    try:
        argv = shlex.split(item["command"])
    except ValueError:
        return False
    return argv == [CODEX_SUBMIT] or (
        len(argv) == 3 and Path(argv[0]).name in {"sh", "bash"}
        and argv[1] in {"-c", "-lc"} and argv[2].strip() == CODEX_SUBMIT
    )


def codex_turn(prompt: str, thread: str | None) -> tuple[str, bool, bool]:
    args = ["codex", "exec", "--skip-git-repo-check", "--json", "--sandbox", "danger-full-access"]
    if thread:
        args += ["resume", thread]
    session = None
    completed = failed = progressed = submitted = False
    with TemporaryFile(mode="w+t", encoding="utf-8") as request:
        request.write(prompt)
        request.seek(0)
        with subprocess.Popen([*args, "-"], cwd=WORKSPACE, stdin=request,
                              stdout=subprocess.PIPE, text=True, errors="replace") as process:
            for line in process.stdout:
                print(line, end="", flush=True)
                event = json.loads(line)
                kind = event["type"]
                if kind == "thread.started":
                    session = str(UUID(event["thread_id"]))
                elif kind == "turn.completed":
                    completed = True
                elif kind in {"turn.failed", "error"}:
                    failed = True
                elif kind == "item.completed":
                    item = event["item"]
                    if item["type"] == "command_execution" and codex_submitted(item):
                        submitted = True
                    elif item["type"] in {"command_execution", "file_change"}:
                        submitted = False
                        progressed |= item.get("status") == "completed" and item.get("exit_code", 0) == 0
            if code := process.wait():
                raise subprocess.CalledProcessError(code, args)
    if failed or not completed or not session or (thread and session != thread):
        raise RuntimeError("Codex CLI did not complete a turn in the expected session")
    return session, progressed, submitted


def codex_session(config: dict) -> dict:
    thread = None
    prompt = config["prompt"] + "\n" + CODEX_INSTRUCTIONS
    consecutive = continuations = 0
    # The bridge counts each model request, even within a single CLI turn.
    for turn in range(config["max_turns"]):
        thread, progressed, submitted = codex_turn(prompt, thread)
        if submitted:
            return {"finished": True, "exit_status": "submitted", "continuations": continuations}
        if progressed:
            consecutive = 0
        if consecutive >= 3 or turn + 1 == config["max_turns"]:
            break
        consecutive += 1
        continuations += 1
        prompt = "Your last turn ended without submission. " + CODEX_INSTRUCTIONS
    return {"finished": False, "exit_status": "incomplete", "continuations": continuations}


def run_codex(config: dict) -> dict:
    cfg = Path("/root/.codex/config.toml")
    cfg.parent.mkdir(parents=True, exist_ok=True)
    # Codex 0.175.0 clamps a total-scope threshold to 90% of the window.
    # Body scope honors the configured limit. The independent hard window can
    # still trigger a summary request. The bridge rejects it before sampling.
    cfg.write_text(f"""model = {json.dumps(MODEL)}
model_provider = "elt"
model_context_window = {config['context_length']}
model_auto_compact_token_limit = 9223372036854775807
model_auto_compact_token_limit_scope = "body_after_prefix"
model_post_turn_compact_threshold_percent = 0
approval_policy = "never"
web_search = "disabled"

[features]
multi_agent = false
goals = false
default_mode_request_user_input = false

[model_providers.elt]
name = "ELT model bridge"
base_url = {json.dumps(URL)}
env_key = "ELT_BRIDGE_TOKEN"
wire_api = "responses"
supports_websockets = false
requires_openai_auth = false

[model_providers.elt.capabilities]
remote_compaction = "unsupported"
""")
    # /tmp and /root (including the resumable thread) are private attempt tmpfs mounts.
    submit = Path(CODEX_SUBMIT)
    submit.write_text("#!/bin/sh\necho 'Submission recorded. Give your final report now.'\n")
    submit.chmod(0o755)
    return codex_session(config)


def run_deep_agents(config: dict) -> None:
    from deepagents import (
        GeneralPurposeSubagentProfile, HarnessProfile, create_deep_agent, register_harness_profile,
    )
    from deepagents.backends import CompositeBackend, FilesystemBackend, LocalShellBackend
    from langchain_openai import ChatOpenAI

    input_limit = config["context_length"] - config["max_tokens"]
    model = ChatOpenAI(
        model=MODEL, base_url=URL, api_key=os.environ["ELT_BRIDGE_TOKEN"],
        use_responses_api=False, max_retries=0, timeout=300,
        max_tokens=config["max_tokens"], stream_usage=True,
        profile={"max_input_tokens": input_limit, "max_output_tokens": config["max_tokens"]},
    )
    register_harness_profile(f"openai:{MODEL}", HarnessProfile(
        general_purpose_subagent=GeneralPurposeSubagentProfile(enabled=False),
        excluded_middleware=frozenset({"SummarizationMiddleware"}),
    ))
    shell_env = {key: os.environ[key] for key in ("PATH", "HOME", "LANG", "TF_CLI_CONFIG_FILE",
                                                 "CHECKPOINT_DISABLE") if key in os.environ}
    with TemporaryDirectory(prefix="elt-deep-context-") as directory:
        class LogPreservingShell(LocalShellBackend):
            def _combine_output(self, stdout, stderr):
                excerpt, truncated = super()._combine_output(stdout, stderr)
                if not truncated:
                    return excerpt, False
                relative_path = f"command_logs/{uuid4().hex}.log"
                path = Path(directory) / relative_path
                try:
                    path.parent.mkdir(exist_ok=True)
                    with path.open("x", encoding="utf-8") as log:
                        log.write(stdout or "")
                        if stderr:
                            log.write("\n[stderr]\n")
                            log.write(stderr)
                except OSError:
                    tail = (stderr or stdout or "")[-8000:]
                    return f"Full log unavailable. Command tail follows after the excerpt.\n{excerpt}\n\n{tail}", True
                return f"Full command log: /elt-context/{relative_path}\n{excerpt}", True

        backend = CompositeBackend(
            default=LogPreservingShell(root_dir=WORKSPACE, virtual_mode=False, env=shell_env,
                                       timeout=120, max_output_bytes=120_000),
            routes={"/elt-context/": FilesystemBackend(root_dir=directory, virtual_mode=True)},
            artifacts_root="/elt-context",
        )
        agent = create_deep_agent(model=model, backend=backend, subagents=[])
        for update in agent.stream(
            {"messages": [{"role": "user", "content": config["prompt"]}]},
            {"recursion_limit": 4 * config["max_turns"] + 16}, stream_mode="updates",
        ):
            print(json.dumps(update, default=lambda value: value.model_dump(mode="json")
                             if hasattr(value, "model_dump") else str(value)), flush=True)


def run_minimax_code(config: dict) -> dict:
    import yaml

    with TemporaryDirectory(prefix="elt-minimax-") as profile:
        env = {**os.environ, "MINIMAX_DATA_DIR": profile, "MCODE_DISABLE_TELEMETRY": "1"}
        cli([
            "mcode", "provider", "add", "--name", "ELT bridge", "--base-url", URL,
            "--api-format", "openai-completions", "--model", MODEL,
            "--api-key-env", "ELT_BRIDGE_TOKEN",
            "--context-limit", str(config["context_length"]),
            "--output-limit", str(config["max_tokens"]),
        ], env=env)
        listed = subprocess.check_output(
            ["mcode", "provider", "list", "--json"], cwd=WORKSPACE, env=env, text=True,
            stdin=subprocess.DEVNULL,
        )
        provider = next(
            item["providerId"] for item in json.loads(listed)["providers"]
            if item["name"] == "ELT bridge" and item["baseUrl"] == URL
        )
        selected = f"{provider}/{MODEL}"
        # MiniMax Code uses the profile default to choose BYOK at startup.
        profile_config = Path(profile) / "config.yaml"
        settings = yaml.safe_load(profile_config.read_text())
        settings["defaultModel"] = selected
        profile_config.write_text(yaml.safe_dump(settings))
        command = [
            "mcode", "exec", "--cwd", WORKSPACE, "--model", selected,
            "--permission", "full", "--max-steps", str(config["max_turns"]),
            "--output-format", "json", "--ptc", config["prompt"],
        ]
        result = subprocess.run(
            command, cwd=WORKSPACE, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            text=True, check=False,
        )
        print(result.stdout, end="", flush=True)
        if not result.stdout.strip():
            result.check_returncode()
            raise RuntimeError("MiniMax Code exited without an exec result")
        outcome = json.loads(result.stdout)
        if outcome.get("type") != "exec.result" or outcome.get("schemaVersion") != 1:
            raise RuntimeError("MiniMax Code returned an invalid exec result")
        status = outcome["status"]
        if result.returncode and status != "limit_exceeded":
            result.check_returncode()
        model = outcome.get("model", {})
        if model.get("providerId") != provider or model.get("modelId") != MODEL:
            raise RuntimeError("MiniMax Code reported a different model route")
        if status not in {"succeeded", "limit_exceeded"}:
            raise RuntimeError(f"MiniMax Code ended with {status}")
        return {"finished": status == "succeeded", "exit_status": status}


def main() -> None:
    config = json.load(sys.stdin)
    os.environ.update(LANGSMITH_TRACING="false", LITELLM_LOCAL_MODEL_COST_MAP="True",
                      LITELLM_TELEMETRY="False", LANGCHAIN_TRACING_V2="false")
    runners = {"pi": run_pi, "mini-swe": run_mini_swe, "opencode": run_opencode,
               "codex-cli": run_codex, "deep-agents": run_deep_agents,
               "minimax-code": run_minimax_code}
    agent = config["agent"]
    status = runners[agent](config) or {"finished": True, "exit_status": "completed"}
    print(RESULT_PREFIX + json.dumps(status), flush=True)
    if agent == "pi" and status["exit_status"] in {"error", "aborted"}:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
