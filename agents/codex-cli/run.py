"""Run Codex CLI inside the private DuckDB solver container."""

from __future__ import annotations

import json
import shlex
import subprocess
from pathlib import Path
from tempfile import TemporaryFile
from uuid import UUID

from common.duckdb_client import MODEL, URL, WORKSPACE, main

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


def run(config: dict) -> dict:
    cfg = Path("/root/.codex/config.toml")
    cfg.parent.mkdir(parents=True, exist_ok=True)
    # Codex 0.175.0 clamps a total-scope threshold to 90% of the window.
    # Body scope honors the configured limit. The independent hard window can
    # still trigger a summary request. The bridge rejects it before sampling.
    compact = "model_auto_compact_token_limit = 47001\n" if config.get("native_summary") else """model_auto_compact_token_limit = 9223372036854775807
model_auto_compact_token_limit_scope = "body_after_prefix"
model_post_turn_compact_threshold_percent = 0
"""
    cfg.write_text(f"""model = {json.dumps(MODEL)}
model_provider = "elt"
model_context_window = {config['context_length']}
{compact}approval_policy = "never"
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


if __name__ == "__main__":
    main("codex-cli", run)
