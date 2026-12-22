"""Shared process and result handling for the private DuckDB clients."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

URL = "http://elt-model:7802/v1"
MODEL = "elt-inkling"
WORKSPACE = "/workspace"
RESULT_PREFIX = "ELT_HARNESS_RESULT "


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def cli(args: list[str], *, prompt: str | None = None, env: dict | None = None) -> None:
    io = {"stdin": subprocess.DEVNULL} if prompt is None else {"input": prompt}
    subprocess.run(args, text=True, cwd=WORKSPACE, env=env, check=True, **io)


def main(agent: str, run: Callable[[dict], dict | None]) -> dict:
    config = json.load(sys.stdin)
    if config["agent"] != agent:
        raise ValueError(f"Expected {agent} settings, received {config['agent']}")
    os.environ.update(LANGSMITH_TRACING="false", LITELLM_LOCAL_MODEL_COST_MAP="True",
                      LITELLM_TELEMETRY="False", LANGCHAIN_TRACING_V2="false")
    status = run(config) or {"finished": True, "exit_status": "completed"}
    print(RESULT_PREFIX + json.dumps(status), flush=True)
    return status
