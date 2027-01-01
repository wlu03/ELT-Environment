"""Run Pi inside the private DuckDB solver container."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from common.duckdb_client import MODEL, URL, WORKSPACE, main, write_json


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


def run(config: dict) -> dict:
    with TemporaryDirectory(prefix="elt-pi-") as directory:
        root = Path(directory)
        write_json(root / "models.json", {"providers": {"elt": {
            "api": "openai-completions", "baseUrl": URL, "apiKey": "$ELT_BRIDGE_TOKEN",
            "models": [{"id": MODEL, "name": MODEL, "input": ["text"],
                        "contextWindow": config["context_length"], "maxTokens": config["max_tokens"]}],
        }}})
        write_json(root / "settings.json", {"compaction": {
            "enabled": config.get("native_summary", False),
            "reserveTokens": min(config["max_tokens"] + 6144, config["context_length"] // 2),
        }})
        status = pi_exit_status([
            "pi", "--agent-dir", directory, "--mode", "json", "--no-session", "--offline",
            "--provider", "elt", "--model", MODEL, "--tools", "read,write,edit,bash",
            "--no-approve", "--no-extensions", "--no-mcp", "--no-skills", "--no-context-files",
            config["prompt"],
        ])
        return {"finished": status == "stop", "exit_status": status}


if __name__ == "__main__":
    status = main("pi", run)
    if status["exit_status"] in {"error", "aborted"}:
        raise SystemExit(1)
