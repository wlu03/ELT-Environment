"""Run MiniMax Code inside the private DuckDB solver container."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from common.duckdb_client import MODEL, URL, WORKSPACE, cli, main


def run(config: dict) -> dict:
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


if __name__ == "__main__":
    main("minimax-code", run)
