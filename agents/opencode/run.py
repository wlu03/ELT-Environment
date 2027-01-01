"""Run OpenCode inside the private DuckDB solver container."""

from __future__ import annotations

from pathlib import Path

from common.duckdb_client import MODEL, URL, cli, main, write_json

OPENCODE_TOOLS = ("read", "write", "edit", "glob", "grep", "shell")


def run(config: dict) -> None:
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
        "compaction": {"background": False, "auto": config.get("native_summary", False)},
        "permissions": [{"action": "*", "resource": "*", "effect": "deny"}] + [
            {"action": name, "resource": "*", "effect": "allow"} for name in OPENCODE_TOOLS
        ],
    })
    cli(["opencode", "run", "--standalone", "--format", "json", "--model", selected,
         "--title", "ELT benchmark task", config["prompt"]])


if __name__ == "__main__":
    main("opencode", run)
