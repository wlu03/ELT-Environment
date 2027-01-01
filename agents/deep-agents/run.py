"""Run Deep Agents inside the private DuckDB solver container."""

from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from common.duckdb_client import MODEL, URL, WORKSPACE, main


def run(config: dict) -> None:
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
        excluded_middleware=frozenset() if config.get("native_summary") else frozenset({"SummarizationMiddleware"}),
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


if __name__ == "__main__":
    main("deep-agents", run)
