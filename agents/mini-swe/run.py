"""Run mini-SWE-agent inside the private DuckDB solver container."""

from __future__ import annotations

import json
import os

from common.duckdb_client import MODEL, URL, WORKSPACE, main


def run(config: dict) -> dict:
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


if __name__ == "__main__":
    main("mini-swe", run)
