"""Check the native ELT solver's actual probe options without sampling or starting jobs."""

import asyncio
import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import chz
from comparison import command

from elt_environment import probe, runner

sys.path.insert(0, str(Path.cwd() / "runtime"))
import duckdb_evaluation as runtime


class StopBeforeInference(Exception):
    pass


def validate(arm, agent, out, tag, turns):
    args = SimpleNamespace(
        model=tag, agent=agent, output=out, task="restaurant", max_turns=turns
    )
    cmd = command(args, "pw0123456789")
    worker = cmd[cmd.index("--agent-python") + 1]
    assert Path(worker).is_file()
    out.joinpath("summary.json").write_text("{}")
    with (
        patch.object(runtime.subprocess, "run") as invoke,
        patch.object(runtime, "startup_identity", return_value=None),
        patch.object(runtime, "check_saved_score"),
    ):
        runtime.run_probe(
            release=out,
            inputs=out,
            output=out,
            network="isolated",
            port=7801,
            runtime=out / "runtime.json",
            label=args.model,
            agent=agent,
            agent_python=worker,
            agent_timeout_s=7200,
            max_turns=int(cmd[cmd.index("--max-turns") + 1]),
        )
    cli = invoke.call_args.args[0]
    config = chz.entrypoint(probe.ProbeConfig, argv=cli[3:])
    values = dict(
        ELT_PILOT_ARM=arm,
        ELT_PILOT_MODEL=runtime.MODELS[tag][0],
        ELT_PILOT_TRACE=str(out),
        ELT_PILOT_EXPLICIT_FINISH="1" if arm == "pilot2" else "0",
    )
    with (
        patch.dict(os.environ, values),
        patch.object(probe, "check_run"),
        patch.object(probe, "admit_tasks", side_effect=StopBeforeInference),
        patch.object(probe.tinker, "ServiceClient", side_effect=AssertionError),
    ):
        try:
            asyncio.run(probe.probe(config))
        except StopBeforeInference:
            pass
        assert runner.worker_environment()["ELT_PILOT_ARM"] == arm
    actual = probe.agent_config(config)
    settings = json.loads((out / "sampler_settings.json").read_text())
    assert actual.max_turns == settings["max_turns"] == turns
    assert (
        actual.max_tokens == 10240 and actual.context_length == 65536 and actual.timeout_s == 7200
    )
    assert settings["input_budget"] == 55296
    assert settings["renderer"] == runtime.MODELS[tag][1] and settings["temperature"] == 1
    assert settings["model"] == runtime.MODELS[tag][0]
    assert settings["explicit_finish"] == (arm == "pilot2")
    assert settings["summarization"] == ("native" if arm == "original" else "off")
    assert probe.PROJECT_ROOT == Path.cwd()
    print("PASS", tag, arm, agent, actual.max_turns, settings["summarization"])


if __name__ == "__main__":
    catalog = json.loads(Path("pilot/model_catalog.json").read_text())
    runtime.MODELS.update(catalog)
    for tag in catalog:
        for turns in (100,300):
            for arm in ("original", "pilot1", "pilot2"):
                for agent in ("codex-cli", "pi", "deep-agents"):
                    assert agent in runtime.DUCKDB_AGENTS
                    with tempfile.TemporaryDirectory() as folder:
                        validate(arm, agent, Path(folder), tag, turns)
