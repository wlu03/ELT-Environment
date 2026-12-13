"""Exercise the real DuckDB workers with local replies and a read-only Airbyte fixture."""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import json
import shutil
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

from aiohttp import web

ROOT = Path(__file__).resolve().parents[1]
TASKGEN = ROOT.parent / "ELT-taskgen"
sys.path.insert(0, str(ROOT / "runtime"))

import shortlist_smoke as smoke  # noqa: E402
from elt_environment.agent_worker import (  # noqa: E402
    DUCKDB_AGENTS,
    OPENHANDS_RELEASE,
    duckdb_task_prompt,
)
from elt_environment.elt_bench_grader import compare_marts  # noqa: E402
from elt_environment.duckdb_guide import GUIDE  # noqa: E402
from elt_environment.protocol import call, completion, text_content  # noqa: E402
from elt_environment.runner import AgentConfig, AgentSession, preflight  # noqa: E402
from elt_taskgen.export.eltbench import write_airbyte_task_entrypoints  # noqa: E402


# Run this small launcher in the usual taskgen interpreter. This keeps the
# provider and worker dependencies out of the coordinator's Python environment.
RELAY = """
import sys
from duckdb_evaluation import connect_egress, start_desktop_relay, IMAGE
name, network, port = sys.argv[1:]
control = start_desktop_relay(name, "elt-solver", int(port), "disabled.invalid", {"ELT_EVAL_SWE_IMAGE": IMAGE})
connect_egress(name, network)
print(control)
"""

PROVIDER = """
locals {
  task = yamldecode(file("${path.module}/../config.yaml"))
}
provider "airbyte" {
  username   = local.task.Airbyte.config.username
  password   = local.task.Airbyte.config.password
  server_url = local.task.Airbyte.config.server_url
}
data "airbyte_workspace" "fixture" {
  workspace_id = local.task.Airbyte.config.workspace_id
}
output "residency" { value = data.airbyte_workspace.fixture.data_residency }
resource "airbyte_source_custom" "fixture" {
  name = "fixture"
  workspace_id = local.task.Airbyte.config.workspace_id
  definition_id = local.task.Airbyte.config.custom_api_definition_id
  configuration = jsonencode(local.task.custom_api.config.configuration)
}
resource "airbyte_destination_custom" "fixture" {
  name = "duckdb"
  workspace_id = local.task.Airbyte.config.workspace_id
  definition_id = local.task.duckdb.config.definition_id
  configuration = jsonencode({
    destination_path = local.task.duckdb.config.destination_path
    schema = local.task.duckdb.config.schema
  })
}
resource "airbyte_connection" "fixture" {
  name = "fixture"
  source_id = airbyte_source_custom.fixture.source_id
  destination_id = airbyte_destination_custom.fixture.destination_id
  namespace_definition = "destination"
  configurations = {
    streams = [for table in local.task.custom_api.config.tables : {
      name = table
      sync_mode = local.task.custom_api.config.sync_mode
    }]
  }
}
"""


def command(public: Path, feedback: bool) -> str:
    if (public / "documentation/duckdb_start.md").read_bytes() != GUIDE.read_bytes():
        raise AssertionError("unexpected per-client guide")
    # The example belongs to this test only. No solution code is sent with a real task.
    inspect_db = """import duckdb
with duckdb.connect('/duckdb/warehouse.duckdb', read_only=True) as db:
    assert db.execute('select count(*) from information_schema.tables').fetchone()[0] > 0
"""
    feedback_check = "test -r" if feedback else "test ! -e"
    return (
        'test "$PWD" = /workspace && '
        f"{feedback_check} /workspace/check_streams.py && "
        "test -r /workspace/documentation/duckdb_start.md && "
        "test -r /workspace/documentation/destination_duckdb.md && "
        "test -r /workspace/schemas/events.csv && "
        "test -r /workspace/profiles.yml && cd /workspace/elt && "
        f"printf %s {shlex.quote(PROVIDER)} > fixture.tf && "
        "terraform init -no-color -input=false >/dev/null && "
        "terraform validate -no-color && terraform plan -input=false -no-color >/dev/null && "
        "python /workspace/wait_for_job.py 37 --timeout 5 && "
        + smoke.BUILD
        + " && python -c "
        + shlex.quote(inspect_db)
        + " && echo inspected-fixture-db"
    )


def create_fixture(root: Path) -> tuple[Path, dict]:
    public = root / "inputs" / ("private-task-" + uuid4().hex[:12])
    (public / "schemas").mkdir(parents=True)
    write_airbyte_task_entrypoints(public)
    airbyte = dict(
        workspace_id=str(uuid4()),
        username="fixture",
        password=uuid4().hex,
        custom_api_definition_id=str(uuid4()),
        namespace_definition="destination",
        server_url="http://elt-egress:7801/api/public/v1/",
    )
    config = {
        "Airbyte": {"config": airbyte},
        "custom_api": {
            "config": {
                "tables": ["events"],
                "configuration": {},
                "sync_mode": "full_refresh_append",
            }
        },
        "duckdb": {"config": {"definition_id": str(uuid4()), "schema": "main"}},
    }
    (public / "config.yaml").write_text(json.dumps(config))
    (public / "documentation").mkdir()
    (public / "schemas/events.csv").write_text("column_name,data_type\nanswer,integer\n")
    for name in ("airbyte_Provider.md", "source_custom_api.md", "connection.md", "trigger_job.md"):
        shutil.copyfile(
            ROOT.parent / "ELT-Bench/documentation" / name, public / "documentation" / name
        )
    (public / "documentation/README.md").write_text(
        "Build the fixture mart using the supplied profile.\n"
    )
    (public / "data_model.yaml").write_text(
        "models:\n- name: fixture_mart\n  columns:\n  - name: answer\n"
    )
    return public, airbyte


async def workspace_server(config, events):
    credentials = base64.b64encode(f"{config['username']}:{config['password']}".encode()).decode()

    async def workspace(request):
        if request.headers.get("Authorization") != f"Basic {credentials}":
            raise web.HTTPUnauthorized()
        events.append("workspace")
        return web.json_response(
            {"workspaceId": config["workspace_id"], "name": "fixture", "dataResidency": "auto"}
        )

    async def job(request):
        if request.headers.get("Authorization") != f"Basic {credentials}":
            raise web.HTTPUnauthorized()
        events.append("job")
        return web.json_response({"jobId": 37, "status": "succeeded"})

    app = web.Application()
    app.router.add_get("/api/public/v1/workspaces/" + config["workspace_id"], workspace)
    app.router.add_get("/api/public/v1/jobs/37", job)
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", 0).start()
    return runner


async def drive(session, agent, config, feedback):
    start = time.perf_counter()
    await session.start()
    first_s = None
    sent = returned = False
    for turn in range(12):
        pending = await session.next_request()
        if pending is None:
            if not returned:
                raise AssertionError("worker stopped before returning the shell result")
            return {
                "first_action_s": first_s,
                "wall_s": time.perf_counter() - start,
                "requests": turn,
            }
        request = pending.request
        names = {tool["name"] for tool in request.tools}
        protocol = {"codex-cli": "responses", "openhands": "responses", "claude": "messages"}.get(
            agent, "chat"
        )
        if request.protocol != protocol:
            raise AssertionError(f"{agent} received {request.protocol} instead of {protocol}")
        if not sent:
            visible = json.dumps([request.messages, request.tools], default=str)
            if any(
                value in visible
                for value in (
                    session.task.task_id,
                    config["workspace_id"],
                    config["custom_api_definition_id"],
                    config["password"],
                    session.bridge.token,
                    "fixture_mart",
                    "answer_key",
                    "agent_feedback=True",
                )
            ):
                raise AssertionError("unexpected solver-specific data in startup messages or tools")
        message = {"role": "assistant", "content": "Fixture complete."}
        shell = smoke.action(request, command(session.workspace, feedback))
        if shell and not sent:
            first_s = time.perf_counter() - start
            content = "\n".join(text_content(m.get("content")) for m in request.messages)
            prompt = duckdb_task_prompt(agent_feedback=feedback)
            if content.count(prompt) != 1 or any(
                text in content
                for text in (
                    "Do NOT wait for a job",
                    "configuration.streams",
                    "destination_snowflake.md",
                    "databricks_authentication.md",
                    "python, psql, etc.",
                )
            ):
                raise AssertionError(
                    "first actionable prompt missing, contradictory, or exposes a credential"
                )
            message = {"role": "assistant", "content": "", "tool_calls": [shell]}
            sent = True
        elif shell and not returned:
            output = "\n".join(
                text_content(m.get("content")) for m in request.messages if m["role"] == "tool"
            )
            if "elt-fixture-complete" not in output or "inspected-fixture-db" not in output:
                raise AssertionError(
                    "agent did not observe a successful Terraform plan and dbt run"
                )
            returned = True
            if agent == "swe":
                if "submit" not in names:
                    raise AssertionError("missing native submit tool")
                message = {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [call("submit", {}, "submit-test")],
                }
            elif agent == "mini-swe":
                message = {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        smoke.action(
                            request,
                            "printf 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\\nFixture done\\n'",
                            "submit-test",
                        )
                    ],
                }
            elif agent == "openhands" and "finish" in names:
                message = {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [call("finish", {"message": "Fixture done"}, "finish-test")],
                }
        pending.reply.set_result(completion(request, message, pending.observation.length, 20))
    raise AssertionError("scripted agent did not finish")


async def run(agent, args):
    events = []
    with tempfile.TemporaryDirectory(prefix="elt-agent-start-") as temp:
        root = Path(temp)
        public, airbyte = create_fixture(root)
        task = SimpleNamespace(destination="duckdb", task_id=public.name, public_dir=public)
        network = "elt-start-" + uuid4().hex[:12]
        relay = network + "-relay"
        runner = await workspace_server(airbyte, events)
        session = None
        worker = {"swe": args.python, "claude": args.python, "openhands": args.openhands}.get(
            agent, sys.executable
        )
        try:
            smoke.docker_network("create", "--internal", network)
            control = subprocess.check_output(
                [
                    TASKGEN / ".venv/bin/python",
                    "-c",
                    RELAY,
                    relay,
                    network,
                    str(runner.addresses[0][1]),
                ],
                cwd=ROOT / "runtime",
                text=True,
                timeout=60,
            )
            settings = AgentConfig(
                agent=agent,
                python=str(worker),
                inputs_root=str(public.parent),
                attempts_root=str(root / "attempts"),
                network=network,
                duckdb_control_port=int(control),
                duckdb_local_root=str(root),
                max_turns=12,
                timeout_s=165,
                agent_feedback=args.agent_feedback,
            )
            preflight(settings, [task])
            session = AgentSession(task, smoke.FixtureRenderer(), settings)
            result = await drive(session, agent, airbyte, args.agent_feedback)
            await session.stop_worker()
            if agent == "swe":
                if session.swe_exit_status() != "submitted":
                    raise AssertionError(f"unexpected SWE finish {session.swe_exit_status()}")
            elif not smoke.worker_result(session)["finished"]:
                raise AssertionError("worker did not report success")
            if "workspace" not in events or events.count("job") != 1:
                raise AssertionError("provider did not reach the authenticated workspace fixture")
            artifact = session.artifact()
            if (
                artifact.get("elt/fixture/models/fixture_mart.sql") != smoke.SQL
                or "elt/fixture.tf" not in artifact
            ):
                raise AssertionError("submitted files are incomplete")
            gold = root / "reference"
            gold.mkdir()
            (gold / "fixture_mart.csv").write_text("answer\n42\n")
            scores = compare_marts(
                session.duckdb_storage,
                ROOT.parent / "ELT-Bench/evaluation",
                gold,
                task.task_id,
                root / "observed",
            )
            if not scores["fixture_mart"]["match"]:
                raise AssertionError("fixture mart differs from expected output")
            return result
        finally:
            try:
                if session is not None:
                    await session.close()
            finally:
                await runner.cleanup()
                subprocess.run(["docker", "rm", "-f", relay], capture_output=True, timeout=30)
                smoke.docker_network("rm", network)


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent", choices=DUCKDB_AGENTS, action="append")
    parser.add_argument("--agent-feedback", action="store_true")
    parser.add_argument("--reference", type=Path)
    parser.add_argument(
        "--python", type=Path, default=ROOT.parent / "elt_agent_eval_run/agentvenv/bin/python"
    )
    parser.add_argument(
        "--openhands", type=Path, default=ROOT / f".state/openhands-{OPENHANDS_RELEASE}/bin/python"
    )
    args = parser.parse_args()
    results = {}
    for agent in args.agent or DUCKDB_AGENTS:
        results[agent] = await run(agent, args)
        print(agent, results[agent], file=sys.stderr, flush=True)
    common = duckdb_task_prompt(agent_feedback=args.agent_feedback)
    report = {
        "agent_feedback": args.agent_feedback,
        "shared_prompt_sha256": hashlib.sha256(common.encode()).hexdigest(),
        "shared_guide_sha256": hashlib.sha256(GUIDE.read_bytes()).hexdigest(),
        "agents": results,
    }
    if args.reference:
        saved = json.loads(args.reference.read_bytes())
        if any(saved.get(k) != report[k] for k in report if k != "agents"):
            raise ValueError("agent instructions, guide or feedback mode changed")
        for name, result in results.items():
            if result["requests"] != saved["agents"][name]["requests"]:
                raise ValueError(f"request count changed for {name}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
