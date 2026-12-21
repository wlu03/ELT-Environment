"""Exercise installed shortlist clients and DuckDB grading with scripted model replies."""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import shlex
import subprocess
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from uuid import uuid4

from aiohttp import web

from elt_environment.agent_worker import SHORTLIST_AGENTS, UNIQUE_CHAT_TOOL_ID_AGENTS
from elt_environment.elt_bench_grader import compare_marts
from elt_environment.protocol import call, completion, text_content
from elt_environment.runner import AgentConfig, AgentFault, AgentSession, PROJECT_ROOT


class FixtureRenderer:
    """No tokenizer or sampling provider is needed to exercise the actual bridge."""

    def create_conversation_prefix_with_tools(self, tools, text):
        return [{"role": "system", "content": text}]

    def build_generation_prompt(self, messages):
        return SimpleNamespace(length=512)


def inputs(directory: Path):
    public = directory / "inputs" / "fixture"
    (public / "elt").mkdir(parents=True)
    (public / "schemas").mkdir()
    (public / "elt/main.tf").write_text("# Fixture seed\n")
    (public / "data_model.yaml").write_text("{}\n")
    (public / "config.yaml").write_text(json.dumps({
        "duckdb": {"config": {"definition_id": str(uuid4()), "schema": "main"}},
        "Airbyte": {"config": {"workspace_id": str(uuid4()), "server_url": "http://elt-egress:7801/",
                                "username": "fixture", "password": "fixture"}},
    }))
    return public


def action(request, command: str, call_id: str = "fixture-call"):
    for name in ("bash", "Bash", "execute", "shell", "exec_command", "shell_command", "terminal"):
        tool = next((tool for tool in request.tools if tool["name"] == name), None)
        if tool is None:
            continue
        args = {"command": command, "cmd": command, "workdir": "/workspace", "work_dir": "/workspace",
                "cwd": "/workspace", "description": "Build the fixture dbt model", "yield_time_ms": 10000,
                "timeout": 30000, "max_output_tokens": 2048}
        properties = tool["parameters"].get("properties", {})
        if name != "shell":
            args.pop("timeout")
        return call(name, {key: value for key, value in args.items() if key in properties}, call_id)
    if any(tool["name"] == "run_code" for tool in request.tools):
        args = json.dumps({"command": command, "description": "Build the fixture dbt model"})
        return call("run_code", {
            "code": f"const result = await tools.bash({args}); return result.output;",
            "description": "Build the fixture dbt model",
        }, call_id)
    return None


PROJECT = "name: fixture\nversion: '1.0'\nconfig-version: 2\nprofile: elt_environment\nmodels:\n  fixture:\n    +materialized: table\n"
SQL = "select 42 as answer\n"
BUILD = (
    "mkdir -p /workspace/elt/fixture/models && "
    f"printf %s {shlex.quote(PROJECT)} > /workspace/elt/fixture/dbt_project.yml && "
    f"printf %s {shlex.quote(SQL)} > /workspace/elt/fixture/models/fixture_mart.sql && "
    "dbt run --project-dir /workspace/elt/fixture --profiles-dir /workspace "
    "&& printf '\\nelt-fixture-complete\\n'"
)
DIAGNOSTIC = "fixture-specific-airbyte-diagnostic-77341"
VERBOSE_BUILD = BUILD + " && python -c " + shlex.quote(
    "chunk = 'airbyte stage=extract source=fixture status=attempt row_count=1\\n' * 2400\n"
    f"print(chunk + {DIAGNOSTIC!r})"
)


async def minimax_model_reply(session: AgentSession):
    wire_ids = []
    for command in (BUILD, "printf 'elt-minimax-history-complete\\n'"):
        pending = await session.next_request()
        if pending is None or pending.request.protocol != "chat":
            raise AssertionError("MiniMax Code did not make the expected Chat Completions request")
        shell = action(pending.request, command, "functions.run_code:0")
        if shell is None:
            raise AssertionError("MiniMax Code did not expose programmatic tool calling")
        reply = completion(
            pending.request, {"role": "assistant", "content": "", "tool_calls": [shell]},
            pending.observation.length, 20,
            unique_chat_tool_ids="minimax-code" in UNIQUE_CHAT_TOOL_ID_AGENTS,
        )
        wire_ids.append(reply["choices"][0]["message"]["tool_calls"][0]["id"])
        pending.reply.set_result(reply)

    pending = await session.next_request()
    if pending is None or len(set(wire_ids)) != 2:
        raise AssertionError("MiniMax Code did not preserve two independent tool calls")
    observed = {message.get("tool_call_id"): text_content(message.get("content"))
                for message in pending.request.messages if message["role"] == "tool"}
    for tool_id, marker in zip(wire_ids, ("elt-fixture-complete", "elt-minimax-history-complete"), strict=True):
        if marker not in observed.get(tool_id, ""):
            raise AssertionError(f"MiniMax Code lost the {marker} observation")
    pending.reply.set_result(completion(
        pending.request, {"role": "assistant", "content": "ELT fixture"},
        pending.observation.length, 20,
    ))
    if await session.next_request() is not None:
        raise AssertionError("MiniMax Code did not finish the scripted conversation")


async def model_reply(session: AgentSession, agent: str):
    if agent == "codex-cli":
        # Exercise a text-only turn, exact thread resume and an explicit submission.
        for step in range(4):
            pending = await session.next_request()
            if pending is None or pending.request.protocol != "responses":
                raise AssertionError("Codex CLI stopped before submission")
            request = pending.request
            message = {"role": "assistant", "content": "Applying now."}
            if step == 1:
                if "Applying now." not in str(request.messages):
                    raise AssertionError("Codex CLI lost the original thread")
                message = {"role": "assistant", "content": "", "tool_calls": [action(request, BUILD)]}
            elif step == 2:
                if not any("elt-fixture-complete" in text_content(m["content"])
                           for m in request.messages if m["role"] == "tool"):
                    raise AssertionError("Codex CLI lost the fixture tool result")
                message = {"role": "assistant", "content": "", "tool_calls": [action(request, "/tmp/elt-submit")]}
            elif step == 3:
                message = {"role": "assistant", "content": "Fixture verified."}
            pending.reply.set_result(completion(request, message, pending.observation.length, 20))
        if await session.next_request() is not None or worker_result(session)["continuations"] != 1:
            raise AssertionError("Codex CLI did not finish after a single continuation")
        return
    if agent == "minimax-code":
        await minimax_model_reply(session)
        return
    tool_sent = False
    tool_returned = False
    offload_read = False
    for _ in range(12):
        pending = await session.next_request()
        if pending is None:
            if not tool_returned:
                raise AssertionError(f"{agent} exited before returning the fixture tool result")
            return
        request = pending.request
        expected = "chat"
        if request.protocol != expected:
            raise AssertionError(f"{agent} used {request.protocol}, expected {expected}")
        if agent == "deep-agents" and any(tool["name"] == "task" for tool in request.tools):
            raise AssertionError("Deep Agents unexpectedly exposed a delegation tool")
        if agent == "opencode" and request.tools:
            tools = {tool["name"] for tool in request.tools}
            if tools != {"read", "write", "edit", "glob", "grep", "shell"}:
                raise AssertionError(f"OpenCode exposed an unexpected tool set: {sorted(tools)}")
        message = {"role": "assistant", "content": "ELT fixture"}
        shell = action(request, VERBOSE_BUILD if agent == "deep-agents" else BUILD)
        if shell and not tool_sent:
            message = {"role": "assistant", "content": "", "tool_calls": [shell]}
            tool_sent = True
        elif shell and tool_sent:
            observed = [m for m in request.messages if m["role"] == "tool" and m.get("tool_call_id") == "fixture-call"]
            observation = "\n".join(text_content(m.get("content")) for m in observed)
            if agent == "deep-agents" and not offload_read:
                path = re.search(r"/elt-context/command_logs/[\w.-]+\.log", observation)
                if (path is None or "/elt-context/large_tool_results/" not in observation
                        or DIAGNOSTIC in observation or len(observation) > 20_000):
                    raise AssertionError("Deep Agents did not retain the full log behind a bounded observation")
                message = {"role": "assistant", "content": "", "tool_calls": [call(
                    "grep", {"pattern": DIAGNOSTIC, "path": path.group(), "output_mode": "content"}, "fixture-grep",
                )]}
                offload_read = True
            elif agent == "deep-agents":
                results = [m for m in request.messages if m["role"] == "tool" and m.get("tool_call_id") == "fixture-grep"]
                if not any(DIAGNOSTIC in text_content(m.get("content")) for m in results):
                    raise AssertionError(f"Deep Agents could not retrieve the offloaded diagnostic: {results!r}"[:1500])
                tool_returned = True
            elif "elt-fixture-complete" not in observation:
                raise AssertionError(f"{agent} did not return a successful shell observation: {observation[-1500:]!r}")
            elif not tool_returned and agent == "mini-swe":
                message = {"role": "assistant", "content": "", "tool_calls": [action(
                    request, "printf 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\\nFixture done\\n'", "fixture-submit",
                )]}
                tool_returned = True
            else:
                tool_returned = True
        pending.reply.set_result(completion(request, message, pending.observation.length, 20))
    raise AssertionError(f"{agent} did not finish the scripted conversation")


def docker_network(*args: str) -> None:
    result = subprocess.run(["docker", "network", *args], capture_output=True, text=True, timeout=20)
    if result.returncode:
        raise RuntimeError(f"docker network {' '.join(args)}: {result.stderr.strip() or result.stdout.strip()}")


@asynccontextmanager
async def fixture_session(agent: str, image: str | None):
    with TemporaryDirectory(prefix="elt-shortlist-smoke-") as directory:
        root = Path(directory)
        public = inputs(root)
        task = SimpleNamespace(destination="duckdb", task_id="fixture", public_dir=public)
        network = "elt-shortlist-smoke-" + uuid4().hex[:10]
        docker_network("create", "--internal", network)
        session = AgentSession(task, FixtureRenderer(), AgentConfig(
            agent=agent, inputs_root=str(public.parent), attempts_root=str(root / "attempts"),
            network=network, image=image, duckdb_local_root=str(root), max_turns=12, timeout_s=75,
        ))
        try:
            yield session, root
        except Exception:
            if session.root is not None and (log := session.root / "worker.log").is_file():
                print(log.read_text(errors="replace")[-5000:], file=sys.stderr)
            raise
        finally:
            try:
                await session.close()
            finally:
                docker_network("rm", network)


def worker_result(session):
    return json.loads((session.root / "result.json").read_text())


async def smoke(agent: str, image: str | None = None):
    async with fixture_session(agent, image) as (session, root):
        await session.start()
        await model_reply(session, agent)
        await session.stop_worker()
        if not worker_result(session)["finished"]:
            raise AssertionError(f"{agent} did not report a successful finish: {worker_result(session)}")
        if session.artifact().get("elt/fixture/models/fixture_mart.sql") != SQL:
            raise AssertionError(f"{agent} did not submit the fixture SQL to the evaluator")
        gold = root / "reference"
        gold.mkdir()
        (gold / "fixture_mart.csv").write_text("answer\n42\n")
        result = compare_marts(session.duckdb_storage, PROJECT_ROOT.parent / "ELT-Bench/evaluation",
                               gold, session.task.task_id, root / "observed")
        if not result["fixture_mart"]["match"]:
            raise AssertionError(f"{agent} failed the native comparison: {result}")
        extra = ", full tool-log retrieval" if agent == "deep-agents" else ""
        print(f"{agent}: model exchange, tool result{extra}, artifact, and DuckDB mart passed", flush=True)


async def failure_smoke(agent: str, image: str | None = None):
    async with fixture_session(agent, image) as (session, _):
        if agent == "pi":
            handle = session.bridge.handle
            calls = 0

            async def reject_after_first_call(http):
                nonlocal calls
                calls += 1
                if calls > 1:
                    return web.json_response({"error": {"message": "scripted provider failure"}}, status=401)
                return await handle(http)

            session.bridge.handle = reject_after_first_call
            await session.start()
            pending = await session.next_request()
            shell = action(pending.request, BUILD)
            if shell is None:
                raise AssertionError("Pi did not expose the fixture shell tool")
            pending.reply.set_result(completion(pending.request, {
                "role": "assistant", "content": "", "tool_calls": [shell],
            }, pending.observation.length, 20))
            try:
                await session.next_request()
            except AgentFault as error:
                if str(error) != "agent_worker_failed":
                    raise
            else:
                raise AssertionError("Pi treated provider rejection as a normal stop")
            expected = "error"
            assert calls > 1 and session.artifact().get("elt/fixture/models/fixture_mart.sql") == SQL
        else:
            await session.start()
            for _ in range(3):
                pending = await session.next_request()
                pending.reply.set_result(completion(pending.request, {
                    "role": "assistant", "content": "Intentionally no Bash call.",
                }, pending.observation.length, 20))
            assert await session.next_request() is None
            expected = "RepeatedFormatError"
        result = worker_result(session)
        assert result == {"agent": agent, "finished": False, "exit_status": expected}, result
        print(f"{agent}: failure was correctly recorded as {expected}", flush=True)


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent", choices=SHORTLIST_AGENTS, action="append")
    parser.add_argument("--image", help="override the shortlist image for this smoke test")
    parser.add_argument("--failure-cases", action="store_true", help="also test Pi and mini-SWE failure statuses")
    args = parser.parse_args()
    failed = []
    for agent in args.agent or SHORTLIST_AGENTS:
        try:
            await smoke(agent, args.image)
            if args.failure_cases and agent in {"pi", "mini-swe"}:
                await failure_smoke(agent, args.image)
        except Exception as error:
            failed.append(agent)
            print(f"{agent}: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(main())
