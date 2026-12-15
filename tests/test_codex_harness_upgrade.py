"""Exercise the Codex shell tool's budgets and its real SDK wire contract."""

import asyncio
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
WORKER_PYTHON = ROOT.parent / "elt_agent_eval_run/agentvenv/bin/python"
SDK_PYTHON = Path(os.environ.get(
    "ELT_CODEX_SDK_PYTHON",
    str(WORKER_PYTHON if WORKER_PYTHON.is_file() else ROOT / ".state/sdk-tests/bin/python"),
))

try:
    try:
        import httpx2 as httpx
    except ImportError:
        import httpx
    from agents import (
        Agent,
        ApplyPatchOperation,
        OpenAIResponsesModel,
        RunConfig,
        RunContextWrapper,
        Runner,
        ShellCallData,
        ShellCommandRequest,
    )
    from agents.tool import ShellActionRequest
    from agents.tool_context import ToolContext
    from openai import AsyncOpenAI
    import yaml  # noqa: F401 - runner dependency needed by the SDK subprocess
except ImportError as error:
    HAS_SDK = False
    SDK_IMPORT_ERROR = str(error)
else:
    HAS_SDK = True
    spec = importlib.util.spec_from_file_location(
        "codex_harness_under_test", ROOT / "agents/codex_agent/run.py"
    )
    codex = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = codex
    spec.loader.exec_module(codex)


def shell_request(commands, *, timeout_ms=None, max_output_length=None):
    return ShellCommandRequest(
        ctx_wrapper=RunContextWrapper(context=None),
        data=ShellCallData(
            call_id="local-test-call",
            action=ShellActionRequest(commands, timeout_ms, max_output_length),
        ),
    )


@unittest.skipIf(HAS_SDK, "using the native SDK directly")
@unittest.skipUnless(SDK_PYTHON.is_file(), "optional isolated Agents SDK is not installed")
class IsolatedSDKTests(unittest.TestCase):
    def test_run_against_the_installed_agents_sdk(self):
        result = subprocess.run(
            [str(SDK_PYTHON), str(Path(__file__).resolve())],
            cwd=ROOT, capture_output=True, text=True, timeout=30,
            env={**os.environ, "ELT_CODEX_SDK_CHILD": "1"},
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


@unittest.skipUnless(HAS_SDK, "OpenAI Agents SDK is not installed in this interpreter")
class CodexShellTests(unittest.IsolatedAsyncioTestCase):
    async def test_submission_requires_real_tool_execution_and_preserves_history(self):
        recorder = codex.TrajectoryRecorder()
        agent = codex.build_agent("fixture", "test", "fixture-model", "fixture", recorder)
        submit = next(tool for tool in agent.tools if tool.name == "submit")
        self.assertEqual(agent.tool_use_behavior["stop_at_tool_names"], ["submit"])
        history = [{"role": "user", "content": "Build"}, {"role": "assistant", "content": "RESULT: SUCCESS"}]

        async def events():
            if recorder.submission.continuations:
                args = '{"message":"Verified"}'
                ctx = ToolContext(context=None, tool_name="submit", tool_call_id="end", tool_arguments=args)
                await submit.on_invoke_tool(ctx, args)
            else:
                yield SimpleNamespace(type="run_item_stream_event", item=SimpleNamespace(
                    type="message_output_item", raw_item={"content": "RESULT: SUCCESS"},
                ))

        def run(*args, **kwargs):
            return SimpleNamespace(stream_events=events, raw_responses=[1],
                                   context_wrapper=SimpleNamespace(usage=codex.Usage(requests=1, input_tokens=7)),
                                   to_input_list=lambda: history)

        with patch.object(codex.Runner, "run_streamed", side_effect=run) as runner:
            await codex.run_until_submitted(agent, recorder, "Build", 4)
        self.assertEqual([c.kwargs["max_turns"] for c in runner.call_args_list], [4, 3])
        self.assertEqual(runner.call_args.kwargs["input"][:-1], history)
        self.assertEqual(recorder.usage["input_tokens"], 14)
        self.assertEqual(recorder.final_text, "Verified")
        self.assertTrue(recorder.submission.result(error=False)["finished"])

    async def test_text_only_and_invalid_submit_are_incomplete(self):
        recorder = codex.TrajectoryRecorder()
        agent = codex.build_agent("fixture", "test", "fixture-model", "fixture", recorder)
        submit = next(tool for tool in agent.tools if tool.name == "submit")
        ctx = ToolContext(context=None, tool_name="submit", tool_call_id="end", tool_arguments="{}")
        await submit.on_invoke_tool(ctx, "{}")

        async def events():
            yield SimpleNamespace(type="run_item_stream_event", item=SimpleNamespace(
                type="message_output_item", raw_item={"content": "Applying now."},
            ))

        result = SimpleNamespace(stream_events=events, raw_responses=[1], to_input_list=list)
        with patch.object(codex.Runner, "run_streamed", return_value=result) as runner:
            await codex.run_until_submitted(agent, recorder, "Build", 10)
        self.assertEqual(runner.call_count, 4)
        self.assertEqual(recorder.submission.result(error=False)["exit_status"], "incomplete")

    async def test_bounded_capture_drains_both_pipes_and_keeps_diagnostic_tail(self):
        process = await asyncio.create_subprocess_exec(
            sys.executable, "-c",
            "import sys; sys.stdout.buffer.write('HEAD'.encode() + 'é'.encode()*150000"
            " + b'TAIL'); sys.stderr.write('problem one\\n' + 's'*50000 + 'FINAL_ERROR');"
            "sys.exit(17)",
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )
        out, err = await asyncio.wait_for(codex._capture_shell_output(process, 128), timeout=5)
        self.assertEqual(process.returncode, 17)
        self.assertEqual(len(out) + len(err), 128)
        self.assertTrue(out.startswith("HEAD"))
        self.assertTrue(out.endswith("TAIL"))
        self.assertTrue(err.endswith("FINAL_ERROR"))
        self.assertNotIn("�", out)
        self.assertIn("shell output shortened", out)

    async def test_one_deadline_for_batch_timeout_skips_later_commands(self):
        async def execute(*args, **kwargs):
            if args[1][-1] == "first":
                await asyncio.sleep(0.04)
                return 7, "", "nonzero, but continue the batch"
            raise asyncio.TimeoutError

        with patch.object(codex, "_docker_exec", new=AsyncMock(side_effect=execute)) as proc:
            output = await codex.make_shell_tool("fixture").executor(shell_request(
                ["first", "second", "do not execute"], timeout_ms=500, max_output_length=300,
            ))
        self.assertEqual(proc.await_count, 2)
        first, second = [request.kwargs for request in proc.await_args_list]
        self.assertGreater(first["timeout_sec"] - second["timeout_sec"], 0.025)
        self.assertLessEqual(first["timeout_sec"], 0.5)
        self.assertEqual([o.outcome.type for o in output.output], ["exit", "timeout"])
        self.assertEqual(output.output[0].exit_code, 7)
        self.assertIsNone(output.output[1].exit_code)
        self.assertIn("TIMEOUT", output.output[1].stderr)
        self.assertTrue(all(x.args[1][:2] == ["timeout", "--kill-after=1s"] for x in proc.await_args_list))

    async def test_default_and_explicit_output_limits_are_enforced_across_batch(self):
        for requested, expected in ((None, 16_000), (50_000, 16_000), (301, 301), (0, 0), (-1, 0)):
            with self.subTest(requested=requested):
                with patch.object(codex, "_docker_exec", new=AsyncMock(return_value=(0, "", ""))) as proc:
                    reply = await codex.make_shell_tool("fixture").executor(shell_request(
                        ["one", "two"], max_output_length=requested,
                    ))
                self.assertEqual(reply.max_output_length, expected)
                self.assertEqual(sum(x.kwargs["output_limit"] for x in proc.await_args_list), expected)
                self.assertEqual(len(reply.output), 2)
                self.assertEqual([o.command for o in reply.output], ["one", "two"])

    async def test_apply_patch_still_checks_source_and_move_destination(self):
        editor = codex.ContainerApplyPatchEditor("fixture")
        with patch.object(codex, "_docker_exec", new=AsyncMock()) as proc:
            results = [
                await editor.create_file(ApplyPatchOperation("create_file", "/private/file", "+x")),
                await editor.update_file(ApplyPatchOperation(
                    "update_file", "/workspace/elt/input.sql", "+x", move_to="/private/file"
                )),
            ]
        proc.assert_not_awaited()
        self.assertEqual([result.status for result in results], ["failed", "failed"])

    async def test_real_sdk_round_trips_exit_codes_and_bounded_streams(self):
        requests = []

        async def responder(http_request):
            body = json.loads(http_request.content)
            requests.append(body)
            if len(requests) == 1:
                output = [{
                    "type": "shell_call", "id": "fc_fixture", "call_id": "call_fixture",
                    "status": "completed", "environment": {"type": "local"},
                    "action": {"commands": ["first", "second"], "timeout_ms": 500,
                               "max_output_length": 80},
                }]
            else:
                output = [{
                    "type": "message", "id": "msg_done", "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "Done", "annotations": []}],
                }]
            return httpx.Response(200, json={
                "id": f"resp_{len(requests)}", "object": "response", "created_at": 0,
                "status": "completed", "model": "fixture-model", "output": output,
            })

        async def server_result(container, argv, *, timeout_sec, output_limit):
            self.assertEqual(container, "fixture")
            self.assertEqual(output_limit, 40)
            if argv[-1] == "first":
                return 9, "first result", "first diagnostic"
            raise asyncio.TimeoutError

        async with httpx.AsyncClient(transport=httpx.MockTransport(responder)) as transport:
            provider = AsyncOpenAI(api_key="offline-test", base_url="https://sdk.fixture.invalid/v1",
                                   http_client=transport, max_retries=0)
            model = OpenAIResponsesModel("fixture-model", openai_client=provider)
            agent = Agent(name="fixture", model=model, tools=[codex.make_shell_tool("fixture")])
            with patch.object(codex, "_docker_exec", new=AsyncMock(side_effect=server_result)):
                result = await Runner.run(agent, "Start", run_config=RunConfig(tracing_disabled=True))

        self.assertEqual(result.final_output, "Done")
        self.assertEqual(len(requests), 2)
        echoed = next(item for item in requests[-1]["input"] if item.get("type") == "shell_call_output")
        self.assertEqual(echoed["call_id"], "call_fixture")
        self.assertEqual(echoed["max_output_length"], 80)
        one, two = echoed["output"]
        self.assertEqual(one["stdout"], "first result")
        self.assertEqual(one["stderr"], "first diagnostic")
        self.assertEqual(one["outcome"], {"type": "exit", "exit_code": 9})
        self.assertEqual(two["outcome"]["type"], "timeout")
        self.assertIn("TIMEOUT", two["stderr"])

    @unittest.skipUnless(importlib.util.find_spec("tinker_cookbook"), "bridge dependencies unavailable")
    async def test_real_sdk_executes_separate_actions_when_renderer_reuses_id(self):
        from elt_environment.protocol import call, completion, parse_request

        requests = []

        async def responder(http_request):
            body = json.loads(http_request.content)
            requests.append(body)
            request = parse_request("responses", body)
            turn = len(requests)
            message = {"role": "assistant", "content": "Done"}
            if turn <= 2:
                message = {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [call("shell", {"commands": [f"action {turn}"]}, "functions.shell:0")],
                }
            return httpx.Response(200, json=completion(request, message, 100, 1))

        async with httpx.AsyncClient(transport=httpx.MockTransport(responder)) as transport:
            provider = AsyncOpenAI(api_key="offline-test", base_url="https://sdk.fixture.invalid/v1",
                                   http_client=transport, max_retries=0)
            model = OpenAIResponsesModel("fixture-model", openai_client=provider)
            agent = Agent(name="fixture", model=model, tools=[codex.make_shell_tool("fixture")])
            executor = AsyncMock(side_effect=[(0, "first result", ""), (0, "second result", "")])
            with patch.object(codex, "_docker_exec", new=executor):
                result = await Runner.run(agent, "Start", run_config=RunConfig(tracing_disabled=True))

        self.assertEqual(result.final_output, "Done")
        self.assertEqual([entry.args[1][-1] for entry in executor.await_args_list], ["action 1", "action 2"])
        outputs = [item for item in requests[-1]["input"] if item.get("type") == "shell_call_output"]
        self.assertEqual(len({output["call_id"] for output in outputs}), 2)
        self.assertEqual([output["output"][0]["stdout"] for output in outputs],
                         ["first result", "second result"])

    @unittest.skipUnless(
        os.environ.get("ELT_TEST_CODEX_DOCKER") == "1" and shutil.which("docker"),
        "set ELT_TEST_CODEX_DOCKER=1 to use the local elt-swe image",
    )
    async def test_real_container_keeps_124_distinct_from_timeout_and_stops_work(self):
        name = "elt-codex-shell-test-" + uuid4().hex[:10]
        subprocess.run(
            ["docker", "run", "--pull", "never", "--rm", "-d", "--network", "none", "--name",
             name, "--workdir", "/workspace", "--entrypoint", "sleep", "elt-swe", "infinity"],
            capture_output=True, check=True, timeout=10,
        )
        self.addCleanup(
            subprocess.run, ["docker", "rm", "-f", name], capture_output=True, check=False, timeout=10
        )
        tool = codex.make_shell_tool(name)
        reply = await tool.executor(shell_request(
            ["printf 'test-exit'; exit 124", "printf 'next'"], timeout_ms=2500,
        ))
        self.assertEqual([o.exit_code for o in reply.output], [124, 0])
        self.assertEqual([o.stdout for o in reply.output], ["test-exit", "next"])
        reply = await tool.executor(shell_request(
            ["sleep 2; touch /tmp/late", "touch /tmp/skipped"], timeout_ms=500,
        ))
        self.assertEqual([o.outcome.type for o in reply.output], ["timeout"])
        # If killing the client only had left the remote shell alive, this file would appear.
        await asyncio.sleep(2)
        verify = await tool.executor(shell_request(["test ! -e /tmp/late && test ! -e /tmp/skipped"]))
        self.assertEqual(verify.output[0].exit_code, 0)


if __name__ == "__main__":
    if os.environ.get("ELT_CODEX_SDK_CHILD") and not HAS_SDK:
        raise SystemExit(SDK_IMPORT_ERROR)
    unittest.main()
