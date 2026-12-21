"""Regression tests for the Claude runner, without an API key or Docker."""

import importlib.util
import json
import logging
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

# Load PyYAML before patching sys.modules. Its C loader caches Python classes.
import yaml

from elt_environment.agent_worker import configure_claude_duckdb


RUNNER = Path(__file__).resolve().parents[1] / "agents" / "claude_agent" / "run.py"


def load_runner():
    sdk = {
        name: type(name, (SimpleNamespace,), {})
        for name in (
            "AssistantMessage", "ClaudeAgentOptions", "HookMatcher", "ResultMessage",
            "SystemMessage", "TextBlock", "ToolResultBlock", "ToolUseBlock", "UserMessage",
        )
    }
    sdk["query"] = None
    spec = importlib.util.spec_from_file_location("claude_runner_test", RUNNER)
    runner = importlib.util.module_from_spec(spec)
    logger = logging.getLogger("claude_agent")
    handlers, level = logger.handlers[:], logger.level
    try:
        with (
            patch.dict(sys.modules, {"claude_agent_sdk": SimpleNamespace(**sdk)}),
            patch("logging.FileHandler", return_value=logging.NullHandler()),
            patch.object(sys, "path", sys.path[:]),
        ):
            spec.loader.exec_module(runner)
    finally:
        logger.handlers[:] = handlers
        logger.setLevel(level)
    return runner, sdk


class ClaudeHarnessTests(unittest.IsolatedAsyncioTestCase):
    async def test_session_restricts_discovery_without_losing_tool_pairs_or_write_guard(self):
        runner, sdk = load_runner()
        seen = {}
        tool_id = "toolu_read_fixture"

        async def query(*, prompt, options):
            seen.update(prompt=prompt, options=options)
            yield sdk["AssistantMessage"](content=[sdk["ToolUseBlock"](
                id=tool_id, name="Read", input={"file_path": "/workspace/config.yaml"},
            )])
            yield sdk["UserMessage"](content=[sdk["ToolResultBlock"](
                tool_use_id=tool_id, content="fixture config", is_error=False,
            )])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inputs = root / "inputs" / "fixture"
            inputs.mkdir(parents=True)
            (inputs / "config.yaml").write_text(yaml.safe_dump({"fixture": True}))
            workspace = root / "workspace"
            result = workspace / "result.json"
            with (
                patch.object(runner, "prepare_destination", return_value="fixture"),
                patch.object(runner, "ensure_container"),
                patch.object(runner, "stop_container") as stop,
                patch.object(runner, "query", query),
            ):
                await runner._run_task_body(
                    "fixture", "snowflake", None, "attempt", "experiment",
                    workspace, result, inputs.parent, "test-model", 11,
                )
            value = json.loads(result.read_text())

        opts = seen["options"]
        self.assertEqual(opts.tools, ["Read", "Write", "Edit", "Glob", "Grep", "Bash"])
        self.assertEqual(opts.allowed_tools, opts.tools)
        self.assertTrue(opts.strict_mcp_config)
        self.assertEqual(opts.setting_sources, [])
        self.assertEqual(opts.max_turns, 11)
        self.assertIn("bounded Read ranges", opts.system_prompt)
        self.assertIn("relevant resource", opts.system_prompt)
        self.assertIn("Preserve command exit status", opts.system_prompt)
        self.assertIn("Initialize, validate, plan and apply Terraform", seen["prompt"])
        stop.assert_called_once_with("experiment-fixture")
        self.assertTrue(value["finished"])
        self.assertEqual(value["trajectory"][0]["content"][0]["id"], tool_id)
        tool_result = value["trajectory"][1]["content"][0]
        self.assertEqual(tool_result["tool_use_id"], tool_id)
        self.assertEqual(tool_result["content"], "fixture config")

        hook = opts.hooks["PreToolUse"][0].hooks[0]
        for path in ("/workspace/config.yaml", "/workspace/elt/../config.yaml"):
            with self.subTest(path=path):
                denied = await hook(
                    {"tool_name": "Write", "tool_input": {"file_path": path}}, tool_id, {},
                )
                self.assertEqual(denied["hookSpecificOutput"]["permissionDecision"], "deny")
        self.assertEqual(await hook(
            {"tool_name": "Edit", "tool_input": {"file_path": "/workspace/elt/model.sql"}},
            tool_id, {},
        ), {})

    def test_direct_container_routes_dbt_logs_outside_the_workspace(self):
        runner, _ = load_runner()
        with patch.object(runner, "_run", return_value=SimpleNamespace(stdout="")) as run:
            runner.ensure_container("fixture", Path("/tmp/fixture-workspace"))
        command = run.call_args.args[0]
        i = command.index("DBT_LOG_PATH=/tmp/elt-dbt-logs")
        self.assertEqual(command[i - 1], "-e")

    def test_duckdb_container_also_routes_dbt_logs_outside_the_workspace(self):
        runner, _ = load_runner()
        spec = {"network": "fixture", "duckdb_storage": "/tmp/fixture-db", "image": "fixture"}
        with (
            patch("elt_environment.agent_worker.start_duckdb_model_relay") as relay,
            patch("elt_environment.agent_worker.subprocess.run", new_callable=Mock) as docker,
        ):
            configure_claude_duckdb(runner, spec)
            runner.ensure_container("fixture", Path("/tmp/fixture-workspace"))
        relay.assert_called_once_with(spec)
        command = docker.call_args.args[0]
        i = command.index("DBT_LOG_PATH=/tmp/elt-dbt-logs")
        self.assertEqual(command[i - 1], "-e")
