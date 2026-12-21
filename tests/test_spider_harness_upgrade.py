"""Exercise Spider's real action parser and loop without Docker or model calls."""

import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock, patch

SPIDER_ROOT = Path(__file__).resolve().parents[1] / "agents" / "spider-agent"


def load_agent():
    models = ModuleType("spider_agent.agent.models")
    models.call_llm = Mock()
    environment = ModuleType("spider_agent.envs.spider_agent")
    environment.Spider_Agent_Env = object
    openai = ModuleType("openai")
    openai.AzureOpenAI = object
    modules = {module.__name__: module for module in (models, environment, openai)}
    spec = importlib.util.spec_from_file_location(
        "spider_harness_under_test", SPIDER_ROOT / "spider_agent" / "agent" / "agents.py"
    )
    runner = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, modules), patch.object(sys, "path", [str(SPIDER_ROOT), *sys.path]):
        spec.loader.exec_module(runner)
    return runner


def bash(command):
    return f'Thought: Inspect the task.\nAction: Bash(code="{command}")'


def terminate(output="done"):
    return f'Thought: Finished.\nAction: Terminate(output="{output}")'


class SpiderHarnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runner = load_agent()

    def setup_run(self, responses, executor, *, max_steps=15):
        agent = self.runner.PromptAgent(max_steps=max_steps)
        env = Mock(task_config={"instruction": "Load the fixture"})
        env.step.side_effect = executor
        model = Mock(side_effect=[(True, response, 0.0) for response in responses])
        self.enterContext(patch.object(self.runner, "call_llm", model))
        agent.set_env_and_task(env)
        return agent, env, model

    @staticmethod
    def observation_for(model, turn):
        body = model.call_args_list[turn - 1].args[0]
        return body["messages"][-1]["content"][0]["text"]

    def test_real_shell_side_effect_and_terminate_dispatched_once_each(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)

            def execute(action):
                if isinstance(action, self.runner.Terminate):
                    return "finished", True
                result = subprocess.run(
                    ["bash", "-c", action.code], cwd=root, capture_output=True,
                    check=True, text=True,
                )
                return result.stdout, False

            agent, env, model = self.setup_run(
                [bash("echo loaded >> receipt.txt"), terminate("receipt.txt")], execute,
            )
            self.assertEqual(agent.run(), (True, "receipt.txt"))
            self.assertEqual((root / "receipt.txt").read_text(), "loaded\n")
            self.assertEqual(env.step.call_count, 2)
            self.assertEqual(model.call_count, 2)

    def test_duckdb_action_space_submits_pipeline_without_csv_export(self):
        from elt_environment.agent_worker import configure_spider_duckdb

        agent, _, _ = self.setup_run([], lambda _: ("", True))
        with patch.object(sys, "path", [str(SPIDER_ROOT), *sys.path]):
            configure_spider_duckdb(agent, {})
        prompt = agent.history_messages[0]["content"][0]["text"]
        self.assertIn('Terminate(output="SUCCESS")', prompt)
        self.assertIn('output="direct"', prompt)
        self.assertIn("/workspace/elt/resources.tf", prompt)
        self.assertNotIn(".csv", prompt)
        self.assertNotIn("sqlite", prompt.lower())
        self.assertNotIn("Snowflake", prompt)

    def test_environment_completion_on_first_observation_is_not_reexecuted(self):
        agent, env, model = self.setup_run(
            [bash("echo ready")], lambda _: ("completed", True),
        )
        self.assertEqual(agent.run(), (True, ""))
        env.step.assert_called_once()
        model.assert_called_once()

    def test_same_poll_can_progress_and_delivers_actual_tool_result(self):
        states = iter(("pending", "running", "succeeded"))

        def execute(action):
            if isinstance(action, self.runner.Terminate):
                return "finished", True
            return next(states), False

        agent, env, model = self.setup_run([bash("poll job")] * 3 + [terminate()], execute)
        self.assertEqual(agent.run(), (True, "done"))
        self.assertEqual(env.step.call_count, 4)
        for turn, status in enumerate(("pending", "running", "succeeded"), 2):
            with self.subTest(turn=turn):
                self.assertEqual(self.observation_for(model, turn).strip(), f"Observation: {status}")

    def test_stalled_poll_keeps_observation_and_respects_turn_budget(self):
        agent, env, model = self.setup_run(
            [bash("poll job")] * 6, lambda _: ("still running", False), max_steps=4,
        )
        self.assertEqual(agent.run(), (False, ""))
        self.assertEqual(env.step.call_count, 4)
        self.assertEqual(model.call_count, 4)
        self.assertIn("still running", self.observation_for(model, 3))
        self.assertIn("same observation", self.observation_for(model, 3))

    def test_malformed_reply_budget_counts_consecutive_failures_only(self):
        malformed = ["not an action"] * 3
        agent, env, model = self.setup_run(
            [*malformed, bash("echo ready"), *malformed, terminate()],
            lambda action: ("result", isinstance(action, self.runner.Terminate)),
        )
        self.assertEqual(agent.run(), (True, "done"))
        self.assertEqual(env.step.call_count, 2)
        self.assertEqual(model.call_count, 8)
        self.assertIn("Failed to parse action", self.observation_for(model, 2))

    def test_four_malformed_replies_do_not_dispatch(self):
        agent, env, model = self.setup_run(
            ["not an action"] * 5, lambda _: ("unexpected", False),
        )
        self.assertEqual(agent.run(), (False, ""))
        env.step.assert_not_called()
        self.assertEqual(model.call_count, 4)

    def test_parser_error_preserves_turn_alignment(self):
        agent, env, _ = self.setup_run([bash("echo ok")], lambda _: ("done", False))
        with patch.object(agent, "parse_action", side_effect=ValueError("bad action")):
            _, result, _ = agent.predict("fixture")
        self.assertIsNone(result)
        self.assertEqual(len(agent.get_trajectory()["trajectory"]), 1)
        env.step.assert_not_called()

    def test_persistent_transient_model_failure_is_bounded(self):
        agent, env, model = self.setup_run([], lambda _: ("unexpected", False))
        model.side_effect = [(False, "rate_limit_exceeded", 0.0)] * 5
        with self.assertRaisesRegex(RuntimeError, "after 4 attempts"):
            agent.predict("fixture")
        self.assertEqual(model.call_count, 4)
        self.assertEqual(agent.get_trajectory()["trajectory"], [])
        env.step.assert_not_called()

    def test_transient_provider_retry_preserves_prompt_and_sums_cost(self):
        agent, _, model = self.setup_run([], lambda _: ("unexpected", False))
        model.side_effect = [(False, "context_length_exceeded", 0.25), (True, bash("ls"), 0.5)]
        response, action, cost = agent.predict("fixture")
        self.assertEqual(response, bash("ls"))
        self.assertEqual(action, self.runner.Bash(code="ls"))
        self.assertEqual(cost, 0.75)
        self.assertEqual(model.call_args_list[0].args[0]["messages"][0],
                         model.call_args_list[1].args[0]["messages"][0])

    def test_traced_pilot_overflow_does_not_retry_or_shorten_history(self):
        agent, _, model = self.setup_run([bash("ls")], lambda _: ("", False))
        agent.predict("first")
        history = list(agent.history_messages)
        model.side_effect = [(False, "context_length_exceeded", 0.25)]
        with patch.dict(os.environ, {"ELT_PILOT_TRACE": "fixture"}):
            with self.assertRaisesRegex(RuntimeError, "context_length_exceeded"):
                agent.predict("second")
        self.assertEqual(model.call_count, 2)
        self.assertEqual(agent.history_messages, history)

    def test_new_task_resets_previous_responses(self):
        agent, env, model = self.setup_run([terminate("first"), terminate("second")],
                                          lambda _: ("done", True))
        self.assertEqual(agent.run(), (True, "first"))
        agent.set_env_and_task(env)
        self.assertEqual(agent.run(), (True, "second"))
        self.assertEqual(agent.get_trajectory()["trajectory"][0]["response"], terminate("second"))
        self.assertEqual(model.call_count, 2)
