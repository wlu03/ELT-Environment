import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import yaml


SWE_ROOT = Path(__file__).resolve().parents[1] / "agents" / "SWE-agent"
ELT_CONFIG = yaml.safe_load((SWE_ROOT / "config" / "elt_fc.yaml").read_text())["agent"]
HAS_WORKER_DEPS = all(find_spec(name) is not None for name in ("swerex", "simple_parsing", "litellm"))


class SWEHarnessConfigTests(unittest.TestCase):
    def test_elt_timeout_covers_the_documented_sixty_second_gap(self):
        self.assertEqual(ELT_CONFIG["tools"]["execution_timeout"], 120)
        self.assertIs(ELT_CONFIG["tools"]["report_shell_failures"], True)
        self.assertIn("short, bounded queries", ELT_CONFIG["templates"]["system_template"])


@unittest.skipUnless(HAS_WORKER_DEPS, "requires the SWE-agent worker dependencies")
class SWEHarnessRuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from swerex.deployment.local import LocalDeployment

        sys.path.insert(0, str(SWE_ROOT))
        cls.addClassCleanup(sys.path.remove, str(SWE_ROOT))
        from sweagent.agent.agents import Agent, AgentConfig
        from sweagent.agent.models import InstantEmptySubmitModelConfig
        from sweagent.agent.problem_statement import EmptyProblemStatement
        from sweagent.environment.swe_env import SWEEnv
        from sweagent.tools.tools import ToolConfig
        from sweagent.types import StepOutput

        cls.LocalDeployment = LocalDeployment
        cls.Agent = Agent
        cls.AgentConfig = AgentConfig
        cls.InstantEmptySubmitModelConfig = InstantEmptySubmitModelConfig
        cls.EmptyProblemStatement = EmptyProblemStatement
        cls.SWEEnv = SWEEnv
        cls.ToolConfig = ToolConfig
        cls.StepOutput = StepOutput

    def make_agent(self, env, *, report=True, strict=False):
        config = self.ToolConfig(
            execution_timeout=ELT_CONFIG["tools"]["execution_timeout"],
            report_shell_failures=report,
            env_variables={"WINDOW": 12},
        )
        agent = self.Agent.from_config(
            self.AgentConfig(model=self.InstantEmptySubmitModelConfig(), tools=config)
        )
        agent._always_require_zero_exit_code = strict
        agent._env = env
        agent._problem_statement = self.EmptyProblemStatement()
        return agent

    def local_env(self):
        env = self.SWEEnv(deployment=self.LocalDeployment(), repo=None, post_startup_commands=[])
        self.addCleanup(env.close)
        env.start()
        return env

    def test_real_shell_pipeline_failure_is_visible_even_when_tail_succeeds(self):
        env = self.local_env()
        agent = self.make_agent(env)
        agent.tools.reset(env)

        failed = agent.handle_action(self.StepOutput(
            action="(printf 'compile error\\n'; exit 17) | tail -1",
            tool_call_ids=["fixture-bash-17"],
        ))
        self.assertEqual(failed.observation.strip(), "compile error\n\n[Shell exited with status 17]")
        self.assertFalse(failed.done)
        self.assertIsNone(failed.submission)
        agent.add_step_to_history(failed)
        result_message = agent.messages[-1]
        self.assertEqual(result_message["role"], "tool")
        self.assertEqual(result_message["tool_call_ids"], ["fixture-bash-17"])
        self.assertIn("[Shell exited with status 17]", result_message["content"])

        success = agent.handle_action(self.StepOutput(action="printf 'valid output\\n' | tail -1"))
        self.assertEqual(success.observation.strip(), "valid output")
        quiet_failure = agent.handle_action(self.StepOutput(action="false"))
        self.assertEqual(quiet_failure.observation.strip(), "[Shell exited with status 1]")

    def test_non_elt_shell_keeps_original_pipeline_and_observation_behavior(self):
        env = self.local_env()
        agent = self.make_agent(env, report=False)
        agent.tools.reset(env)
        self.assertEqual(self.ToolConfig().execution_timeout, 30)
        self.assertFalse(self.ToolConfig().report_shell_failures)
        result = agent.handle_action(self.StepOutput(action="(printf 'output\\n'; exit 17) | tail -1"))
        self.assertEqual(result.observation.strip(), "output")
        self.assertEqual(env.communicate("false", check="ignore").strip(), "")

    def test_timeout_is_bounded_and_interrupts_once_before_continuing(self):
        from swerex.exceptions import CommandTimeoutError

        env = Mock()
        env.communicate.side_effect = [CommandTimeoutError("timed out"), "job starting"]
        agent = self.make_agent(env)
        result = agent.handle_action(self.StepOutput(action="sleep 121"))
        self.assertIn("120 seconds", result.observation)
        self.assertFalse(result.done)
        env.communicate.assert_called_once_with(
            input="sleep 121", timeout=120, set_last_action=True, check="feedback"
        )
        env.interrupt_session.assert_called_once_with()
        followup = agent.handle_action(self.StepOutput(action="echo job starting"))
        self.assertEqual(followup.observation, "job starting")
        self.assertEqual(env.interrupt_session.call_count, 1)

    def test_missing_exit_status_is_not_reported_as_success(self):
        from swerex.runtime.abstract import BashObservation

        runtime = SimpleNamespace(
            run_in_session=AsyncMock(
                side_effect=[BashObservation(exit_code=None), BashObservation(exit_code=None)]
            )
        )
        env = self.SWEEnv(
            deployment=SimpleNamespace(runtime=runtime), repo=None, post_startup_commands=[]
        )
        agent = self.make_agent(env)
        result = agent.handle_action(self.StepOutput(action="printf ''"))
        self.assertEqual(result.observation, "[Shell exit status unavailable]")
        command, record = [item.args[0] for item in runtime.run_in_session.await_args_list]
        self.assertEqual((command.timeout, command.check), (120, "silent"))
        self.assertTrue(record.command.startswith("export LAST_ACTION="))

    def test_strict_replay_still_raises_on_failure(self):
        env = self.local_env()
        agent = self.make_agent(env, strict=True)
        agent.tools.reset(env)
        with self.assertRaisesRegex(RuntimeError, r"exit_code=17"):
            agent.handle_action(self.StepOutput(action="(exit 17) | cat"))
