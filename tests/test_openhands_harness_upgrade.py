import asyncio
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


def sdk_available():
    try:
        return importlib.util.find_spec("openhands.sdk") is not None
    except ModuleNotFoundError:
        return False


@unittest.skipUnless(sdk_available(), "OpenHands tests require the pinned worker environment")
class OpenHandsHarnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.enterClassContext(patch.dict(os.environ, {
            "LITELLM_LOCAL_MODEL_COST_MAP": "True",
            "OPENHANDS_SUPPRESS_BANNER": "1",
        }))
        path = Path(__file__).resolve().parents[1] / "agents/openhands/run.py"
        spec = importlib.util.spec_from_file_location("test_openhands_elt_runner", path)
        cls.runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.runner)

    def setUp(self):
        self.agent = self.runner.build_agent("openai/gpt-4.1", "offline-fixture-key", "ELT system")

    def test_traced_pilot_stays_uncondensed_after_remote_serialization(self):
        from openhands.sdk import Agent

        with patch.dict(os.environ, {"ELT_PILOT_TRACE": "fixture"}):
            agent = self.runner.build_agent("openai/gpt-4.1", "offline-fixture-key", "ELT system")
        self.assertIsNone(agent.condenser)
        self.assertIsNone(Agent.model_validate_json(agent.model_dump_json()).condenser)

    def test_remote_serialization_preserves_history_and_terminal_settings(self):
        from openhands.sdk import Agent

        payload = self.agent.model_dump_json()
        self.assertNotIn("offline-fixture-key", payload)
        remote = Agent.model_validate_json(payload)
        self.assertEqual(remote.llm.usage_id, "agent")
        self.assertEqual(remote.condenser.llm.usage_id, "condenser")
        self.assertEqual(remote.condenser.max_size, 48)
        self.assertEqual(remote.condenser.max_tokens, 32_000)
        self.assertEqual(remote.condenser.keep_first, 2)
        tools = {tool.name: tool.params for tool in remote.tools}
        self.assertEqual(set(tools), {"file_editor", "terminal", "grep", "glob"})
        self.assertEqual(tools["terminal"]["max_observation_wait_seconds"], 120)
        self.assertIn("FinishTool", remote.include_default_tools)

    def test_only_a_matching_finish_observation_submits_the_task(self):
        from openhands.sdk.event import ActionEvent, MessageEvent, ObservationEvent
        from openhands.sdk.llm import Message, MessageToolCall, TextContent
        from openhands.sdk.tool.builtins import FinishAction, FinishExecutor

        recorder = self.runner.TrajectoryRecorder()
        action = FinishAction(message="Verified the two stages")
        event = ActionEvent(
            thought=[], tool_name="finish", tool_call_id="call_end", action=action,
            tool_call=MessageToolCall(id="call_end", name="finish", arguments=action.model_dump_json(),
                                      origin="completion"), llm_response_id="response_end",
        )
        observation = ObservationEvent(
            observation=FinishExecutor()(action), action_id=event.id,
            tool_name="finish", tool_call_id="call_end",
        )
        text = MessageEvent(source="agent", llm_message=Message(
            role="assistant", content=[TextContent(text="RESULT: SUCCESS")],
        ))
        conversation = Mock()

        def finish():
            recorder.record(event)
            recorder.record(observation.model_copy(update={"tool_call_id": "different"}))
            self.assertIsNone(recorder.submission.message)
            recorder.record(observation)

        actions = iter((lambda: recorder.record(text), finish))
        conversation.run.side_effect = lambda: next(actions)()
        asyncio.run(self.runner.run_until_submitted(conversation, recorder, "Build", 10))
        self.assertEqual(conversation.send_message.call_count, 2)
        self.assertEqual(recorder.final_text, action.message)
        self.assertEqual(recorder.submission.result(error=False), {
            "finished": True, "exit_status": "submitted", "continuations": 1,
        })
        self.assertFalse(recorder.submission.result(error=True)["finished"])

    def test_text_only_is_bounded_and_never_counts_as_finish(self):
        from openhands.sdk.event import MessageEvent
        from openhands.sdk.llm import Message, TextContent

        for limit, expected_runs in ((20, 4), (2, 2)):
            recorder = self.runner.TrajectoryRecorder()
            conversation = Mock()
            conversation.run.side_effect = lambda recorder=recorder: recorder.record(MessageEvent(
                source="agent", llm_message=Message(role="assistant", content=[TextContent(text="Applying now.")])
            ))
            asyncio.run(self.runner.run_until_submitted(conversation, recorder, "Build", limit))
            self.assertEqual(conversation.run.call_count, expected_runs)
            self.assertEqual(recorder.submission.result(error=False)["exit_status"], "incomplete")

    def make_view(self, num_batches, *, reuse_ids=False):
        from openhands.sdk.context.view import View
        from openhands.sdk.event import ActionEvent, MessageEvent, ObservationEvent, SystemPromptEvent
        from openhands.sdk.llm import Message, MessageToolCall, TextContent
        from openhands.tools.terminal.definition import TerminalAction, TerminalObservation
        from openhands.tools.terminal.metadata import CmdOutputMetadata

        events = [
            SystemPromptEvent(system_prompt=TextContent(text="ELT system"), tools=[]),
            MessageEvent(source="user", llm_message=Message(
                role="user", content=[TextContent(text="Build the Airbyte pipeline and dbt models")]
            )),
        ]
        for batch in range(num_batches):
            actions, observations = [], []
            for index in range(2):
                call_id = f"functions.terminal:{index}" if reuse_ids else f"call_{batch}_{index}"
                command = f"echo tool-{batch}-{index}"
                action = ActionEvent(
                    thought=[],
                    tool_name="terminal",
                    tool_call_id=call_id,
                    tool_call=MessageToolCall(
                        id=call_id, name="terminal", arguments=json.dumps({"command": command}),
                        origin="completion",
                    ),
                    action=TerminalAction(command=command),
                    llm_response_id=f"batch_{batch}",
                )
                exit_code = 7 if batch == num_batches - 1 and index == 1 else 0
                observation = TerminalObservation(
                    command=command,
                    content=[TextContent(text=f"output-{batch}-{index}")],
                    exit_code=exit_code,
                    metadata=CmdOutputMetadata(exit_code=exit_code),
                )
                actions.append(action)
                observations.append(ObservationEvent(
                    observation=observation, action_id=action.id,
                    tool_name=action.tool_name, tool_call_id=call_id,
                ))
            events.extend(actions + observations)
        return View.from_events(events)

    def test_pinned_sdk_keeps_later_exit_status_only_with_unique_ids(self):
        from openhands.sdk.event import ObservationEvent

        def outcomes(view):
            return [
                event.observation.exit_code for event in view.events
                if isinstance(event, ObservationEvent)
            ]

        self.assertEqual(outcomes(self.make_view(2, reuse_ids=True)), [0, 0])
        self.assertEqual(outcomes(self.make_view(2)), [0, 0, 0, 7])

    def test_short_history_is_untouched(self):
        from openhands.sdk import LLM

        view = self.make_view(2)
        with patch.object(LLM, "get_token_count", return_value=8000), patch.object(
            LLM, "generate"
        ) as summarize:
            self.assertIs(self.agent.condenser.condense(view, agent_llm=self.agent.llm), view)
        summarize.assert_not_called()

    def assert_earlier_condensation(self, num_batches, estimated_tokens_per_message, *, remote=False):
        from openhands.sdk import LLM, Message, TextContent
        from openhands.sdk.context.view import View
        from openhands.sdk.event import ActionEvent, Condensation, ObservationEvent

        view = self.make_view(num_batches)
        if remote:
            self.assertLess(len(view), self.agent.condenser.max_size)
        old_ids = [event.id for event in view.events]
        response = SimpleNamespace(
            id="summary_fixture",
            message=Message(role="assistant", content=[TextContent(text="Known EL progress")]),
        )
        with patch.object(
            LLM, "get_token_count", autospec=True,
            side_effect=lambda _llm, messages, **_kwargs: (
                len(messages) * estimated_tokens_per_message
            ),
        ):
            if remote:
                with patch.object(LLM, "agenerate", return_value=response) as summarize:
                    result = asyncio.run(self.agent.condenser.acondense(view, agent_llm=self.agent.llm))
                summarize.assert_awaited_once()
            else:
                with patch.object(LLM, "generate", return_value=response) as summarize:
                    result = self.agent.condenser.condense(view, agent_llm=self.agent.llm)
                summarize.assert_called_once()
        self.assertIsInstance(result, Condensation)
        self.assertEqual([event.id for event in view.events], old_ids)
        compacted = View.from_events([*view.events, result])
        self.assertEqual([event.id for event in compacted.events[:2]], old_ids[:2])
        self.assertLess(len(compacted), len(view))
        self.assertEqual(compacted.events[2].summary, "Known EL progress")
        calls = {
            event.tool_call_id for event in compacted.events if isinstance(event, ActionEvent)
        }
        results = {
            event.tool_call_id: event.observation
            for event in compacted.events if isinstance(event, ObservationEvent)
        }
        self.assertEqual(calls, set(results))
        self.assertNotIn("call_0_0", results)
        self.assertIn(f"call_{num_batches - 1}_0", results)
        self.assertEqual(results[f"call_{num_batches - 1}_1"].exit_code, 7)

    def test_event_pressure_preserves_task_and_parallel_tool_pairs(self):
        self.assert_earlier_condensation(14, 100)

    def test_token_pressure_triggers_before_event_limit(self):
        self.assert_earlier_condensation(8, 1500, remote=True)

    def test_optional_summary_failure_preserves_events(self):
        from openhands.sdk import LLM

        view = self.make_view(14)
        with patch.object(LLM, "get_token_count", return_value=8000), patch.object(
            LLM, "generate", side_effect=RuntimeError("fixture summary service unavailable")
        ) as summarize:
            self.assertIs(self.agent.condenser.condense(view, agent_llm=self.agent.llm), view)
        summarize.assert_called_once()
