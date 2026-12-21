"""Budget pressure should shorten tool output, not lose tool history."""

import asyncio
import unittest
from types import SimpleNamespace

from aiohttp import ClientSession

from elt_environment.bridge import Bridge
from elt_environment.protocol import Request, call, completion, parse_request


class CharacterRenderer:
    def create_conversation_prefix_with_tools(self, tools, system):
        return [{"role": "system", "content": system, "tools": tools}]

    def build_generation_prompt(self, messages):
        length = sum(len(str(message.get("content", ""))) + 10 for message in messages)
        return SimpleNamespace(messages=messages, length=length)


class ContextBudgetTests(unittest.TestCase):
    def setUp(self):
        self.renderer = CharacterRenderer()
        old = "HEAD_OF_OLD_OUTPUT" + "a" * 8500 + "TAIL_OF_OLD_OUTPUT"
        self.messages = [
            {"role": "system", "content": "System instructions"},
            {"role": "user", "content": "Create the pipeline"},
            {"role": "assistant", "content": "", "tool_calls": [call("Read", {}, "old")]},
            {"role": "tool", "tool_call_id": "old", "content": old},
            {"role": "assistant", "content": "", "tool_calls": [
                call("Read", {}, "new"), call("Bash", {}, "peer"),
            ]},
            {"role": "tool", "tool_call_id": "peer", "content": "second result" * 50},
            {"role": "tool", "tool_call_id": "new", "content": "latest result" * 50},
        ]
        self.request = Request("messages", {}, self.messages, [], set())

    def test_within_budget_is_unchanged(self):
        plain = self.request.render(self.renderer)
        fitting = self.request.render(self.renderer, max_input_tokens=plain.length)
        self.assertEqual(fitting.messages, self.messages)
        self.assertEqual(fitting.length, plain.length)

    def test_older_output_is_shortened_without_damaging_latest_batch(self):
        observation = self.request.render(self.renderer, max_input_tokens=6000)
        self.assertLessEqual(observation.length, 6000)
        shortened = observation.messages[3]["content"]
        self.assertTrue(shortened.startswith("HEAD_OF_OLD_OUTPUT"))
        self.assertTrue(shortened.endswith("TAIL_OF_OLD_OUTPUT"))
        self.assertIn("shortened to fit context", shortened)
        self.assertEqual(observation.messages[:3], self.messages[:3])
        self.assertEqual(observation.messages[4:], self.messages[4:])
        self.assertEqual(observation.messages[3]["tool_call_id"], "old")
        self.assertGreater(len(self.request.messages[3]["content"]), 8500)

    def test_oversized_recent_output_is_shortened_only_when_needed(self):
        self.messages[-1]["content"] = "LATEST_HEAD" + "b" * 20000 + "LATEST_TAIL"
        observation = self.request.render(self.renderer, max_input_tokens=2500)
        self.assertLessEqual(observation.length, 2500)
        self.assertEqual([m["tool_call_id"] for m in observation.messages if m["role"] == "tool"],
                         ["old", "peer", "new"])
        latest = observation.messages[-1]["content"]
        self.assertTrue(latest.startswith("LATEST_HEAD"))
        self.assertTrue(latest.endswith("LATEST_TAIL"))
        self.assertIn("shortened to fit context", latest)

    def test_immutable_history_that_cannot_fit_is_not_removed(self):
        self.messages[1]["content"] = "Task instructions" * 5000
        observation = self.request.render(self.renderer, max_input_tokens=500)
        self.assertGreater(observation.length, 500)
        self.assertEqual(observation.messages[1], self.messages[1])
        self.assertEqual(len(observation.messages), len(self.messages))

    def test_chat_and_responses_preserve_provider_tool_result_ids(self):
        payload = "terminal output" * 1000
        fixtures = {
            "chat": {"messages": [
                {"role": "assistant", "tool_calls": [
                    call("terminal", {"command": "build"}, "chat-1").model_dump(),
                ]},
                {"role": "tool", "tool_call_id": "chat-1", "content": payload},
            ]},
            "responses": {"input": [
                {"type": "shell_call", "call_id": "shell-1", "action": {"commands": ["build"]}},
                {"type": "shell_call_output", "call_id": "shell-1", "output": payload},
            ]},
        }
        for protocol, body in fixtures.items():
            with self.subTest(protocol=protocol):
                request = parse_request(protocol, body)
                result = request.render(self.renderer, max_input_tokens=3800)
                tool_call = result.messages[-2]["tool_calls"][0]
                self.assertEqual(result.messages[-1]["tool_call_id"], tool_call.id)
                self.assertIn("shortened to fit context", result.messages[-1]["content"])


class ContextBudgetBridgeTests(unittest.IsolatedAsyncioTestCase):
    async def test_count_tokens_is_raw_but_sampling_uses_compacted_observation(self):
        bridge = Bridge(CharacterRenderer(), max_input_tokens=2000)
        await bridge.start()
        self.addAsyncCleanup(bridge.close)
        body = {
            "messages": [
                {"role": "user", "content": "Read remaining logs"},
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "toolu_before", "name": "Bash", "input": {}},
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_before", "content": "x" * 9000},
                ]},
            ],
        }
        async with ClientSession(headers={"x-api-key": bridge.token}) as client:
            url = f"http://127.0.0.1:{bridge.port}/v1/messages"
            async with client.post(url + "/count_tokens", json=body) as response:
                self.assertEqual(response.status, 200)
                self.assertGreater((await response.json())["input_tokens"], 9000)
            self.assertTrue(bridge.pending.empty())

            async def send():
                async with client.post(url, json=body) as response:
                    self.assertEqual(response.status, 200)
                    return await response.json()

            sending = asyncio.create_task(send())
            try:
                pending = await asyncio.wait_for(bridge.pending.get(), timeout=3)
                self.assertLessEqual(pending.observation.length, 2000)
                self.assertEqual(pending.observation.messages[-1]["tool_call_id"], "toolu_before")
                self.assertEqual(pending.request.messages[-1]["content"], "x" * 9000)
                pending.reply.set_result(completion(
                    pending.request, {"role": "assistant", "content": "Done"}, 2000, 1,
                ))
                self.assertEqual((await asyncio.wait_for(sending, timeout=3))["stop_reason"], "end_turn")
            finally:
                if not sending.done():
                    sending.cancel()
                    await asyncio.gather(sending, return_exceptions=True)
