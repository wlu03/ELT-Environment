"""Exercise tool-call history through the Anthropic Messages endpoint."""

import asyncio
import json
import unittest
from unittest.mock import Mock

from aiohttp import ClientSession

from elt_environment.bridge import Bridge
from elt_environment.protocol import call, completion


class ClaudeBridgeTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        renderer = Mock()
        renderer.build_generation_prompt.side_effect = tuple
        self.bridge = Bridge(renderer)
        await self.bridge.start()
        self.addAsyncCleanup(self.bridge.close)
        self.client = ClientSession(headers={"x-api-key": self.bridge.token})
        self.addAsyncCleanup(self.client.close)

    async def exchange(self, history, calls):
        async def post():
            async with self.client.post(
                f"http://127.0.0.1:{self.bridge.port}/v1/messages",
                json={"messages": history, "stream": True},
            ) as response:
                response.raise_for_status()
                return [
                    json.loads(line[6:])
                    for line in (await response.text()).splitlines()
                    if line.startswith("data: ")
                ]

        request = asyncio.create_task(post())
        try:
            pending = await asyncio.wait_for(self.bridge.pending.get(), timeout=2)
            message = {"role": "assistant", "content": "", "tool_calls": calls}
            reply = completion(pending.request, message, 10, 10)
            reemitted = completion(pending.request, message, 10, 10)
            self.assertEqual(reply["content"], reemitted["content"])
            pending.reply.set_result(reply)
            events = await asyncio.wait_for(request, timeout=2)
        finally:
            if not request.done():
                request.cancel()
                await asyncio.gather(request, return_exceptions=True)

        blocks = {}
        for event in events:
            if event["type"] == "content_block_start":
                blocks[event["index"]] = event["content_block"]
            elif event["type"] == "content_block_delta":
                blocks[event["index"]]["input"] = json.loads(event["delta"]["partial_json"])
        self.assertEqual(list(blocks.values()), reply["content"])
        return pending.observation, list(blocks.values()), events[-2]["delta"]["stop_reason"]

    async def assert_tool_round_trip(self, batches):
        history = [{"role": "user", "content": "Inspect the task inputs."}]
        expected = []
        ids = []
        for batch in batches:
            _, emitted, reason = await self.exchange(history, [item[0] for item in batch])
            self.assertEqual(reason, "tool_use")
            history.append({"role": "assistant", "content": emitted})
            results = []
            for (outgoing, excerpt), block in zip(batch, emitted, strict=True):
                ids.append(block["id"])
                expected.append(
                    (block["id"], outgoing.function.name,
                     json.loads(outgoing.function.arguments), excerpt)
                )
                results.append(
                    {"type": "tool_result", "tool_use_id": block["id"], "content": excerpt}
                )
            history.append({"role": "user", "content": results})

        observation, _, reason = await self.exchange(history, [])
        self.assertEqual(reason, "end_turn")
        # Match the generated tool results to the preceding calls by ID, as SDKs do.
        calls_by_id = {}
        received = []
        for message in observation:
            for tool in message.get("tool_calls", []):
                self.assertNotIn(tool.id, calls_by_id, "tool-call ID reused in conversation")
                calls_by_id[tool.id] = (tool.function.name, json.loads(tool.function.arguments))
            if message["role"] == "tool":
                tool_id = message["tool_call_id"]
                received.append((tool_id, *calls_by_id[tool_id], message["content"]))
        self.assertEqual(received, expected)
        self.assertEqual(list(calls_by_id), ids)
        for tool_id in ids:
            self.assertRegex(tool_id, r"^toolu_[A-Za-z0-9_-]+$")

    async def test_read_retry_keeps_each_result_bound_to_its_call(self):
        await self.assert_tool_round_trip([
            [(call("Read", {"file_path": "/workspace/config.yaml"}, "functions.Read:0"),
              "fixture config result")],
            [(call("Read", {"file_path": "/workspace/elt/main.tf"}, "functions.Read:0"),
              "fixture terraform result"),
             (call("Read", {"file_path": "/workspace/documentation/connection.md"},
                   "functions.Read:1"), "fixture connection result")],
        ])

    async def test_successive_bash_calls_keep_both_results(self):
        await self.assert_tool_round_trip([
            [(call("Bash", {"command": "echo FIRST_RESULT"}, "functions.Bash:0"),
              "FIRST_RESULT")],
            [(call("Bash", {"command": "echo SECOND_RESULT"}, "functions.Bash:0"),
              "SECOND_RESULT")],
        ])
