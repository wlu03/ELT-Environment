"""OpenHands must receive different IDs for terminal calls on different turns."""

import asyncio
import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from aiohttp import ClientSession

from elt_environment.bridge import Bridge
from elt_environment.env import EltEnv
from elt_environment.protocol import Request, call, completion
from elt_environment.runner import AgentConfig


def sample(command):
    return {
        "role": "assistant", "content": "",
        "tool_calls": [call("terminal", {"command": command}, "functions.terminal:0")],
    }


class OpenHandsBridgeToolIDs(unittest.IsolatedAsyncioTestCase):
    async def test_two_terminal_actions_keep_separate_outcomes_through_the_environment(self):
        renderer = Mock()
        renderer.build_generation_prompt.side_effect = lambda messages: SimpleNamespace(
            length=100, messages=messages,
        )
        renderer.parse_response.side_effect = [
            (sample(command), SimpleNamespace(is_clean=True)) for command in ("echo one", "exit 7")
        ]
        renderer.get_stop_sequences.return_value = []
        bridge = Bridge(renderer)
        await bridge.start()
        self.addAsyncCleanup(bridge.close)
        session = SimpleNamespace(next_request=bridge.pending.get)
        env = EltEnv(
            SimpleNamespace(), renderer, None, 1, AgentConfig(agent="openhands"),
            session_factory=lambda *_: session,
        )
        history = [{"role": "user", "content": "Run two fixture commands."}]
        async with ClientSession(headers={"Authorization": f"Bearer {bridge.token}"}) as client:
            async def post(messages):
                url = f"http://127.0.0.1:{bridge.port}/v1/chat/completions"
                async with client.post(url, json={"messages": messages}) as response:
                    response.raise_for_status()
                    return (await response.json())["choices"][0]["message"]

            request = asyncio.create_task(post(history.copy()))
            env.pending = await asyncio.wait_for(bridge.pending.get(), timeout=3)
            ids = []
            outputs = ("one\nexit=0", "exit=7")
            for answer in outputs:
                step = asyncio.create_task(env.step([1], extra={"stop_reason": "stop"}))
                assistant = await asyncio.wait_for(request, timeout=3)
                tool_id = assistant["tool_calls"][0]["id"]
                ids.append(tool_id)
                history.extend((assistant, {"role": "tool", "tool_call_id": tool_id, "content": answer}))
                request = asyncio.create_task(post(history.copy()))
                self.assertFalse((await asyncio.wait_for(step, timeout=3)).episode_done)

            pending = env.pending
            pending.reply.set_result(completion(
                pending.request, {"role": "assistant", "content": "Done"}, 100, 1,
            ))
            await asyncio.wait_for(request, timeout=3)
            self.assertNotEqual(*ids)
            self.assertEqual(
                [(m["tool_call_id"], m["content"]) for m in pending.request.messages if m["role"] == "tool"],
                list(zip(ids, outputs, strict=True)),
            )
            actions = [tc for m in pending.request.messages for tc in m.get("tool_calls", [])]
            self.assertEqual([a.id for a in actions], ids)
            self.assertEqual([json.loads(a.function.arguments)["command"] for a in actions],
                             ["echo one", "exit 7"])

    def test_ids_are_stable_on_reemission_without_changing_other_chat_clients(self):
        request = Request("chat", {}, [], [], set())
        def tool_id(unique):
            reply = completion(request, sample("echo one"), 100, 1, unique_chat_tool_ids=unique)
            return reply["choices"][0]["message"]["tool_calls"][0]["id"]
        self.assertEqual(tool_id(False), "functions.terminal:0")
        self.assertRegex(tool_id(True), r"^call_[a-f0-9]{32}_0$")
        self.assertEqual(tool_id(True), tool_id(True))
