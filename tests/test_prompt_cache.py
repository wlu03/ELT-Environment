"""The provider bridge must preserve prompt boundaries and isolate attempts."""

import unittest
from dataclasses import replace
from types import SimpleNamespace

import tinker
from elt_environment.bridge import Bridge
from elt_environment.prompt_cache import _SessionMessages, session_renderer
from elt_environment.protocol import call, parse_request
from tinker_cookbook.renderers.base import RenderContext, RenderedMessage


class BPE:
    dropout = None


class Tokenizer:
    __module__ = "transformers.testing"
    is_fast = True

    def __init__(self):
        self.backend_tokenizer = SimpleNamespace(model=BPE())


def render(message, ctx):
    text = message["content"]
    return RenderedMessage(
        header=tinker.EncodedTextChunk(tokens=[ctx.idx]),
        output=[tinker.EncodedTextChunk(tokens=list(text.encode()))],
        stop_overlap=tinker.EncodedTextChunk(tokens=[int(ctx.is_last)]),
    )


class Renderer:
    __module__ = "tinker_cookbook.renderers.qwen3_8"

    def __init__(self):
        self.tokenizer = Tokenizer()
        self.calls = []

    def render_message(self, message, ctx):
        self.calls.append(message["content"])
        return render(message, ctx)

    def build_generation_prompt(self, messages):
        chunks = []
        for idx, message in enumerate(messages):
            context = RenderContext(
                idx=idx,
                is_last=idx == len(messages) - 1,
                prev_message=messages[idx - 1] if idx else None,
                next_message=messages[idx + 1] if idx + 1 < len(messages) else None,
            )
            item = self.render_message(message, context)
            chunks.extend([item.header, *item.output, item.stop_overlap])
        return tinker.ModelInput(chunks=chunks)


class PromptCacheTests(unittest.IsolatedAsyncioTestCase):
    async def test_edit_append_and_release_are_local_to_the_bridge(self):
        renderer = Renderer()
        first, second = Bridge(renderer), Bridge(renderer)
        self.assertIsNot(renderer, first.renderer)
        self.assertIsNot(second.renderer, first.renderer)

        def replay(bridge, *texts):
            body = {"messages": [{"role": "user", "content": text} for text in texts]}
            request = parse_request("chat", body)
            expected = request.render(Renderer())
            actual = request.render(bridge.renderer)
            self.assertEqual(actual.to_ints(), expected.to_ints())
            self.assertEqual(actual.model_dump_json(), expected.model_dump_json())
            return actual

        original = replay(first, "A", "B")
        longer = replay(first, "A", "B", "C")
        self.assertIs(original.chunks[1], longer.chunks[1])
        with self.assertRaises(TypeError):
            original.chunks[1].tokens[0] = 9
        replay(first, "A!", "B", "C")
        replay(first, "A!", "B", "C")
        replay(second, "A", "B")
        self.assertEqual(renderer.calls, ["A", "B", "B", "C", "A!", "B", "A", "B"])
        await first.close()
        self.assertEqual(first.renderer.render_message._size, 0)
        self.assertFalse(first.renderer.render_message._cache)
        self.assertTrue(second.renderer.render_message._cache)
        await second.close()

    def test_all_context_fields_and_tool_arguments_affect_keys(self):
        renderer = Renderer()
        cached = _SessionMessages(renderer.render_message)
        ctx = RenderContext(idx=2, is_last=True)
        msg = {"role": "assistant", "content": "hello", "tool_calls": [call("t", {"x": 1}, "a")]}
        result = cached(msg, ctx)
        self.assertIs(cached(msg, ctx), result)
        for other in (
            replace(ctx, idx=3),
            replace(ctx, is_last=False),
            replace(ctx, prev_message={"role": "tool", "content": "abc"}),
            replace(ctx, next_message={"role": "tool", "content": "def"}),
            replace(ctx, last_user_index=1),
            replace(ctx, in_last_assistant_turn=True),
        ):
            self.assertIsNot(cached(msg, other), result)
        msg["tool_calls"] = [call("t", {"x": 2}, "a")]
        self.assertIsNot(cached(msg, ctx), result)
        self.assertEqual(len(renderer.calls), 8)

    def test_limit_and_oversized_entries(self):
        renderer = Renderer()
        cached = _SessionMessages(renderer.render_message, max_bytes=9000, max_items=2)
        ctx = RenderContext(idx=0, is_last=False)
        for text in ("A", "B", "A", "C", "B", "x" * 900, "x" * 900):
            out = cached({"role": "user", "content": text}, ctx)
            self.assertEqual(list(out.output[0].tokens), list(text.encode()))
            self.assertLessEqual(cached._size, 9000)
            self.assertLessEqual(len(cached._cache), 2)
        self.assertEqual(renderer.calls[:4], ["A", "B", "C", "B"])
        self.assertEqual(len(renderer.calls), 6)
        for i in range(100):
            cached({"role": "user", "content": str(i) * 50}, ctx)
            self.assertLessEqual(cached._size, 9000)

    def test_unrelated_and_stochastic_renderers_are_unchanged(self):
        for other in (object(), SimpleNamespace(tokenizer=Tokenizer())):
            self.assertIs(session_renderer(other), other)
        renderer = Renderer()
        renderer.tokenizer.backend_tokenizer.model.dropout = 0.1
        self.assertIs(session_renderer(renderer), renderer)
        renderer.tokenizer.is_fast = False
        self.assertIs(session_renderer(renderer), renderer)
