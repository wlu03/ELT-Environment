"""Check the optional native Inkling 2 path without credentials or inference."""

import os
import unittest
from importlib.metadata import PackageNotFoundError, version
from unittest.mock import patch

from elt_environment.inkling_cache import InklingPrompt
from elt_environment.prompt_cache import release_renderer, session_renderer
from elt_environment.protocol import call


def has_inkling():
    try:
        return (version("tinker-cookbook"), version("tml-renderers"), version("tinker")) in {
            ("0.7.1", "0.4.2", "0.38.0"),
            ("0.6.0", "0.4.2", "0.38.0"),
        }
    except PackageNotFoundError:
        return False


@unittest.skipUnless(has_inkling(), "requires the optional Inkling Mini evaluation packages")
class NativePrefixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from elt_environment.env import cached_renderer

        with patch.dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1"):
            # Eval uses the Small tokenizer for Mini on Cookbook 0.6.0.
            tokenizer = (
                "thinkingmachines/Inkling-2-Small"
                if version("tinker-cookbook") == "0.6.0"
                else "thinkingmachines/Inkling-2-Mini:peft:65536:free"
            )
            cls.original = cached_renderer(tokenizer, "tml_v0")

    def setUp(self):
        self.renderer = session_renderer(self.original)
        self.prompt = self.renderer.build_generation_prompt
        self.assertIsInstance(self.prompt, InklingPrompt)
        self.addCleanup(release_renderer, self.renderer)

    def compare(self, messages, **opts):
        expected = self.original.build_generation_prompt(messages, **opts)
        actual = self.prompt(messages, **opts)
        self.assertEqual(expected.model_dump_json(), actual.model_dump_json())
        self.assertEqual(expected.to_ints(), actual.to_ints())
        return actual

    def test_native_extension_tools_thinking_and_repeated_token_count(self):
        tools = [{"name": "tables", "description": "List tables", "parameters": {"type": "object"}}]
        transcript = self.original.create_conversation_prefix_with_tools(tools, "Use SQL")
        self.compare(transcript)
        transcript.append({"role": "user", "content": "Which tables?"})
        self.compare(transcript)
        transcript += [
            {
                "role": "assistant",
                "content": [{"type": "thinking", "thinking": "Inspect"}],
                "tool_calls": [call("tables", {"schema": "main", "limit": 1}, "c1")],
            },
            {"role": "tool", "name": "tables", "tool_call_id": "c1", "content": "雪\n🗂️"},
        ]
        self.compare(transcript)
        self.assertIsNotNone(self.prompt.history)
        self.compare(transcript)
        transcript += [
            {"role": "assistant", "content": "One."},
            {"role": "user", "content": "Next"},
        ]
        self.compare(transcript)
        # In-place edits including ordering of tool arguments must invalidate the prefix.
        transcript[-4]["tool_calls"] = [call("tables", {"limit": 1, "schema": "main"}, "c1")]
        self.compare(transcript)
        self.assertIsNone(self.prompt.history)
        self.compare(transcript[:3])
        transcript[0]["content"] = "A different system message"
        self.compare(transcript)

    def test_overrides_budget_and_bridge_isolation(self):
        transcript = [{"role": "user", "content": "Hi"}]
        self.compare(transcript)
        other = session_renderer(self.original)
        self.assertFalse(other.build_generation_prompt.prefix)
        self.assertTrue(self.prompt.prefix)
        self.compare(transcript, effort=0.22)
        self.assertFalse(self.prompt.prefix)
        with patch("elt_environment.inkling_cache._MAX_BYTES", 8):
            self.compare(transcript)
        self.assertFalse(self.prompt.prefix)
        with patch("elt_environment.inkling_cache._MAX_TOKENS", 1):
            self.compare(transcript)
        self.assertFalse(self.prompt.prefix)
        self.compare(transcript)
        release_renderer(self.renderer)
        self.assertFalse(self.prompt.prefix)
        self.assertFalse(self.prompt.tokens)
        self.assertIsNone(self.prompt.history)
        self.assertIsNone(self.prompt.template)
        self.assertFalse(self.prompt.tool_turns)

    @staticmethod
    def tool_turn(i):
        return [
            {
                "role": "assistant",
                "content": f"Check row {i}",
                "tool_calls": [call("tables", {"row": i}, str(i))],
            },
            {
                "role": "tool",
                "tool_call_id": str(i),
                "content": ("🌐\r\nα\n" * (i % 3 + 1)) + ("x" * (i * 13)),
            },
        ]

    def test_rolling_tool_elisions_preserve_all_tokens_and_earlier_observations(self):
        transcript = [{"role": "user", "content": "List tables"}]
        self.compare(transcript)
        saved = []
        for i in range(16):
            if i >= 4:
                old = transcript[2 * (i - 4) + 2]
                lines = len(old["content"].splitlines())
                old["content"] = f"Old environment output: ({lines} lines omitted)"
            transcript.extend(self.tool_turn(i))
            obs = self.compare(transcript)
            self.assertEqual(len(self.prompt.tool_turns), min(i + 1, 4))
            saved.append((obs, obs.model_dump_json()))
        self.compare(transcript)
        for previous, original in saved:
            self.assertEqual(previous.model_dump_json(), original)
        release_renderer(self.renderer)
        self.assertFalse(self.prompt.tool_turns)

    def test_other_edits_alongside_omission_force_a_fresh_render(self):
        for change in ("user", "count", "second_tool"):
            with self.subTest(change=change):
                transcript = [{"role": "user", "content": "List tables"}]
                self.compare(transcript)
                for i in (0, 1):
                    transcript.extend(self.tool_turn(i))
                    self.compare(transcript)
                transcript[2]["content"] = "Old environment output: (2 lines omitted)"
                if change == "user":
                    transcript[0]["content"] = "List other tables"
                if change == "count":
                    transcript[2]["content"] = "Old environment output: (7 lines omitted)"
                if change == "second_tool":
                    transcript[4]["content"] = "Edited too"
                transcript.extend(self.tool_turn(2))
                self.compare(transcript)
                self.assertIsNone(self.prompt.history)
                self.assertFalse(self.prompt.tool_turns)

    def test_failed_extension_rebuilds_and_preserves_validation(self):
        transcript = [{"role": "user", "content": "Hi"}]
        self.compare(transcript)
        transcript.append({"role": "assistant", "content": "Hi again"})
        with patch.object(self.prompt, "_extend", side_effect=ValueError("unsupported turn")):
            self.compare(transcript)
        transcript.append(
            {"role": "assistant", "content": "", "tool_calls": [call("x", "[]", "t")]}
        )
        with self.assertRaises(ValueError) as expected:
            self.original.build_generation_prompt(transcript)
        with self.assertRaises(ValueError) as observed:
            self.prompt(transcript)
        self.assertEqual(str(observed.exception), str(expected.exception))
        self.assertFalse(self.prompt.prefix)

    def test_unknown_wheel_or_renderer_uses_shared_path(self):
        with patch("elt_environment.inkling_cache.version", return_value="future"):
            self.assertIs(session_renderer(self.original), self.original)
