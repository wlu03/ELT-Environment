"""Incremental text prompts for the Inkling 2 renderer used by local evaluations."""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version

from pydantic_core import to_json
from tinker import EncodedTextChunk, ModelInput

# Hold one prefix per bridge, bounded even for malformed or oversized requests.
_MAX_BYTES = 512 * 1024
_MAX_TOKENS = 131_072
_MAX_MESSAGES = 1_024


def _text_turn(message):
    if not isinstance(message, dict):
        return False
    content = message.get("content")
    return isinstance(content, str) or (
        isinstance(content, list)
        and all(
            isinstance(part, dict) and part.get("type") in {"text", "thinking"} for part in content
        )
    )


@dataclass(slots=True)
class _ToolTurn:
    content: str
    span: int
    history_start: int
    history_stop: int
    start: int
    stop: int


def _tool_pair(messages):
    return (
        len(messages) == 2
        and messages[0].get("role") == "assistant"
        and isinstance(messages[0].get("tool_calls"), list)
        and len(messages[0]["tool_calls"]) == 1
        and isinstance(messages[1].get("tool_call_id"), str)
        and getattr(messages[0]["tool_calls"][0], "id", None) == messages[1]["tool_call_id"]
        and messages[1].get("role") == "tool"
        and isinstance(messages[1].get("content"), str)
    )


class InklingPrompt:
    """Reuse the exact previously rendered prefix of a growing transcript.

    The native bridge handles assistant boundaries, tool calls and thinking
    spans. TMLv0 compacts text into one SDK chunk. Preserve that boundary and
    share immutable token integers across the observations in a rollout.
    """

    def __init__(self, renderer):
        from tinker_cookbook.third_party.tml_renderers_compat import (
            tinker_messages_to_message_list,
        )
        from tml_renderers import chat

        self.chat = chat
        self.convert = tinker_messages_to_message_list
        self.build = renderer.build_generation_prompt
        self.native = renderer._tml_renderer
        self.clear()

    def clear(self):
        self.prefix = b""
        self.count = 0
        self.tokens = ()
        self.template = self.history = self.spans = None
        self.tool_turns: dict[int, _ToolTurn] = {}

    def _output(self, tokens):
        # The SDK validated the previous prefix. Validate the new IDs once
        # and avoid walking tens of thousands of old IDs on every turn.
        chunk = self.template.model_copy(update={"tokens": tokens})
        return ModelInput(chunks=[chunk])

    def __call__(self, messages, *args, **kwargs):
        if (
            args
            or kwargs
            or not isinstance(messages, list)
            or not 0 < len(messages) <= _MAX_MESSAGES
            or not all(map(_text_turn, messages))
        ):
            self.clear()
            return self.build(messages, *args, **kwargs)
        try:
            key = to_json(messages, inf_nan_mode="constants")
        except (TypeError, ValueError, UnicodeError):
            self.clear()
            return self.build(messages)
        if len(key) > _MAX_BYTES:
            self.clear()
            return self.build(messages)

        if self.prefix:
            added = messages[self.count :]
            if not added and key == self.prefix + b"]":
                return self._output(self.tokens)
            if added and all(m.get("role") in ("assistant", "tool", "user") for m in added):
                try:
                    if key.startswith(self.prefix) or (_tool_pair(added) and self._elide(messages)):
                        return self._extend(messages, added, key)
                except (
                    ValueError,
                    TypeError,
                    AttributeError,
                    RuntimeError,
                    OverflowError,
                    LookupError,
                ):
                    # Let the original renderer validate and report any failure.
                    pass

        self.clear()
        output = self.build(messages)
        if (
            len(output.chunks) == 1
            and type(output.chunks[0]) is EncodedTextChunk
            and output.length <= _MAX_TOKENS
            and any(m["role"] == "user" for m in messages)
        ):
            self.template = output.chunks[0]
            self.tokens = tuple(self.template.tokens)
            self.prefix = key[:-1]
            self.count = len(messages)
        return output

    def _elide(self, messages):
        # The SWE history processor replaces exactly one old observation on
        # each turn once its sliding window fills. Match both the exact
        # replacement and every other byte of the previous request.
        for index, turn in self.tool_turns.items():
            item = messages[index]
            if item.get("content") != turn.content:
                break
        else:
            return False
        if (
            item.get("content")
            != f"Old environment output: ({len(turn.content.splitlines())} lines omitted)"
        ):
            return False
        previous = messages[: self.count]
        previous[index] = {**item, "content": turn.content}
        if to_json(previous, inf_nan_mode="constants") != self.prefix + b"]":
            return False

        # In the supported TML renderers, complete assistant/tool turns are
        # independently framed. Rebuild the changed frame with its actual
        # preceding context. Any change to that prefix disables the shortcut.
        history = self.history.messages
        before = self.chat.MessageList(history[: turn.history_start])
        prefix = self.spans[: turn.span]
        edited = self.convert(messages[index - 1 : index + 1])
        complete, suffix, _ = self.native.bridge_to_next_turn(prefix, before, edited)
        if (
            len(suffix) != 1
            or len(complete) != len(prefix) + 1
            or len(edited.messages) != turn.history_stop - turn.history_start
            or any(a.span != b.span for a, b in zip(prefix, complete))
        ):
            return False
        replacement = EncodedTextChunk(tokens=suffix[0].span.tokens)
        self.history = self.chat.MessageList(
            history[: turn.history_start] + edited.messages + history[turn.history_stop :]
        )
        self.spans = complete + self.spans[turn.span + 1 :]
        self.tokens = (
            self.tokens[: turn.start] + tuple(replacement.tokens) + self.tokens[turn.stop :]
        )
        del self.tool_turns[index]
        shift = len(replacement.tokens) - (turn.stop - turn.start)
        for i, later in self.tool_turns.items():
            if i > index:
                later.start += shift
                later.stop += shift
        return True

    def _extend(self, messages, added, key):
        history = self.history
        spans = self.spans
        if history is None:
            history = self.convert(messages[: self.count])
            spans = [self.chat.TokenSpan(self.chat.EncodedTextTokenSpan(self.tokens))]
        extra = self.convert(added)
        complete, suffix, _ = self.native.bridge_to_next_turn(spans, history, extra)
        if len(complete) != len(spans) + len(suffix) or any(
            old.span != new.span for old, new in zip(spans, complete)
        ):
            raise ValueError("the renderer changed an earlier span")
        delta = EncodedTextChunk(tokens=[token for s in suffix for token in s.span.tokens])
        tokens = self.tokens + tuple(delta.tokens)
        output = self._output(tokens)
        if len(tokens) > _MAX_TOKENS:
            self.clear()
        else:
            old_messages, extra_messages = history.messages, extra.messages
            if _tool_pair(added) and len(suffix) == 1:
                self.tool_turns[len(messages) - 1] = _ToolTurn(
                    added[1]["content"],
                    len(spans),
                    len(old_messages),
                    len(old_messages) + len(extra_messages),
                    len(self.tokens),
                    len(tokens),
                )
            else:
                self.tool_turns.clear()
            self.history = self.chat.MessageList(old_messages + extra_messages)
            self.spans = complete
            self.tokens = tokens
            self.prefix = key[:-1]
            self.count = len(messages)
        return output


_NATIVE_RENDERERS = {
    ("0.7.1", "0.4.2", "0.38.0"): ("tml_renderers.renderers", "Inkling2"),
    ("0.6.0", "0.4.2", "0.38.0"): ("tml_renderers.v0", "Renderer"),
}


def session_inkling(renderer):
    """Use the tested native bridge only with a matching optional SDK stack."""
    native = getattr(renderer, "_tml_renderer", None)
    try:
        stack = version("tinker-cookbook"), version("tml-renderers"), version("tinker")
        if (type(native).__module__, type(native).__name__) != _NATIVE_RENDERERS.get(stack):
            return renderer
        if not renderer.has_extension_property:
            return renderer
        local = copy(renderer)
        local.build_generation_prompt = InklingPrompt(renderer)
    except (ImportError, AttributeError, PackageNotFoundError):
        return renderer
    return local
