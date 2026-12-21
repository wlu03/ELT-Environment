"""Bounded, per-attempt reuse of deterministic message rendering."""

from __future__ import annotations

from collections import OrderedDict
from copy import copy
from dataclasses import replace

from pydantic_core import to_json
from tinker import EncodedTextChunk

from elt_environment.inkling_cache import InklingPrompt, session_inkling

_CACHE_BYTES = 8 * 1024 * 1024
_CACHE_ITEMS = 1024


def _freeze(chunk):
    """EncodedTextChunk is frozen but may contain a mutable Sequence[int]."""
    if chunk is None:
        return None
    return chunk.model_copy(update={"tokens": tuple(chunk.tokens)})


class _SessionMessages:
    """Cache exact message/context pairs. The renderer still builds the prompt.

    The same text can tokenize differently when its neighbors, position,
    last user turn, or thinking policy change. Serialize the full RenderContext
    and message together, including ordered tool-call arguments.
    """

    def __init__(self, render, *, max_bytes=_CACHE_BYTES, max_items=_CACHE_ITEMS):
        self._render = render
        self._max_bytes = max_bytes
        self._max_items = max_items
        self._cache = OrderedDict()
        self._size = 0

    def __call__(self, message, ctx):
        try:
            key = to_json((message, ctx), inf_nan_mode="constants")
        except (ValueError, TypeError, UnicodeError):
            return self._render(message, ctx)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key][0]

        rendered = self._render(message, ctx)
        chunks = [
            c for c in (rendered.header, *rendered.output, rendered.stop_overlap) if c is not None
        ]
        if not all(type(c) is EncodedTextChunk for c in chunks):
            return rendered

        # Budget retained bytes, token references, integers and object overhead.
        size = len(key) + 512 + sum(40 * len(c.tokens) + 768 for c in chunks)
        if size > self._max_bytes or not self._max_items:
            return rendered
        while len(self._cache) >= self._max_items or self._size + size > self._max_bytes:
            _, (_, evicted) = self._cache.popitem(last=False)
            self._size -= evicted

        value = replace(
            rendered,
            header=_freeze(rendered.header),
            output=[_freeze(c) for c in rendered.output],
            stop_overlap=_freeze(rendered.stop_overlap),
        )
        self._cache[key] = value, size
        self._size += size
        return value

    def clear(self):
        self._cache.clear()
        self._size = 0


def session_renderer(renderer):
    """Keep private text out of the process-wide shared renderer and tokenizer."""
    if type(renderer).__module__ == "tinker_cookbook.renderers.tml_v0":
        return session_inkling(renderer)
    if type(renderer).__module__ not in {
        "tinker_cookbook.renderers.qwen3",
        "tinker_cookbook.renderers.qwen3_5",
        "tinker_cookbook.renderers.qwen3_8",
    }:
        return renderer
    tokenizer = renderer.tokenizer
    if not type(tokenizer).__module__.startswith("transformers.") or not getattr(
        tokenizer, "is_fast", False
    ):
        return renderer
    model = getattr(getattr(tokenizer, "backend_tokenizer", None), "model", None)
    if type(model).__name__ != "BPE" or getattr(model, "dropout", None):
        return renderer
    scoped = copy(renderer)
    scoped.render_message = _SessionMessages(renderer.render_message)
    return scoped


def release_renderer(renderer):
    render_message = getattr(renderer, "render_message", None)
    if isinstance(render_message, _SessionMessages):
        render_message.clear()
    build = getattr(renderer, "build_generation_prompt", None)
    if isinstance(build, InklingPrompt):
        build.clear()
