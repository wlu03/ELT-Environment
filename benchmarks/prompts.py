"""Replay recorded SWE-agent chat prefixes locally and compare complete token streams.

Uses the cached default tokenizer. No model calls, decoding, or network access.
Transcript contents and per-episode identities never appear in the result.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import resource
import statistics
import struct
import subprocess
import sys
import time
import tracemalloc
from array import array
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_messages(path):
    history = json.loads(path.read_bytes())["history"]
    for item in history:
        message = {k: item[k] for k in ("role", "content", "tool_calls", "name") if k in item}
        if item.get("tool_call_ids"):
            (message["tool_call_id"],) = item["tool_call_ids"]
        yield message


def run(args):
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        TOKENIZERS_PARALLELISM="false",
    )
    from elt_environment.env import cached_renderer
    from elt_environment.prompt_cache import release_renderer, session_renderer
    from elt_environment.protocol import parse_request
    from elt_environment.train import DEFAULT_MODEL, default_renderer_name

    model = args.model or DEFAULT_MODEL
    shared = cached_renderer(model, default_renderer_name(model))
    shared.build_generation_prompt([{"role": "user", "content": "warmup"}])
    paths = sorted(args.attempts.glob("*/*/*/*.traj"), key=lambda p: (p.stat().st_mtime_ns, p))
    if len(paths) < args.limit:
        raise ValueError("not enough recorded histories")
    digest = hashlib.sha256()
    wall_s = cpu_s = 0.0
    tokens = prompts = 0
    retained = 0
    for path in paths[: args.limit]:
        history = list(load_messages(path))
        if args.trace_heap:
            gc.collect()
            tracemalloc.start(1)
        observations = []
        renderer = shared if args.step == "original" else session_renderer(shared)
        if args.step == "cached" and renderer is shared:
            raise ValueError("the selected renderer has no session optimization")
        gc.collect()
        try:
            for index, item in enumerate(history):
                if item["role"] != "assistant":
                    continue
                # Recreate every complete text/tool history preceding an action.
                # The log lacks the provider's tool schema, so omit it on both sides.
                # Each HTTP request arrives in a new buffer. Avoid giving an
                # implementation free Python string identity across turns.
                body = json.loads(json.dumps({"messages": history[:index]}, ensure_ascii=False))
                request = parse_request("chat", body)
                start, cpu = time.perf_counter(), time.process_time()
                observation = request.render(renderer)
                cpu_s += time.process_time() - cpu
                wall_s += time.perf_counter() - start
                observations.append(observation)
                prompts += 1
                tokens += observation.length
                digest.update(struct.pack("<I", len(observation.chunks)))
                for chunk in observation.chunks:
                    data = array("I", chunk.tokens)
                    if sys.byteorder != "little":
                        data.byteswap()
                    digest.update(struct.pack("<I", len(data)))
                    digest.update(data)
                del observation, request, data, body, chunk
            if args.trace_heap:
                gc.collect()
                retained = max(retained, tracemalloc.get_traced_memory()[0])
        finally:
            if args.trace_heap:
                tracemalloc.stop()
            release_renderer(renderer)
        observations.clear()
    if not tokens:
        raise ValueError("no assistant turns found")
    result = dict(
        histories=args.limit, tokens=tokens, prompts=prompts, sha256=digest.hexdigest(), model=model
    )
    if args.trace_heap:
        # Tracing itself can be expensive, so never mix these numbers with the timings.
        return dict(result, retained_python_bytes=retained)
    return dict(
        **result,
        wall_s=wall_s,
        cpu_s=cpu_s,
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        * (1 if sys.platform == "darwin" else 1024),
    )


def paired(args):
    runs = {"original": [], "cached": []}
    identity = None
    for index in range(args.runs):
        for mode in list(runs) if index % 2 == 0 else reversed(runs):
            command = [sys.executable, __file__, *sys.argv[1:], "--step", mode]
            row = json.loads(subprocess.check_output(command))
            current = {k: row.pop(k) for k in ("histories", "prompts", "tokens", "sha256", "model")}
            if identity is not None and current != identity:
                raise ValueError("prompt tokens, chunk boundaries or roster changed")
            identity = current
            runs[mode].append(row)
    metrics = {}
    for field in runs["original"][0]:
        before, after = (statistics.median(r[field] for r in rows) for rows in runs.values())
        metrics[field] = dict(
            before=before,
            after=after,
            factor=before / after,
            reduction_pct=100 * (1 - after / before),
        )
    if args.reference:
        expected = json.loads(args.reference.read_text())
        for field, value in identity.items():
            if expected[field] != value:
                raise ValueError(f"{field} differs from the saved prompt replay")
    if (
        args.max_ratio is not None
        and metrics["wall_s"]["after"] > args.max_ratio * metrics["wall_s"]["before"]
    ):
        raise ValueError("rendering time exceeded the allowed ratio")
    return dict(benchmark="prompt_rendering", **identity, metrics=metrics, runs=runs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempts", type=Path, default=ROOT / ".state/agent-attempts")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--model")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--reference", type=Path, help="Verify the saved prompt and token digest")
    parser.add_argument("--max-ratio", type=float)
    parser.add_argument(
        "--trace-heap",
        action="store_true",
        help="Measure retained Python allocations separately from the timing run",
    )
    parser.add_argument("--step", choices=("original", "cached"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.trace_heap and args.max_ratio is not None:
        parser.error("--max-ratio is only for timing runs")
    if args.max_ratio is not None and not 0 < args.max_ratio < float("inf"):
        parser.error("--max-ratio must be finite and positive")
    if args.runs < 1 or args.limit < 1:
        parser.error("runs and limit must be positive")
    print(json.dumps(run(args) if args.step else paired(args), indent=2))
