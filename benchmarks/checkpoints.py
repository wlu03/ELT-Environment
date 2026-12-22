"""Rebuild the per-step SWE-agent checkpoints of completed local runs, offline."""

import argparse
import copy
import gc
import hashlib
import importlib.util
import json
import resource
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from pydantic_core import to_json

ROOT = Path(__file__).resolve().parents[1]
WRITER = ROOT / "agents/swe-agent/sweagent/agent/checkpoint.py"


def original(path, data):
    attempt = copy.deepcopy({key: data[key] for key in ("trajectory", "history", "info")})
    attempt["replay_config"] = data["replay_config"]
    attempt["environment"] = data["environment"]
    return path.write_text(json.dumps(attempt, indent=2))


def checkpoints(episode):
    # LastNObservations reuses the exact history objects for unmodified
    # messages and creates fresh copies when it elides old output.
    shared = {}
    for message in episode["history"]:
        shared[to_json(message)] = message
    for number, step in enumerate(episode["trajectory"], 1):
        messages = step["messages"]
        step["messages"] = [shared.get(to_json(m), m) for m in messages]
        length = len(episode["history"]) if number == len(episode["trajectory"]) else len(messages)
        yield dict(
            episode, trajectory=episode["trajectory"][:number], history=episode["history"][:length]
        )


def read_back(path):
    """Keep the large validation allocations out of the agent's peak RSS."""
    decoded = json.loads(path.read_bytes())
    return hashlib.sha256(to_json(decoded, inf_nan_mode="constants")).digest()


def histories(args):
    if args.eval_runs:
        sys.path.insert(0, str(ROOT.parent / "ELT-Eval/benchmarks"))
        from eval_usage import cutoff, logs, mini_trajectory

        through = cutoff(args.through) if args.through else None
        return [
            trace
            for log, manifest in logs(args.eval_runs, through)
            if (trace := mini_trajectory(log, manifest))
        ]
    return sorted(args.attempts.glob("*/*/*/*.traj"), key=lambda p: (p.stat().st_mtime_ns, p))


def measure(args, verifier):
    if args.before:
        publish = original
    else:
        spec = importlib.util.spec_from_file_location("checkpoint", args.writer)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        publish = module.publish

    paths = histories(args)
    if args.limit < 1 or len(paths) < args.limit:
        raise ValueError("insufficient history for requested limit")
    wall = cpu = 0.0
    count = written = cumulative = retained = 0
    proof = hashlib.sha256()
    for index, path in enumerate(paths[: args.limit], 1):
        gc.collect()
        episode = json.loads(path.read_bytes())
        if not episode["trajectory"]:
            raise ValueError("empty trajectory")
        with tempfile.TemporaryDirectory(dir=args.temp_root) as directory:
            target = Path(directory) / "test.traj"
            for data in checkpoints(episode):
                start, start_cpu = time.perf_counter(), time.process_time()
                written += publish(target, data)
                cpu += time.process_time() - start_cpu
                wall += time.perf_counter() - start
                count += 1
                cumulative += target.stat().st_size
                # Block until verification finishes before publishing the next step.
                proof.update(verifier.submit(read_back, target).result())
            retained += target.stat().st_size
        del data, episode
        if index % 25 == 0:
            print(index, "histories", count, "checkpoints", file=sys.stderr, flush=True)
    return dict(
        histories=args.limit,
        checkpoints=count,
        sha256=proof.hexdigest(),
        wall_s=wall,
        cpu_s=cpu,
        written_bytes=written,
        checkpoint_bytes=cumulative,
        retained_bytes=retained,
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        * (1 if sys.platform == "darwin" else 1024),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--attempts", type=Path, default=ROOT / ".state/agent-attempts")
    sources.add_argument("--eval-runs", type=Path, help="Replay local ELT-Eval SWE Mini runs")
    parser.add_argument("--through", help="Latest model log timestamp to include for Eval")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--temp-root", type=Path)
    parser.add_argument("--writer", type=Path, default=WRITER)
    parser.add_argument("--before", action="store_true")
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    if args.through and not args.eval_runs:
        parser.error("--through requires --eval-runs")
    with ProcessPoolExecutor(max_workers=1) as verifier:
        result = measure(args, verifier)
    if args.reference:
        expected = json.loads(args.reference.read_bytes())
        expected = expected.get("after", expected)
        for field in ("histories", "checkpoints", "sha256"):
            if result[field] != expected[field]:
                parser.error(f"{field} does not match reference")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
