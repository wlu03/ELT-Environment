"""Cold imports with actual task discovery or first prompt rendering, entirely offline."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BUNDLE = (
    ROOT
    / "ELT-taskgen/runs/new50_population_ablation_20261119/tinker_elt_environment_suite/bundle_duckdb"
)


def measure(args):
    if not (args.source / "elt_environment/train.py").is_file():
        raise ValueError("use an ELT-Environment/src directory")
    sys.path.insert(0, str(args.source))
    start, cpu = time.monotonic(), time.process_time()
    if args.work == "roster":
        from elt_environment.train import CLIConfig, agent_config, discover_tasks
        from elt_environment.runner import agent_image

        config = agent_config(CLIConfig())
        result = [
            (t.task_id, t.family, t.destination, agent_image(config, t.destination))
            for t in discover_tasks(args.bundle)
        ]
    else:
        from elt_environment import probe

        model = args.model or probe.DEFAULT_MODEL
        renderer = probe.cached_renderer(model, probe.default_renderer_name(model))
        prompt = renderer.build_generation_prompt([{"role": "user", "content": "Show the tables."}])
        result = prompt.to_ints()
    return dict(
        wall_s=time.monotonic() - start,
        cpu_s=time.process_time() - cpu,
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        * (1 if sys.platform == "darwin" else 1024),
        cases=len(result),
        sha256=hashlib.sha256(json.dumps(result).encode()).hexdigest(),
        trainer_loaded="tinker_cookbook.rl.train" in sys.modules,
    )


def compare(args):
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        TOKENIZERS_PARALLELISM="false",
    )
    sources = {"after": ROOT / "ELT-Environment/src"}
    if args.before:
        sources["before"] = args.before
    trials = {label: [] for label in sources}
    reference = json.loads(args.reference.read_bytes()) if args.reference else None
    expected = (reference["cases"], reference["sha256"]) if reference else None
    for run in range(args.runs):
        for label in list(sources) if run % 2 else list(reversed(sources)):
            cmd = [sys.executable, __file__, *sys.argv[1:], "--source", sources[label]]
            data = json.loads(subprocess.check_output(cmd))
            key = data.pop("cases"), data.pop("sha256")
            if expected is not None and key != expected:
                raise ValueError("task roster or token IDs changed")
            expected = key
            if data["trainer_loaded"] and label == "after":
                raise ValueError("a non-training operation loaded the trainer")
            trials[label].append(data)
    summary = {
        label: {
            key: statistics.median(r[key] for r in rows)
            for key in ("wall_s", "cpu_s", "peak_rss_bytes")
        }
        for label, rows in trials.items()
    }
    return dict(
        benchmark="startup_" + args.work,
        runs=args.runs,
        model=args.model,
        cases=expected[0],
        sha256=expected[1],
        **summary,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", choices=["roster", "prompt"])
    parser.add_argument("--bundle", type=Path, default=BUNDLE)
    parser.add_argument("--before", type=Path, help="earlier ELT-Environment/src tree")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--model")
    parser.add_argument("--source", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("runs must be positive")
    print(json.dumps(measure(args) if args.source else compare(args), indent=2))
