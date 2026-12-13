"""Summarize completed local harness attempts without reading prompts or responses."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

RUNS = Path(__file__).resolve().parents[1] / "results/harness-tax/runs"


def distribution(values):
    # The nearest-rank p90 is an observed value even on short runs.
    values = sorted(values)
    return {
        "observed": len(values),
        "total": sum(values) if values else None,
        "median": median(values) if values else None,
        "p90": values[math.ceil(0.9 * len(values)) - 1] if values else None,
    }


def through_time(value):
    cutoff = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if cutoff.utcoffset() is None:
        raise ValueError("include a UTC offset for --through")
    return cutoff.astimezone(timezone.utc)


def summarize(root, through):
    counters = ("elapsed_seconds", "model_calls", "input_tokens", "output_tokens")
    series = {key: [] for key in counters}
    participants = defaultdict(set)
    requests = Counter()
    seen = set()
    gateway_count = scored = 0
    for file in sorted(root.glob("*/attempts.csv")):
        directory = file.parent.resolve()
        with file.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                # Only the receipt and aggregate gateway counts under the same
                # run are in scope. Never follow a CSV path into another run.
                if not row["artifact_directory"]:
                    raise ValueError("attempt without artifact directory")
                folder = directory / row["artifact_directory"]
                receipt = (folder / "receipt.json").resolve()
                gateway = (folder / "gateway_requests.json").resolve()
                if not all(p.is_relative_to(directory) for p in (receipt, gateway)):
                    raise ValueError("attempt files outside their run directory")
                timing = json.loads(receipt.read_bytes())
                finished = timing["time_started"] + timing["wall_seconds"]
                if not math.isfinite(finished):
                    raise ValueError("invalid completion time")
                if finished > through.timestamp():
                    continue
                key = tuple(row[k] for k in ("harness", "task", "dispatch", "attempt"))
                if key in seen:
                    raise ValueError("duplicate attempt")
                seen.add(key)
                if row["status"] != "scored":
                    continue
                if not timing["scored"] or timing["wall_seconds"] != float(row["elapsed_seconds"]):
                    raise ValueError("attempt outcome or timing differs from its receipt")
                scored += 1
                participants[row["task"]].add(row["harness"])
                for name in counters:
                    if row[name] != "":
                        value = (float if name == "elapsed_seconds" else int)(row[name])
                        if not math.isfinite(value) or value < 0:
                            raise ValueError(f"invalid {name}")
                        series[name].append(value)
                if gateway.is_file():
                    counts = json.loads(gateway.read_bytes())
                    if not all(type(n) is int and n >= 0 for n in counts.values()):
                        raise ValueError("invalid gateway counts")
                    requests.update(counts)
                    gateway_count += 1
    if not scored:
        raise ValueError("no scored attempts in this window")
    harnesses = set().union(*participants.values())
    return {
        "through_utc": through.isoformat(),
        "scored": scored,
        "other_attempts": len(seen) - scored,
        "harnesses": len(harnesses),
        "tasks": len(participants),
        "tasks_with_every_harness": sum(group == harnesses for group in participants.values()),
        **{key: distribution(values) for key, values in series.items()},
        "gateway": {
            "observed": gateway_count,
            "requests": sum(requests.values()),
            "get_jobs_200": requests["GET jobs 200"],
            "post_jobs_200": requests["POST jobs 200"],
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=RUNS)
    parser.add_argument("--through", type=through_time, help="Inclusive ISO 8601 completion cutoff")
    args = parser.parse_args()
    result = summarize(args.runs, args.through or datetime.now(timezone.utc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
