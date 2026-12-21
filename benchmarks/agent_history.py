"""Count startup gaps and SWE timeouts locally. Emit no task or transcript text."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

if __package__:
    from .workload import distribution, through_time
else:
    from workload import distribution, through_time

ROOT = Path(__file__).resolve().parents[1] / ".state/agent-attempts"
CANCELLED = re.compile(r"was cancelled because it took more than \d+ seconds")
CATEGORIES = [
    (key, re.compile(pattern))
    for key, pattern in (
        ("apply", r"terraform\s+(?:-\S+\s+)?apply"),
        ("plan", r"terraform\s+(?:-\S+\s+)?plan"),
        ("init", r"terraform\s+(?:-\S+\s+)?init"),
        ("dbt", r"dbt\s+(?:build|run|test)"),
        ("status", r"check_job_status"),
        ("wait", r"wait_for_job"),
        ("sleep", r"\bsleep\b"),
        ("jobs", r"/jobs"),
    )
]


def summarize(root, through):
    """Approximate action type by first matching substring, never execute a command."""
    totals = Counter()
    actions = Counter()
    timeouts = Counter()
    durations = defaultdict(list)
    tasks = set()
    for attempt in root.glob("agent-*"):
        if attempt.is_symlink() or not attempt.is_dir():
            continue
        if not (attempt / "inputs").is_symlink():
            for settings in attempt.glob("inputs/*/config.yaml"):
                if settings.is_symlink() or settings.parent.is_symlink() or not settings.is_file():
                    continue
                if settings.stat().st_mtime > through.timestamp():
                    continue
                docs = settings.parent / "documentation"
                if docs.is_symlink():
                    continue
                tasks.add(settings.parent.name)
                totals["workspaces"] += 1
                if not (docs / "destination_duckdb.md").is_file():
                    totals["missing_destination"] += 1
                if (docs / "destination_redshift.md").is_file() or (
                    docs / "destination_databricks.md"
                ).is_file():
                    totals["cloud_references"] += 1
        if (attempt / "swe-results").is_symlink():
            continue
        for path in attempt.glob("swe-results/*/*.traj"):
            if path.is_symlink() or path.parent.is_symlink() or not path.is_file():
                continue
            stat = path.stat()
            if stat.st_mtime > through.timestamp():
                continue
            if stat.st_size > 128 << 20:
                totals["skipped"] += 1
                continue
            try:
                steps = json.loads(path.read_bytes())["trajectory"]
            except (KeyError, TypeError, ValueError):
                totals["skipped"] += 1
                continue
            if (
                not steps
                or not isinstance(steps, list)
                or not all(isinstance(s, dict) for s in steps)
            ):
                totals["skipped"] += 1
                continue
            totals["histories"] += 1
            totals["turns"] += len(steps)
            cancelled = False
            for step in steps:
                action = str(step.get("action", ""))
                kind = next((k for k, pattern in CATEGORIES if pattern.search(action)), "other")
                actions[kind] += 1
                seconds = step.get("execution_time")
                if isinstance(seconds, (int, float)) and 0 <= seconds < float("inf"):
                    durations[kind].append(seconds)
                if CANCELLED.search(str(step.get("observation", ""))):
                    cancelled = True
                    timeouts[kind] += 1
            totals["histories_with_timeout"] += int(cancelled)
    return {
        "through_utc": through.isoformat(),
        "tasks": len(tasks),
        "timeouts": sum(timeouts.values()),
        **totals,
        "by_action": {
            key: {
                "count": actions[key],
                "timeout": timeouts[key],
                "seconds": {
                    k: round(v, 3) if isinstance(v, float) else v
                    for k, v in distribution(durations[key]).items()
                },
            }
            for key in sorted(actions)
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--through", type=through_time, default=datetime.now(timezone.utc))
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    if not args.root.is_dir():
        parser.error("provide an existing attempt directory")
    result = summarize(args.root, args.through)
    if args.reference and result != json.loads(args.reference.read_bytes()):
        parser.error("aggregate workload changed")
    print(json.dumps(result, sort_keys=True, indent=2))
