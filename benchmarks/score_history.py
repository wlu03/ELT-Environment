"""Audit attribution fields in historical one-task summaries without reusing scores."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from elt_environment.agent_startup import MODELS, check_completion

if __package__:
    from .workload import through_time
else:
    from workload import through_time


def audit(root, through):
    counts = Counter()
    by_model = Counter()
    # Local pilots and suites use one to three directories above the model.
    # Keep the scan bounded and skip shortcuts to another run.
    for depth in (1, 2, 3):
        for path in root.glob("*/" * depth + "*/*/summary.json"):
            label = path.parent.parent.name
            if label not in MODELS:
                continue
            if any(p.is_symlink() for p in (path, *path.parents[: depth + 2])):
                continue
            if not path.is_file() or path.stat().st_mtime > through.timestamp():
                continue
            counts["summaries"] += 1
            result = json.loads(path.read_bytes())
            if result.get("groups_discarded"):
                counts["unscored"] += 1
            elif "per_task" not in result:
                counts["missing_per_task"] += 1
            else:
                try:
                    check_completion(path, result)
                except ValueError:
                    counts["inconsistent"] += 1
                else:
                    counts["consistent"] += 1
                    by_model[label] += 1
    return {"through_utc": through.isoformat(), **counts, "consistent_by_model": dict(by_model)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1] / ".state")
    parser.add_argument("--through", type=through_time, required=True)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    result = audit(args.root, args.through)
    if not result.get("summaries"):
        parser.error("no summaries under known model directories")
    if args.reference and result != json.loads(args.reference.read_bytes()):
        parser.error("historical attribution counts changed")
    print(json.dumps(result, indent=2, sort_keys=True))
