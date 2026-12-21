"""Replay local trajectory serialization with exact JSON round-trip checks."""

import argparse
import gzip
import json
import tempfile
import time
from pathlib import Path

from elt_environment.trajectory import read_trajectory, write_trajectory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, help="Completed probe output tree")
    parser.add_argument("--limit", type=int, default=200)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("limit must be positive")
    paths = sorted(
        (p for p in args.runs.rglob("trajectory_*.json*") if p.name.endswith((".json", ".json.gz"))),
        key=lambda p: (p.stat().st_mtime_ns, p),
    )
    if not paths:
        parser.error("no trajectories found")
    results = {}
    with tempfile.TemporaryDirectory() as temp:
        for source in paths[: args.limit]:
            turns = read_trajectory(source)
            for mode in ("original", "compact", "gzip"):
                path = Path(temp) / (mode + (".json.gz" if mode == "gzip" else ".json"))
                start, cpu = time.perf_counter(), time.process_time()
                if mode == "original":
                    path.write_text(json.dumps(turns, indent=2))
                else:
                    write_trajectory(path, iter(turns))
                elapsed, used = time.perf_counter() - start, time.process_time() - cpu
                result = results.setdefault(mode, dict(count=0, wall_s=0, cpu_s=0, bytes=0))
                result["wall_s"] += elapsed
                result["cpu_s"] += used
                result["count"] += 1
                result["bytes"] += path.stat().st_size
                data = path.read_bytes()
                if json.loads(gzip.decompress(data) if mode == "gzip" else data) != turns:
                    raise ValueError(f"trajectory differs in {mode} mode")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
