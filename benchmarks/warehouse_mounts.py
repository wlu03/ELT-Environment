"""Check that fast Docker replays always read the just-loaded DuckDB value."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
from statistics import median
import subprocess
import tempfile
import time

import duckdb

from elt_environment.duckdb_grader import fresh_storage, offline_warehouse, warehouse_rows


def probe(reads: int, *, reused_path: bool = False) -> dict:
    """Only synthetic input is permitted, including when reproducing the old behavior."""
    errors = {"missing": 0, "stale": 0}
    times = []
    mounts = set()
    with tempfile.TemporaryDirectory(prefix="elt-rotation-") as tmp:
        storage = Path(tmp).resolve() / "warehouse"
        storage.mkdir()
        for expected in range(reads):
            with fresh_storage(storage):
                with duckdb.connect(str(storage / "warehouse.duckdb")) as con:
                    con.execute("create table marker as select ? as n", [expected])
                start = time.monotonic()
                scope = nullcontext(storage) if reused_path else offline_warehouse(storage)
                with scope as path:
                    if not reused_path and (path in mounts or path == storage):
                        raise AssertionError("Reused a Docker mount for different populations")
                    mounts.add(path)
                    try:
                        result = warehouse_rows(path, "main", [], ["marker"])
                    except subprocess.CalledProcessError as exc:
                        if "database does not exist" not in (exc.stderr or ""):
                            raise
                        errors["missing"] += 1
                    else:
                        if result != {"marker": [["n"], [[expected]]]}:
                            errors["stale"] += 1
                times.append(time.monotonic() - start)
    return {
        "mode": "reused" if reused_path else "isolated",
        "reads": reads,
        "correct": reads - sum(errors.values()),
        **errors,
        "median_read_s": median(times),
        "total_read_s": sum(times),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reads", type=int, default=12)
    parser.add_argument(
        "--compare", action="store_true", help="Also run a synthetic reused-path control"
    )
    args = parser.parse_args()
    if args.reads < 2:
        parser.error("Use at least two reads to check rotation")
    report = {}
    if args.compare:
        report["before"] = probe(args.reads, reused_path=True)
    result = probe(args.reads)
    report["after"] = result
    print(json.dumps(report, indent=2))
    if result["correct"] != args.reads:
        raise SystemExit("The Docker reader did not see the current warehouse on every read")


if __name__ == "__main__":
    main()
