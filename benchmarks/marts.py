"""Replay the Stage 2 CSV comparison on actual reference tables, without a warehouse."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import resource
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def evaluator_at(path):
    spec = importlib.util.spec_from_file_location("stage2", path / "eva_stage2.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def compare(module, gold, candidate, keys):
    if hasattr(module, "compare_frames"):
        return module.compare_frames(gold, candidate, keys)
    return module.check_corretness(
        module.sort_by_keys(gold, keys), module.sort_by_keys(candidate, keys)
    )


def run(path, module, keys, scenario, exported=None):
    # Independent CSV parses mirror the actual grader. Permute candidate rows
    # before timing the sort. Include both read times in the overall cost.
    wall, cpu = time.perf_counter(), time.process_time()
    read_csv = getattr(module, "read_table_csv", None)
    other = path
    if exported is not None:
        other = exported[path]
        read_csv = getattr(module, "read_comparison_csv", read_csv)
    gold = read_csv(path) if read_csv else pd.read_csv(path, dtype=str)
    candidate = read_csv(other) if read_csv else pd.read_csv(other, dtype=str)
    read = time.perf_counter() - wall
    if scenario == "shuffled":
        candidate = candidate.sample(frac=1, random_state=42, ignore_index=True)
    elif scenario == "short":
        candidate = candidate.iloc[:-1]
    elif scenario == "mutated" and len(candidate):
        candidate.iat[0, -1] = "changed value"
        candidate = candidate.iloc[::-1].reset_index(drop=True)
    started = time.perf_counter()
    result = compare(module, gold, candidate, keys)
    elapsed = time.perf_counter()
    metrics = {
        "table": f"{path.parent.name}/{path.stem}",
        "rows": len(gold),
        "scenario": scenario,
        "result": result,
        "wall_s": elapsed - wall,
        "cpu_s": time.process_time() - cpu,
        "read_s": read,
        "compare_s": elapsed - started,
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        * (1 if sys.platform == "darwin" else 1024),
    }
    if exported is not None:
        for field, source in (("gold", path), ("candidate", other)):
            with source.open("rb") as stream:
                metrics[field + "_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, default=ROOT / "ELT-Bench/evaluation")
    parser.add_argument(
        "--gold",
        type=Path,
        default=ROOT / "ELT-Environment/.state/elt-bench-100/assets/gt_snowflake",
    )
    parser.add_argument("--task", action="append", help="Only these tasks (repeatable)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--duckdb-export",
        metavar="IMAGE",
        dest="image",
        help="Grade the offline warehouse exports using a resident Docker image",
    )
    mode.add_argument(
        "--scenario", action="append", choices=["shuffled", "short", "mutated", "original"]
    )
    args = parser.parse_args()
    module = evaluator_at(args.evaluation)
    keys = module.load_sort_keys(str(args.evaluation / "sort_key.json"))
    paths = [p for p in args.gold.glob("*/*.csv") if not args.task or p.parent.name in args.task]
    if not paths:
        parser.error("no matching gold tables")
    candidates = nullcontext()
    scenarios = args.scenario or ["shuffled"]
    if args.image:
        from exports import warehouse_exports

        candidates = warehouse_exports(args)
        scenarios = ["export"]
    with candidates as exported:
        for path in sorted(paths):
            for scenario in scenarios:
                sort_keys = keys.get(path.parent.name, {}).get(path.stem, [])
                result = run(path, module, sort_keys, scenario, exported)
                print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
