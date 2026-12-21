"""Measure repeated staging of the real MongoDB inputs without a database."""

import argparse
import hashlib
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path
from zipfile import ZipFile

from mongo_binary import ROOT, roster
from elt_bench_sources import stage_mongo_member


def trial(archive, root, sources, cache):
    content = hashlib.sha256()
    wall = cpu = size = 0
    for name, table, member in sources:
        start, start_cpu = time.perf_counter(), time.process_time()
        output = stage_mongo_member(
            archive,
            member,
            root,
            table,
            stringify_loyalty=(name, table) == ("card_games", "cards"),
            cache=cache,
        )
        wall += time.perf_counter() - start
        cpu += time.process_time() - start_cpu
        if output.suffix != ".gz":
            raise ValueError("expected binary fixture")
        size += output.stat().st_size
        with output.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256")
        content.update(json.dumps([name, table, member, digest.hexdigest()]).encode())
        output.unlink()
    return dict(wall_s=wall, cpu_s=cpu), (content.hexdigest(), size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("runs must be positive")
    database = ROOT / "ELT-Environment/.state/elt-bench-100/assets/data_db.zip"
    expected = None
    seen = set()
    measurements = {key: [] for key in ("direct", "cold", "warm")}
    with ZipFile(database) as archive:
        sources = list(roster(archive, args.all))
        if not sources:
            raise ValueError("no MongoDB sources")
        for run in range(args.runs):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                cache = root / "cache"
                for label in ("cold", "warm", "direct") if run % 2 else ("direct", "cold", "warm"):
                    times, output = trial(
                        archive, root / "staging", sources, None if label == "direct" else cache
                    )
                    if expected and output != expected:
                        raise ValueError("cached contents changed")
                    expected = output
                    measurements[label].append(times)
                    if label != "direct":
                        seen.add(sum(p.stat().st_size for p in cache.iterdir()))
                    print(run + 1, label, round(times["wall_s"], 3), flush=True, file=sys.stderr)
    if len(seen) != 1:
        raise ValueError("cache size changed")
    summary = dict(
        benchmark="mongo_cache",
        collections=len(sources),
        sha256=expected[0],
        staged_bytes=expected[1],
        cache_bytes=seen.pop(),
    )
    if args.reference:
        saved = json.loads(args.reference.read_bytes())
        if any(saved[k] != v for k, v in summary.items()):
            raise ValueError("cache workload or content changed")
    for name, rows in measurements.items():
        summary[name] = {key: statistics.median(r[key] for r in rows) for key in rows[0]}
    print(json.dumps(dict(runs=args.runs, **summary), indent=2))


if __name__ == "__main__":
    main()
