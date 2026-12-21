"""Check staged BSON against the JSON fixtures and optional MongoDB read-back.

The default runs two real collections without a database. --oracle uses
PyMongo only as an independent reference encoder. --docker starts an isolated
writable replica. No application credentials, running clusters or model calls.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import multiprocessing
import resource
import statistics
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager, nullcontext
from pathlib import Path
from zipfile import ZipFile

import pandas  # noqa: F401 - exclude initial library loading from both timers

from seed_services import ROOT, _time_import, import_commands, load_task, read_yaml, service
from elt_bench_sources import stage_mongo


def roster(archive, full):
    bench = ROOT / "ELT-Bench"
    assets = ROOT / "ELT-Environment/.state/elt-bench-100/assets"
    definitions = read_yaml(bench / "setup/elt_snowflake.yaml")
    files = {p.casefold(): p for p in archive.namelist()}
    stress = {("retails", "partsupp"), ("donor", "projects")}
    for name in sorted(json.loads((bench / "evaluation/table.json").read_bytes())):
        if not full and name not in {n for n, _ in stress}:
            continue
        task = load_task(bench, assets, name, definitions, {"elt-api": "localhost"})
        for backend, table, filename in task.database_files():
            if backend == "mongodb" and (full or (name, table) in stress):
                yield name, table, files[f"data/{name}/{filename}".casefold()]


def stage(root, db, member, name, table, binary):
    folder = root / "mongodb"
    start, cpu = time.perf_counter(), time.process_time()
    with db.open(member) as data:
        result = stage_mongo(
            data,
            folder,
            table,
            binary=binary,
            stringify_loyalty=(name, table) == ("card_games", "cards"),
        )
    return result, dict(
        stage_s=time.perf_counter() - start,
        stage_cpu_s=time.process_time() - cpu,
        staged_bytes=result.stat().st_size,
    )


def isolated_stage(root, archive, member, name, table, binary):
    """Measure peak RSS independently for the original and updated writers."""
    with ZipFile(archive) as db:
        path, metrics = stage(root, db, member, name, table, binary)
    scale = 1 if sys.platform == "darwin" else 1024
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale
    return path, metrics, peak


def check_files(plain, compressed, oracle):
    old_hash, new_hash = hashlib.sha256(), hashlib.sha256()
    count = 0
    if compressed.suffix == ".gz" and oracle:
        from bson import encode

        with plain.open("rb") as source, gzip.open(compressed, "rb") as output:
            for line in source:
                old_hash.update(line)
                expected = encode(json.loads(line))
                if output.read(len(expected)) != expected:
                    raise ValueError(f"document {count} differs from PyMongo")
                new_hash.update(expected)
                count += 1
            if output.read(1):
                raise ValueError("trailing data in binary fixture")
    else:
        with plain.open("rb") as source:
            for block in iter(lambda: source.read(1 << 20), b""):
                count += block.count(b"\n")
                old_hash.update(block)
        if compressed.suffix == ".gz":
            with gzip.open(compressed, "rb") as source:
                new_hash = hashlib.file_digest(source, "sha256")
        else:
            with compressed.open("rb") as source:
                new_hash = hashlib.file_digest(source, "sha256")
            if new_hash.digest() != old_hash.digest():
                raise ValueError("JSON fallback changed")
    return count, old_hash.hexdigest(), new_hash.hexdigest()


@contextmanager
def replica(folder):
    with service("mongodb", folder, replica=True) as execute:

        def request(js):
            return execute("mongosh", "--norc", "--quiet", "--eval", js).strip()

        request('rs.initiate({_id:"rs0",members:[{_id:0,host:"127.0.0.1:27017"}]})')
        for _ in range(30):
            if request("db.hello().isWritablePrimary") == b"true":
                break
            time.sleep(0.3)
        else:
            raise RuntimeError("no writable primary")
        yield execute


# Remove only an automatically assigned ObjectId at the beginning of the
# document. Keep all original BSON types and compare duplicate rows too.
EXPORT = r"""
mongoexport --db=bench --collection="$1" --jsonFormat=canonical --quiet |
    LC_ALL=C sed -E 's/^\{"_id":\{"\$oid":"[[:xdigit:]]{24}"\},?/{/' |
    LC_ALL=C sort -S 32M | sha256sum
"""


def read_back(root, table, path, expected_count, execute):
    entry = {"backend": "mongodb", "rendered_file": str(path.relative_to(root))}
    manifest = {"database": "bench", "tables": {table: entry}}
    reset, command = import_commands(root, manifest)
    execute(*reset[1:])
    metrics = _time_import(execute, [command], path.parent, True)
    state = execute(
        "mongosh",
        "--norc",
        "--quiet",
        "--eval",
        'const d=db.getSiblingDB("bench"); print(JSON.stringify(d.getCollectionNames().map(n=>[n,d.getCollection(n).countDocuments({})])))',
    )
    if json.loads(state) != [[table, expected_count]]:
        raise ValueError("collection or document count changed")
    digest = execute("bash", "-eo", "pipefail", "-c", EXPORT, "bash", table).split()[0].decode()
    return digest, metrics


def trial(args, run):
    counts = Counter()
    totals = {"jsonl": Counter(), "bson": Counter()}
    inputs, documents = hashlib.sha256(), hashlib.sha256()
    database = ROOT / "ELT-Environment/.state/elt-bench-100/assets/data_db.zip"
    with tempfile.TemporaryDirectory() as tmp, ZipFile(database) as archive:
        root = Path(tmp).resolve()
        folder = root / "mongodb"
        folder.mkdir()
        with replica(folder) if args.docker else nullcontext() as execute:
            for name, table, member in roster(archive, args.all):
                order = list(totals)
                if (counts["collections"] + run) % 2:
                    order.reverse()
                paths = {}
                for label in order:
                    source = (member, name, table, label == "bson")
                    if args.all:
                        target, metrics = stage(root, archive, *source)
                    else:
                        with ProcessPoolExecutor(
                            max_workers=1, mp_context=multiprocessing.get_context("spawn")
                        ) as worker:
                            target, metrics, peak = worker.submit(
                                isolated_stage, root, database, *source
                            ).result()
                        totals[label]["peak_rss_bytes"] = max(totals[label]["peak_rss_bytes"], peak)
                    if label == "jsonl":
                        target = target.rename(target.with_suffix(".original"))
                    if label == "bson" and target.suffix == ".jsonl":
                        # Keep an independent copy for the fallback check.
                        target = target.rename(target.with_suffix(".fallback"))
                    paths[label] = target
                    totals[label].update(metrics)
                paths["jsonl"] = paths["jsonl"].rename(folder / f"{table}.jsonl")
                n, old, new = check_files(paths["jsonl"], paths["bson"], args.oracle)
                inputs.update(json.dumps([name, table, n, old, new]).encode())
                counts["collections"] += 1
                counts["documents"] += n
                counts["binary_collections"] += int(paths["bson"].suffix == ".gz")
                if execute:
                    hashes = set()
                    for label in order:
                        path = paths[label]
                        if path.suffix == ".fallback":
                            path = paths["jsonl"]
                        digest, metrics = read_back(root, table, path, n, execute)
                        hashes.add(digest)
                        totals[label].update(metrics)
                    if len(hashes) != 1:
                        raise ValueError(
                            f"collection {counts['collections']} canonical exports differ"
                        )
                    documents.update(json.dumps([name, table, n, digest]).encode())
                for path in paths.values():
                    path.unlink()
                if not args.all or counts["collections"] % 10 == 0:
                    print(
                        run + 1,
                        counts["collections"],
                        "collections",
                        counts["documents"],
                        "documents",
                        file=sys.stderr,
                        flush=True,
                    )
    if not counts["binary_collections"]:
        raise ValueError("no binary fixtures")
    return dict(
        benchmark="mongodb_binary",
        docker=args.docker,
        input_sha256=inputs.hexdigest(),
        output_sha256=documents.hexdigest() if args.docker else None,
        **counts,
    ), totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="Every source collection")
    parser.add_argument("--docker", action="store_true", help="Also compare canonical exports")
    parser.add_argument(
        "--oracle", action="store_true", help="Check every BSON record with PyMongo"
    )
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("runs must be positive")
    reference = json.loads(args.reference.read_bytes()) if args.reference else None
    results = []
    for run in range(args.runs):
        report, totals = trial(args, run)
        if reference and any(reference[k] != v for k, v in report.items()):
            raise ValueError("fixture contents or workload changed")
        for label, metrics in totals.items():
            if reference and metrics["staged_bytes"] != reference[label]["staged_bytes"]:
                raise ValueError("staged bytes changed")
        reference = dict(**report, **totals)
        results.append(totals)
    summary = {
        label: {k: statistics.median(r[label][k] for r in results) for k in metrics}
        for label, metrics in results[0].items()
    }
    print(json.dumps(dict(runs=args.runs, oracle=args.oracle, **report, **summary), indent=2))


if __name__ == "__main__":
    main()
