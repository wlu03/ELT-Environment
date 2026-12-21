"""Replay ELT-Bench's PostgreSQL scripts, checking all staged inputs and full dumps."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import resource
import statistics
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from seed_services import ROOT, load_task, read_yaml, service
from elt_bench_sources import stage_postgres

# Avoid synchronized sequential scans starting at different offsets in the same table.
DUMP = """\
PGOPTIONS='-c synchronize_seqscans=off' pg_dump -U postgres --restrict-key=fixturecheck "$1" | sha256sum
"""


def read_back(folder, db):
    with service("postgres", folder, original_mount=True) as execute:

        def cpu():
            usage = execute("cat", "/sys/fs/cgroup/cpu.stat")
            return int(usage.splitlines()[0].split()[1]) / 1e6

        baseline = cpu()
        children = resource.getrusage(resource.RUSAGE_CHILDREN)
        start = time.perf_counter()
        log = execute("bash", "-e", "/original/postgres.sh", "/original")
        elapsed = time.perf_counter() - start
        after = resource.getrusage(resource.RUSAGE_CHILDREN)
        metrics = dict(
            wall_s=elapsed,
            docker_client_cpu_s=after.ru_utime
            + after.ru_stime
            - children.ru_utime
            - children.ru_stime,
            container_cpu_s=cpu() - baseline,
        )
        counts = [int(n) for n in re.findall(rb"^COPY ([0-9]+)$", log, re.M)]
        digest = execute("bash", "-eo", "pipefail", "-c", DUMP, "bash", db).split()[0]
        peak = int(execute("cat", "/sys/fs/cgroup/memory.peak"))
        return (counts, digest.decode()), metrics, peak


def check_files(folder, database, files, archive):
    compressed = 0
    size = 0
    digest = hashlib.sha256()
    for file in files:
        source = folder / "data" / database / Path(file).name
        if source.is_file():
            handle = source.open("rb")
        else:
            source = source.with_suffix(".csv.gz")
            handle = gzip.open(source, "rb")
            compressed += 1
        with handle:
            content = hashlib.file_digest(handle, "sha256").hexdigest()
            if handle.tell() != archive.getinfo(file).file_size:
                raise ValueError("PostgreSQL CSV length changed")
        size += source.stat().st_size
        digest.update(json.dumps([file, content]).encode())
    return digest.hexdigest(), compressed, size


def trial(args, run):
    bench = ROOT / "ELT-Bench"
    assets = ROOT / "ELT-Environment/.state/elt-bench-100/assets"
    definitions = read_yaml(bench / "setup/elt_snowflake.yaml")
    roster = sorted(json.loads((bench / "evaluation/table.json").read_bytes()))
    chosen = roster if args.all else sorted(args.task or ["retails", "donor"])
    if set(chosen) - set(roster):
        raise ValueError("unknown task")
    counts = Counter()
    totals = {"original": Counter(), "bulk": Counter()}
    script_hash = hashlib.sha256()
    inputs, outputs = hashlib.sha256(), hashlib.sha256()
    with ZipFile(assets / "data_db.zip") as archive:
        names = {n.casefold(): n for n in archive.namelist()}
        for name in chosen:
            task = load_task(bench, assets, name, definitions, {"elt-api": "localhost"})
            files = [
                names[f"data/{name}/{file}".casefold()]
                for backend, _, file in task.database_files()
                if backend == "postgres"
            ]
            if not files:
                continue
            order = list(totals)
            if (run + counts["tasks"]) % 2:
                order.reverse()
            counts["tasks"] += 1
            counts["tables"] += len(files)
            with tempfile.TemporaryDirectory(dir=args.temp_root) as tmp:
                root = Path(tmp).resolve()
                checks, scripts, databases = set(), {}, set()
                for mode in order:
                    folder = root / mode
                    folder.mkdir()
                    start, cpu = time.perf_counter(), time.process_time()
                    database = stage_postgres(task, archive, names, folder, bulk=mode == "bulk")
                    totals[mode].update(
                        stage_s=time.perf_counter() - start, stage_cpu_s=time.process_time() - cpu
                    )
                    databases.add(database)
                    digest, compressed, size = check_files(folder, database, files, archive)
                    checks.add(digest)
                    scripts[mode] = (folder / "postgres.sh").read_bytes()
                    totals[mode]["staged_bytes"] += size
                    totals[mode]["largest_task_bytes"] = max(
                        totals[mode]["largest_task_bytes"], size
                    )
                    if mode == "bulk":
                        counts["compressed"] += compressed
                        counts["deferred"] += scripts[mode].count(b"pg_get_constraintdef")
                    elif compressed:
                        raise ValueError("original CSVs must be uncompressed")
                if len(checks) != 1 or len(databases) != 1:
                    raise ValueError(f"PostgreSQL inputs differ for {name}")
                inputs.update(json.dumps([name, database, checks.pop()]).encode())
                for label in totals:
                    script_hash.update(hashlib.sha256(scripts[label]).digest())
                if scripts["original"] == scripts["bulk"]:
                    continue
                counts["changed_tasks"] += 1
                counts["changed_task_tables"] += len(files)
                if args.docker:
                    first = None
                    for mode in order:
                        result, metrics, peak = read_back(root / mode, database)
                        if len(result[0]) != len(files):
                            raise ValueError(f"unexpected COPY results for {name}")
                        if first is not None and first != result:
                            raise ValueError(f"row counts or full dump differ for {name}")
                        first = result
                        totals[mode].update(metrics)
                        totals[mode]["container_peak_bytes"] = max(
                            totals[mode]["container_peak_bytes"], peak
                        )
                    outputs.update(json.dumps([name, first]).encode())
                    counts["rows"] += sum(first[0])
                print(
                    run + 1,
                    name,
                    counts["changed_tasks"],
                    "changed tasks checked",
                    file=sys.stderr,
                    flush=True,
                )
    if not counts["changed_tasks"]:
        raise ValueError("no PostgreSQL commands changed")
    return dict(
        benchmark="postgres_bulk",
        docker=args.docker,
        input_sha256=inputs.hexdigest(),
        script_sha256=script_hash.hexdigest(),
        output_sha256=outputs.hexdigest() if args.docker else None,
        **counts,
    ), totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    which = parser.add_mutually_exclusive_group()
    which.add_argument(
        "--all", action="store_true", help="Check every CSV and run every changed script"
    )
    which.add_argument("--task", action="append")
    parser.add_argument(
        "--docker", action="store_true", help="Compare full dumps in fresh networkless containers"
    )
    parser.add_argument("--runs", default=1, type=int)
    parser.add_argument("--temp-root", type=Path)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("expected a positive run count")
    reference = json.loads(args.reference.read_bytes()) if args.reference else None
    rows = []
    for number in range(args.runs):
        identity, metrics = trial(args, number)
        if reference:
            if any(reference[k] != v for k, v in identity.items()):
                raise ValueError("the inputs, scripts, or loaded tables changed")
            for mode, values in metrics.items():
                for key in ("staged_bytes", "largest_task_bytes"):
                    if values[key] != reference[mode][key]:
                        raise ValueError("PostgreSQL staging sizes changed")
        reference = dict(**identity, **metrics)
        rows.append(metrics)
    aggregated = {
        label: {k: statistics.median(r[label][k] for r in rows) for k in values}
        for label, values in rows[0].items()
    }
    print(json.dumps(dict(runs=args.runs, **identity, **aggregated), indent=2))


if __name__ == "__main__":
    main()
