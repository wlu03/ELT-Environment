"""Run the actual mart exporter and its whole-frame baseline in offline containers."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from statistics import median

from elt_environment.elt_bench_grader import EXPORT_MARTS, mart_queries

ROOT = Path(__file__).resolve().parents[1]

# Build a disposable warehouse, with one schema per task to avoid name collisions.
# The inferred types approximate dbt output. They are not live warehouse schemas.
PREPARE = r"""
import duckdb
import json
from pathlib import Path

root = Path('/duckdb')
cases = json.loads((root / 'queries.json').read_text())
config = {'threads': 1, 'memory_limit': '768MB', 'temp_directory': '/duckdb/.spill'}
rows = 0

def quoted(name):
    return '"' + name.replace('"', '""') + '"'

with duckdb.connect(str(root / 'warehouse.duckdb'), config=config) as db:
    for path, task, table, query in cases:
        name = quoted(task) + '.' + quoted(table)
        db.execute(f'CREATE SCHEMA IF NOT EXISTS {quoted(task)}')
        load = (f"CREATE TABLE {name} AS SELECT * FROM "
                "read_csv(?, header=true, delim=',', max_line_size=32000000, ")
        source = str(Path('/gold') / path)
        try:
            db.execute(load + 'sample_size=-1)', [source])
        except duckdb.Error:
            db.execute(load + 'all_varchar=true)', [source])
        rows += db.execute(f'SELECT count(*) FROM {name}').fetchone()[0]
print(json.dumps({'rows': rows, 'duckdb': duckdb.__version__}))
"""

BASELINE = """
import json
from pathlib import Path
import sys
import duckdb

with duckdb.connect('/duckdb/warehouse.duckdb', read_only=True, config={
    'enable_external_access': 'false', 'threads': '1', 'memory_limit': '768MB',
    'temp_directory': '/results/.spill',
}) as database:
    for index, sql in enumerate(json.loads(sys.argv[1])):
        try:
            results = database.execute(sql).fetchdf()
        except (duckdb.CatalogException, duckdb.BinderException, duckdb.ConversionException) as error:
            print(f'Mart {index} could not be read: {type(error).__name__}', file=sys.stderr)
            continue
        results.to_csv(Path('/results') / f'{index}.csv', index=False)
"""

EDGES = [
    "SELECT 1::BIGINT a, 'z' b WHERE false",
    "SELECT * FROM missing",
    "SELECT id, (case when id=66302 then 'bad' else '7' end)::BIGINT AS z FROM range(100000) t(id)",
    "SELECT i::INT z, CAST(i as VARCHAR) s, i=i b, case when i=32769 then NULL else i end as j, "
    "CASE WHEN i=32768 THEN -0.0::DOUBLE WHEN i=1 THEN 'NaN'::DOUBLE WHEN i=4 THEN 'inf'::DOUBLE "
    "ELSE i*0.3::DOUBLE END f from range(70000)t(i)",
    "SELECT 1 AS ix,2 AS ix,3 AS ix_1",
    "SELECT i, CAST('2026-08-20' AS TIMESTAMP) + i * INTERVAL '24 hours' + "
    "(CASE WHEN i=33000 THEN 1 ELSE 0 END) * INTERVAL '1 second' AS d FROM range(67000)t(i)",
    "SELECT CAST(i AS DECIMAL(38,9)) d, 1.1::FLOAT AS x, i, 'ab'::BLOB AS y FROM range(32769)t(i)",
    """SELECT i,'  foo, "bar" '||chr(10)||'🧭' a, ' x'||chr(13)||'y' b FROM range(12) t(i)""",
]

START = """
import json, resource, time
wall, cpu = time.perf_counter(), time.process_time()
"""
END = """
print(json.dumps({
    'wall_s': time.perf_counter() - wall,
    'cpu_s': time.process_time() - cpu,
    'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
}))
"""


def container(image, mounts, code, *arguments):
    command = [
        "docker",
        "run",
        "--rm",
        "--pull=never",
        "--network",
        "none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--pids-limit=128",
        "--memory=2g",
        "--cpus=2",
        "--tmpfs",
        "/tmp:rw,size=256m",
        "-e",
        "HOME=/tmp",
    ]
    for path, target in mounts:
        command.extend(["-v", f"{path}:{target}"])
    command.extend(["--entrypoint", "python", image, "-c", code, *arguments])
    result = subprocess.run(command, capture_output=True, text=True, timeout=600)
    if result.returncode:
        raise RuntimeError(f"container exit {result.returncode}\n{result.stderr[-1500:]}")
    return json.loads(result.stdout.splitlines()[-1]), result.stderr


def prepare(root, args):
    cases = []
    for path in sorted(args.gold.glob("*/*.csv")):
        task = path.parent.name
        (query,) = mart_queries(args.evaluation, task, [path.stem])
        if query.count("elt_models.") != 1:
            raise ValueError(f"Expected one query source for {path.name}")
        schema = '"' + task.replace('"', '""') + '".'
        cases.append(
            (
                path.relative_to(args.gold).as_posix(),
                task,
                path.stem,
                query.replace("elt_models.", schema, 1),
            )
        )
    if not cases:
        raise ValueError(f"No CSVs found in {args.gold}")
    (root / "queries.json").write_text(json.dumps(cases))
    info, _ = container(args.image, [(args.gold.resolve(), "/gold:ro"), (root, "/duckdb")], PREPARE)
    return info, [case[-1] for case in cases]


@contextmanager
def warehouse_exports(args):
    """Yield independent candidate files for the offline grading replay."""
    with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as out:
        root = Path(tmp)
        _, queries = prepare(root, args)
        _, errors = container(
            args.image,
            [(root, "/duckdb:ro"), (out, "/results")],
            START + EXPORT_MARTS + END,
            json.dumps(queries),
        )
        cases = json.loads((root / "queries.json").read_text())
        files = {args.gold / case[0]: Path(out) / f"{i}.csv" for i, case in enumerate(cases)}
        if not all(path.is_file() for path in files.values()):
            raise ValueError(f"incomplete warehouse export\n{errors[-1000:]}")
        yield files


def trial(image, root, queries, script):
    with tempfile.TemporaryDirectory() as out:
        start = time.perf_counter()
        stats, stderr = container(
            image,
            [(root, "/duckdb:ro"), (out, "/results")],
            START + script + END,
            json.dumps(queries + EDGES),
        )
        stats["container_wall_s"] = time.perf_counter() - start
        size = len(queries)
        expected = [
            f"Mart {size + 1} could not be read: CatalogException",
            f"Mart {size + 2} could not be read: ConversionException",
        ]
        if [line for line in stderr.splitlines() if line.startswith("Mart ")] != expected:
            raise ValueError(f"unexpected export errors\n{stderr[-1000:]}")
        paths = {}
        for p in Path(out).glob("*.csv"):
            with p.open("rb") as stream:
                paths[p.name] = [
                    p.stat().st_size,
                    hashlib.file_digest(stream, "sha256").hexdigest(),
                ]
        wanted = {f"{i}.csv" for i in range(size + len(EDGES)) if i not in (size + 1, size + 2)}
        if wanted != paths.keys() or any(Path(out).glob("*.pending")):
            raise ValueError("Missing, unexpected or partially written CSVs")
        return stats, paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", default="elt-swe-duckdb")
    parser.add_argument(
        "--gold", type=Path, default=ROOT / ".state/elt-bench-100/assets/gt_snowflake"
    )
    parser.add_argument("--evaluation", type=Path, default=ROOT.parent / "ELT-Bench/evaluation")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--max-memory-ratio", type=float)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        info, queries = prepare(root, args)
        samples = {"before": [], "after": []}
        reference = None
        for _ in range(args.runs):
            for label, script in (("before", BASELINE), ("after", EXPORT_MARTS)):
                stats, paths = trial(args.image, root, queries, script)
                samples[label].append(stats)
                if reference is None:
                    reference = paths
                if paths != reference:
                    raise ValueError("CSV sizes or contents changed")
    digest = hashlib.sha256(json.dumps(reference, sort_keys=True).encode()).hexdigest()
    report = dict(
        info,
        tables=len(queries),
        runs=args.runs,
        files=len(reference),
        output_bytes=sum(item[0] for item in reference.values()),
        verified_sha256=digest,
    )
    if args.reference:
        saved = json.loads(args.reference.read_text())
        for field in ("tables", "rows", "files", "output_bytes", "verified_sha256"):
            if report[field] != saved[field]:
                raise ValueError(f"{field} differs from the reference")
    report["metrics"] = metrics = {}
    for key in samples["before"][0]:
        old, new = (median(run[key] for run in samples[k]) for k in ("before", "after"))
        metrics[key] = dict(
            before=old, after=new, factor=old / new, reduction_pct=100 * (1 - new / old)
        )
    print(json.dumps(report, indent=2))
    peak = metrics["peak_rss_bytes"]
    if (
        args.max_memory_ratio is not None
        and not peak["after"] <= peak["before"] * args.max_memory_ratio
    ):
        raise SystemExit("memory ratio exceeded")


if __name__ == "__main__":
    main()
