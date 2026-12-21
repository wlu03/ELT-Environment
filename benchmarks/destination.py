"""Exercise the actual pinned DuckDB destination on a local sample of ELT-Bench rows.

Run with the Environment interpreter and a resident Docker image. Only the read-only
patch directory and sample are mounted. Databases live inside a temporary tmpfs.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import resource
import statistics
import subprocess
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent.parent
IMAGE = "airbyte/destination-duckdb:0.6.0@sha256:0cc88166429a818a24f01606a57dd4c4fc856bffd40b9f896026738276b351f1"
SAMPLES = ("bike_share_1/status", "language_corpus/pages_words", "codebase_comments/Method")


def prepare(assets, folder, rows):
    import pandas as pd

    with ZipFile(assets / "data_db.zip") as data:
        for member in SAMPLES:
            stream = member.split("/")[1]
            with data.open(f"data/{member}.csv") as csv:
                frame = pd.read_csv(csv, nrows=rows if stream != "Method" else max(1, rows // 2))
            values = frame.to_numpy(dtype=object, na_value=None)
            with (folder / f"{stream}.jsonl").open("w", encoding="utf-8") as output:
                for i, row in enumerate(values.tolist(), 1):
                    record = dict(
                        stream=stream,
                        namespace="public",
                        data=dict(zip(frame.columns, row)),
                        emitted_at=1780000000000 + i,
                    )
                    output.write(
                        json.dumps(
                            dict(type="RECORD", record=record),
                            ensure_ascii=False,
                            separators=(",", ":"),
                        )
                        + "\n"
                    )
                    if i % 20000 == 0:
                        output.write(
                            json.dumps({"type": "STATE", "state": {"data": {"offset": i}}}) + "\n"
                        )
                output.write(
                    json.dumps({"type": "STATE", "state": {"data": {"total": len(frame)}}}) + "\n"
                )


def catalog(*streams):
    from destination_duckdb.destination import DestinationSyncMode

    return SimpleNamespace(
        streams=[
            SimpleNamespace(
                stream=SimpleNamespace(name=name), destination_sync_mode=DestinationSyncMode.append
            )
            for name in streams
        ]
    )


def run_inside(folder):
    import duckdb
    from destination_duckdb.destination import DestinationDuckdb

    os.environ["WORKER_JOB_ID"] = "offline-sample"
    dest = DestinationDuckdb()
    if not Path(inspect.getfile(DestinationDuckdb)).is_relative_to("/tmp/destination_duckdb"):
        raise RuntimeError("the benchmark must import the patched connector")
    for path in sorted(folder.glob("*.jsonl")):
        table = path.stem
        target = Path("/local") / f"{table}.duckdb"
        config = dict(destination_path=str(target), schema="main")
        setup = catalog(table)
        digest = hashlib.sha256()
        with path.open(encoding="utf-8") as text:
            start, cpu = time.monotonic(), time.process_time()
            states = list(dest.write(config, setup, dest._parse_input_stream(text)))
            elapsed, cost = time.monotonic() - start, time.process_time() - cpu
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        for state in states:
            digest.update(state.json(exclude_unset=True, by_alias=True).encode())
        with duckdb.connect(str(target), read_only=True, config={"threads": 1}) as db:
            relation = f"_airbyte_raw_{table}"
            rows, ids, stamps = db.execute(
                f"SELECT count(*), count(distinct _airbyte_ab_id), count(_airbyte_emitted_at) FROM {relation}"
            ).fetchone()
            if rows != ids or rows != stamps or rows != states[-1].state.data["total"]:
                raise ValueError(f"lost or duplicated rows for {table}")
            result = db.execute(f"SELECT _airbyte_data FROM {relation}")
            while batch := result.fetchmany(4096):
                for (payload,) in batch:
                    digest.update(payload.encode() + b"\n")
        print(
            "SAMPLE",
            json.dumps(
                dict(
                    table=table,
                    rows=rows,
                    states=len(states),
                    sha256=digest.hexdigest(),
                    wall_s=elapsed,
                    cpu_s=cost,
                    peak_rss_bytes=peak,
                    database_bytes=target.stat().st_size,
                )
            ),
        )
        target.unlink()
    check_recovery(dest)


def check_recovery(dest):
    """Interleave two streams. Interrupt one interval and retry from its last checkpoint."""
    import duckdb

    path = Path("/local/retry.duckdb")
    config = {"destination_path": str(path), "schema": "main"}
    setup = catalog("a", "b")

    def records(start, end):
        for i in range(start, end):
            row = dict(stream="ab"[i % 2], data={"i": i, "value": [None, "雪"]}, emitted_at=i)
            yield json.dumps(dict(type="RECORD", record=row))

    def checkpoint(i):
        return json.dumps({"type": "STATE", "state": {"data": {"offset": i}}})

    def attempt():
        yield from records(0, 10)
        yield checkpoint(10)
        yield from records(10, 9000)  # a full buffer was flushed, then a failure
        raise InterruptedError()

    messages = dest.write(config, setup, dest._parse_input_stream(attempt()))
    if next(messages).state.data != {"offset": 10}:
        raise ValueError("missing first checkpoint")
    try:
        next(messages)
    except InterruptedError:
        pass
    else:
        raise ValueError("interrupted interval was acknowledged")

    def retry():
        yield from records(10, 9002)
        yield checkpoint(9002)

    states = list(dest.write(config, setup, dest._parse_input_stream(retry())))
    if len(states) != 1 or states[0].state.data != {"offset": 9002}:
        raise ValueError("missing retry checkpoint")
    with duckdb.connect(str(path), read_only=True, config={"threads": 1}) as con:
        for parity, stream in enumerate("ab"):
            rows = con.execute(f"SELECT _airbyte_data FROM _airbyte_raw_{stream}").fetchall()
            if [json.loads(row)["i"] for (row,) in rows] != list(range(parity, 9002, 2)):
                raise ValueError("retry changed order, lost records or duplicated records")
    if Path(f"{path}.airbyte-pending.json").exists():
        raise ValueError("success left a pending checkpoint")


def run_container(folder, patch, *, fast):
    # Patch a private copy of the official connector in the throwaway container.
    # No local image is built, replaced or pulled, and no shared services are used.
    enable = "python /patch/enable_local_input.py; " if fast else ""
    completed = subprocess.run(
        [
            "docker",
            "run",
            "--pull=never",
            "--rm",
            "--network=none",
            "--read-only",
            "--cap-drop=ALL",
            "--cpus=1",
            "--memory=1300m",
            "--tmpfs=/tmp:rw,size=128m,mode=1777",
            "--tmpfs=/local:rw,size=512m,mode=1777",
            "--workdir=/tmp",
            "--env=PYTHONPATH=/tmp",
            "--volume",
            f"{patch.resolve()}:/patch:ro",
            "--volume",
            f"{folder.resolve()}:/sample:ro",
            "--volume",
            f"{Path(__file__).resolve()}:/benchmark.py:ro",
            "--entrypoint=sh",
            IMAGE,
            "-ec",
            "cp -R /airbyte/integration_code/destination_duckdb /tmp/; "
            "python /patch/bound_write_buffer.py; " + enable + "python /benchmark.py --inside",
        ],
        capture_output=True,
        text=True,
        timeout=300,
    )
    if completed.returncode:
        raise RuntimeError(completed.stderr[-1500:] or completed.stdout[-1500:])
    records = [
        json.loads(line.removeprefix("SAMPLE "))
        for line in completed.stdout.splitlines()
        if line.startswith("SAMPLE ")
    ]
    if len(records) != len(SAMPLES):
        raise ValueError("incomplete destination run")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=ROOT / ".state/elt-bench-100/assets")
    parser.add_argument("--baseline", type=Path, help="Original runtime/airbyte-duckdb directory")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--rows", type=int, default=100000)
    parser.add_argument("--inside", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.inside:
        run_inside(Path("/sample"))
        return
    if args.runs < 1 or not 1 <= args.rows <= 250000:
        parser.error("use positive runs and 1 to 250000 rows")
    runtime = ROOT / "runtime/airbyte-duckdb"
    modes = {"before": args.baseline or runtime, "after": runtime}
    samples = {mode: [] for mode in modes}
    expected = None
    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory)
        prepare(args.assets, folder, args.rows)
        for i in range(args.runs):
            for mode in list(modes) if i % 2 == 0 else reversed(modes):
                rows = run_container(folder, modes[mode], fast=mode == "after")
                signature = [(r["table"], r["rows"], r["states"], r["sha256"]) for r in rows]
                if expected is not None and expected != signature:
                    raise ValueError(f"destination result changed in {mode} run {i + 1}")
                expected = signature
                totals = {
                    key: sum(r[key] for r in rows) for key in ("wall_s", "cpu_s", "database_bytes")
                }
                totals["peak_rss_bytes"] = max(r["peak_rss_bytes"] for r in rows)
                samples[mode].append(totals)
    result = {
        mode: {key: statistics.median(r[key] for r in runs) for key in runs[0]}
        for mode, runs in samples.items()
    }
    print(json.dumps(dict(samples=expected, runs=args.runs, median=result), indent=2))


if __name__ == "__main__":
    main()
