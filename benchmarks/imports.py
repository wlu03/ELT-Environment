"""Measure retained staging bytes at the import boundary without starting services.

Build each task in a separate private directory. Check the actual per-task seed
layout and prove every byte used by a live HTTP route survives import cleanup.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
import tempfile
import zlib
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ELT-Environment/runtime"))
from elt_bench_sources import (  # noqa: E402
    check_task,
    discard_imports,
    load_task,
    read_yaml,
    stage_sources,
)


def files(root):
    return {
        p.relative_to(root).as_posix(): p.stat().st_size for p in root.rglob("*") if p.is_file()
    }


def routes(root):
    result = {}
    for folder in ("rest", "files"):
        for path in sorted((root / "rendered" / folder).rglob("*")):
            if path.is_file():
                with path.open("rb") as stream:
                    result[path.relative_to(root).as_posix()] = hashlib.file_digest(
                        stream, "sha256"
                    ).hexdigest()
    return result


def verify_raw(path, member):
    crc = size = 0
    with gzip.open(path, "rb") if path.suffix == ".gz" else path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            crc = zlib.crc32(block, crc)
            size += len(block)
    if crc != member.CRC or size != member.file_size:
        raise ValueError("staged data differ from archive")


def benchmark(args):
    hosts = {
        f"elt-{kind}": "localhost" for kind in ("postgres", "mongodb", "localstack", "api", "files")
    }
    counts = json.loads((args.bench / "evaluation/table.json").read_bytes())
    upstream = read_yaml(args.bench / "setup/elt_snowflake.yaml")
    imports, streams = Counter(), Counter()
    before = after = peak = 0
    digest = hashlib.sha256()
    with (
        ZipFile(args.assets / "data_db.zip") as database,
        ZipFile(args.assets / "data_api.zip") as api,
    ):
        members = {name.casefold(): name for name in database.namelist()}
        for name in sorted(counts):
            task = load_task(args.bench, args.assets, name, upstream, hosts)
            check_task(task, counts[name], members, api)
            with tempfile.TemporaryDirectory(dir=args.temp_root) as temp:
                root = Path(temp)
                config, manifest = stage_sources(
                    task,
                    database,
                    members,
                    api,
                    root,
                    hosts,
                    binary_mongo=not args.mongo_json,
                    bulk_postgres=not args.postgres_original,
                )
                staged = files(root)
                amount = sum(staged.values())
                before += amount
                peak = max(peak, amount)
                retained = routes(root)
                for backend, table, file in task.database_files():
                    info = database.getinfo(members[f"data/{name}/{file}".casefold()])
                    if backend == "postgres":
                        path = (
                            root
                            / "data"
                            / config[backend]["config"]["database"]
                            / Path(info.filename).name
                        )
                        if not path.is_file():
                            path = path.with_suffix(".csv.gz")
                    elif backend == "mongodb":
                        path = root / "rendered" / manifest["tables"][table]["rendered_file"]
                    else:
                        path = (
                            root
                            / "rendered"
                            / manifest["tables"][table]["rendered_dir"]
                            / Path(info.filename).name
                        )
                    if backend != "mongodb":
                        verify_raw(path, info)
                    imports[backend] += path.stat().st_size
                    streams[backend] += 1
                discard_imports(root)
                remaining = files(root)
                if remaining.keys() != retained.keys() or routes(root) != retained:
                    raise ValueError(f"unexpected retained files for {name}")
                after += sum(remaining.values())
                digest.update(json.dumps([name, retained], sort_keys=True).encode())
    if not before or not after or not streams:
        raise ValueError("expected HTTP fixtures and database imports")
    return dict(
        benchmark="retained_seed",
        tasks=len(counts),
        import_streams=streams,
        import_bytes=imports,
        peak_single_task_bytes=peak,
        staged_bytes=before,
        retained_bytes=after,
        reduction_pct=100 * (1 - after / before),
        retained_sha256=digest.hexdigest(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", type=Path, default=ROOT / "ELT-Bench")
    parser.add_argument(
        "--assets", type=Path, default=ROOT / "ELT-Environment/.state/elt-bench-100/assets"
    )
    parser.add_argument("--temp-root", type=Path)
    parser.add_argument("--postgres-original", action="store_true")
    parser.add_argument(
        "--mongo-json", action="store_true", help="Measure the original JSON staging format."
    )
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    result = benchmark(args)
    if args.reference and json.loads(args.reference.read_bytes()) != result:
        parser.error("retained files or staging sizes changed")
    print(json.dumps(result, indent=2))
