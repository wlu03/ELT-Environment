"""Check all benchmark REST pages or Mongo imports against the original pandas rules.

This is an offline parity check. It reads the actual archives and writes only
temporary staging data. Run with the Environment interpreter, optionally with --mongo.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import yaml
from elt_taskgen.runtime import source_server

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ELT-Environment/runtime"))
from elt_bench_sources import load_task, write_records  # noqa: E402


def mongo_bytes(batch, loyalty):
    # Original stage + original import, performed on a batch of already
    # null-stripped rows, for which no all-null keys remain across batches.
    lines = []
    for row in batch:
        doc = {k: v for k, v in row.items() if v is not None}
        if loyalty and isinstance(doc.get("loyalty"), (int, float)):
            doc["loyalty"] = str(doc["loyalty"])
        lines.append(json.dumps(doc, default=str) + "\n")
    return "".join(
        json.dumps(json.loads(line), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
        for line in lines
    ).encode()


def check(archive, member, *, mongo, loyalty=False, size=9973, bson_oracle=False):
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        output = root / ("data.jsonl" if mongo else "page.json")
        with archive.open(member) as csv:
            write_records(csv, output, for_mongo=mongo, stringify_loyalty=loyalty, page_size=size)
        with archive.open(member) as csv:
            frame = pd.read_csv(csv)
        index = None if mongo else source_server._index(root)
        # Convert NaNs after whole-column inference, without holding a second
        # complete table of Python dictionaries for multi-million-row files.
        with (output if mongo else root / "index.json").open("rb") as stream:
            for offset in range(0, len(frame) + 1, size):
                batch = (
                    frame.iloc[offset : offset + size].replace({np.nan: None}).to_dict("records")
                )
                if mongo:
                    expected = mongo_bytes(batch, loyalty)
                    actual = stream.read(len(expected))
                else:
                    expected = (
                        json.dumps(batch, sort_keys=True, separators=(",", ":"), default=str) + "\n"
                    ).encode()
                    length, compressed, chunks = source_server._rest_response(
                        index, offset, size, gzip_ok=True
                    )
                    payload = b"".join(chunks)
                    if length != len(payload):
                        raise ValueError(f"{member}@{offset}: wrong Content-Length")
                    actual = gzip.decompress(payload) if compressed else payload
                if actual != expected:
                    raise ValueError(f"{member}@{offset}: payload mismatch")
            if mongo and stream.read(1):
                raise ValueError(f"{member}: trailing MongoDB records")
        if not mongo and (index[-1].stop if index else 0) != len(frame):
            raise ValueError(f"{member}: wrong table length")
        if mongo and bson_oracle:
            from elt_bench_sources import stage_mongo
            from mongo_binary import check_files

            with archive.open(member) as csv:
                staged = stage_mongo(csv, root, "binary", stringify_loyalty=loyalty)
            count, _, _ = check_files(output, staged, True)
            if count != len(frame):
                raise ValueError(f"{member}: wrong BSON document count")
        return len(frame)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", type=Path, default=ROOT / "ELT-Bench")
    parser.add_argument(
        "--assets", type=Path, default=ROOT / "ELT-Environment/.state/elt-bench-100/assets"
    )
    parser.add_argument("--mongo", action="store_true")
    parser.add_argument(
        "--bson-oracle",
        action="store_true",
        help="Check every MongoDB row with PyMongo in addition to the original JSON importer.",
    )
    parser.add_argument("--task", action="append", help="Only check this task (repeatable)")
    args = parser.parse_args()
    if args.bson_oracle and not args.mongo:
        parser.error("--bson-oracle requires --mongo")
    counts = json.loads((args.bench / "evaluation/table.json").read_text())
    rest = yaml.safe_load((args.bench / "setup/elt_snowflake.yaml").read_text())
    total = checked = 0
    with ZipFile(args.assets / ("data_db.zip" if args.mongo else "data_api.zip")) as archive:
        names = {name.casefold(): name for name in archive.namelist()}
        for name in args.task or sorted(counts):
            task = load_task(args.bench, args.assets, name, rest, {"elt-api": "localhost"})
            if args.mongo:
                for backend, table, file in task.database_files():
                    if backend == "mongodb":
                        member = names[f"data/{name}/{file}".casefold()]
                        total += check(
                            archive,
                            member,
                            mongo=True,
                            loyalty=(name, table) == ("card_games", "cards"),
                            bson_oracle=args.bson_oracle,
                        )
                        checked += 1
            elif task.rest:
                for stream in task.rest["definitions"]["streams"].values():
                    retriever = stream["retriever"]
                    member = f"data{retriever['requester']['path']}.csv"
                    size = retriever["paginator"]["pagination_strategy"]["page_size"]
                    total += check(archive, member, mongo=False, size=size)
                    checked += 1
            print(f"{name}   {checked} tables, {total:,} rows verified", flush=True)


if __name__ == "__main__":
    main()
