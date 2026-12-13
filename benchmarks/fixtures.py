"""Measure staged ELT-Bench fixtures and HTTP replay using the actual source handler.

Run with the Environment interpreter. No models, credentials, Docker or external requests.
Each stage and server runs in a new process unless --in-process is selected.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import http.client
import json
import resource
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "ELT-Environment/.state/elt-bench-100/assets"


def metrics(start, cpu):
    scale = 1 if sys.platform == "darwin" else 1024
    return {
        "wall_s": time.monotonic() - start,
        "cpu_s": time.process_time() - cpu,
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale,
    }


def stage(archive, member, folder, mongo, cache):
    # Production imports pandas in the grader before staging. Keep the timed
    # region identical even when write_records defers its own pandas import.
    import pandas  # noqa: F401
    from elt_bench_sources import write_records

    start, cpu = time.monotonic(), time.process_time()
    with ZipFile(archive) as data:
        if cache:
            from elt_bench_sources import stage_rest

            stage_rest(data, member, folder, 9973, cache)
        else:
            with data.open(member) as source:
                write_records(
                    source,
                    folder / ("rows.jsonl" if mongo else "page.json"),
                    for_mongo=mongo,
                    stringify_loyalty=member == "data/card_games/cards.csv",
                )
    return dict(
        metrics(start, cpu),
        staged_bytes=sum(f.stat().st_size for f in folder.iterdir() if f.is_file()),
    )


def serve(folder, code_root):
    from http.server import ThreadingHTTPServer

    # The container runs this single bind-mounted script with the stdlib.
    # Importing elt_taskgen.runtime here also loads the orchestration stack.
    sys.path.insert(0, str(code_root / "ELT-taskgen/src/elt_taskgen/runtime"))
    import source_server
    from source_server import Route, make_handler

    start, cpu = time.monotonic(), time.process_time()
    handler = make_handler({"/rows": Route("rest", "/rows", folder)})
    server_type = getattr(source_server, "SourceHTTPServer", ThreadingHTTPServer)
    with server_type(("127.0.0.1", 0), handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        print(server.server_port, flush=True)
        if sys.stdin.readline():
            print(json.dumps(metrics(start, cpu)), flush=True)


def seed(folder):
    """Measure the real Mongo import preparation, with a hashing sink for Docker."""
    from elt_bench_evaluation import BenchmarkSources

    manifest = folder / "sources.json"
    inputs = folder / "mongodb"
    inputs.mkdir()
    original = (folder / "rows.jsonl").rename(inputs / "rows.jsonl")
    manifest.write_text(
        json.dumps(
            {
                "database": "fixture",
                "tables": {"rows": {"backend": "mongodb", "rendered_file": "mongodb/rows.jsonl"}},
            }
        )
    )
    source = BenchmarkSources(
        release_dir=folder,
        task_id="fixture",
        population="primary",
        environment_dir=folder,
        rendered_root=folder,
        manifest_path=manifest,
        compose_path=folder / "compose.yaml",
        project="fixture",
        network="fixture",
        hosts={},
    )
    result = {}

    class Sink:
        def run(self, command, *, stdin_path=None):
            if "mongoimport" in command:
                args = command[command.index("mongoimport") + 1 :]
                if "--file" in args:
                    if args[args.index("--file") + 1] != "/bench-input/rows.jsonl" or stdin_path:
                        raise ValueError("unexpected MongoDB import path")
                    stdin_path = original
                with stdin_path.open("rb") as data:
                    result["sha256"] = hashlib.file_digest(data, "sha256").hexdigest()
                size = stdin_path.stat().st_size
                result["import_bytes"] = size
                result["temporary_bytes"] = 0 if stdin_path.samefile(original) else size

    start, cpu = time.monotonic(), time.process_time()
    source.seed(Sink())
    if not result and original.stat().st_size:
        raise RuntimeError("no Mongo import observed")
    print(json.dumps(dict(metrics(start, cpu), **result)))


def request_pages(port, rows, args):
    digest = hashlib.sha256()
    wire = decoded = count = connections = 0
    start = time.monotonic()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
    try:
        for offset in range(0, rows + 1, args.page_size):
            connections += conn.sock is None
            headers = {"Accept-Encoding": args.encoding}
            conn.request("GET", f"/rows?offset={offset}&limit={args.page_size}", headers=headers)
            response = conn.getresponse()
            if response.status != 200:
                raise RuntimeError(f"offset {offset} HTTP {response.status}")
            body = response.read()
            wire += len(body)
            if response.getheader("Content-Encoding") == "gzip":
                body = gzip.decompress(body)
            decoded += len(body)
            digest.update(body)
            count += 1
            if args.close:
                conn.close()
    finally:
        conn.close()
    wall = time.monotonic() - start
    return dict(
        rows=rows,
        requests=count,
        connections=connections,
        decoded_bytes=decoded,
        response_body_bytes=wire,
        sha256=digest.hexdigest(),
        http_wall_s=wall,
    )


def replay(folder, args, command):
    # Include the first (cold) page. The client consumes and hashes every decoded
    # byte and makes the final empty request for exact multiples of the page size.
    rows = json.loads((folder / "index.json").read_text())["row_count"]
    if args.in_process:
        # The fast correctness check still uses the real HTTP handler, client
        # and wire bytes. Keep timing and RSS regression tests in fresh processes.
        from elt_taskgen.runtime.source_server import Route, SourceHTTPServer, make_handler

        start, cpu = time.monotonic(), time.process_time()
        handler = make_handler({"/rows": Route("rest", "/rows", folder)})
        with SourceHTTPServer(("127.0.0.1", 0), handler) as server:
            thread = threading.Thread(
                target=server.serve_forever, kwargs={"poll_interval": 0.002}, daemon=True
            )
            thread.start()
            try:
                response = request_pages(server.server_port, rows, args)
                return {**metrics(start, cpu), **response}
            finally:
                server.shutdown()
                thread.join()
    with subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    ) as proc:
        try:
            port = int(proc.stdout.readline())
            response = request_pages(port, rows, args)
            output, _ = proc.communicate("\n", timeout=20)
            if proc.returncode:
                raise RuntimeError("server failed")
        finally:
            if proc.poll() is None:
                proc.kill()
    return {**json.loads(output), **response}


def benchmark(args):
    for name in args.stream:
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            command = [
                sys.executable,
                __file__,
                "--code-root",
                str(args.code_root),
                "--folder",
                temp,
                "--assets",
                str(args.assets),
                "--stream",
                name,
            ]
            if args.mongo:
                command.append("--mongo")
            if args.rest_cache:
                command.extend(["--rest-cache", str(args.rest_cache)])
            if args.in_process:
                stage_result = stage(
                    args.assets / "data_api.zip", f"data/{name}.csv", folder, False, args.rest_cache
                )
            else:
                stage_result = json.loads(subprocess.check_output([*command, "--step", "stage"]))
            result = {"stream": name, "stage": stage_result}
            if args.in_process:
                result["scope"] = "shared"
            if not args.mongo:
                result["request"] = {
                    "encoding": args.encoding,
                    "page_size": args.page_size,
                    "close": args.close,
                }
                result["replay"] = replay(folder, args, [*command, "--step", "serve"])
            else:
                result["seed"] = json.loads(subprocess.check_output([*command, "--step", "seed"]))
            print(json.dumps(result, sort_keys=True), flush=True)


def all_streams(args):
    import yaml
    from elt_bench_sources import load_task

    counts = json.loads((args.bench / "evaluation/table.json").read_text())
    rest = yaml.safe_load((args.bench / "setup/elt_snowflake.yaml").read_text())
    with ZipFile(args.assets / ("data_db.zip" if args.mongo else "data_api.zip")) as archive:
        members = {name.casefold(): name for name in archive.namelist()}
        for name in sorted(counts):
            task = load_task(args.bench, args.assets, name, rest, {"elt-api": "localhost"})
            if args.mongo:
                for backend, _, file in task.database_files():
                    if backend == "mongodb":
                        member = members[f"data/{name}/{file}".casefold()]
                        yield member.removeprefix("data/").removesuffix(".csv")
            elif task.rest:
                for stream in task.rest["definitions"]["streams"].values():
                    yield stream["retriever"]["requester"]["path"].lstrip("/")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=ASSETS)
    parser.add_argument("--code-root", type=Path, default=ROOT)
    parser.add_argument("--bench", type=Path, default=ROOT / "ELT-Bench")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--stream", action="append", help="Archive key such as authors/PaperAuthor"
    )
    selection.add_argument("--all", action="store_true", help="All streams in the 100-task roster")
    parser.add_argument("--mongo", action="store_true")
    parser.add_argument(
        "--in-process",
        action="store_true",
        help="Check REST in one process. CPU includes the client and RSS includes prior streams.",
    )
    parser.add_argument(
        "--rest-cache", type=Path, help="Populate or reuse a private REST page cache"
    )
    parser.add_argument("--page-size", type=int, default=9973)
    parser.add_argument("--encoding", choices=["gzip", "identity"], default="gzip")
    parser.add_argument(
        "--close", action="store_true", help="Close the client connection after every page"
    )
    parser.add_argument("--folder", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--step", choices=["stage", "serve", "seed"], help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.page_size < 1:
        parser.error("page size must be positive")
    if args.mongo and args.in_process:
        parser.error("--in-process only applies to REST")
    if args.mongo and args.rest_cache:
        parser.error("--rest-cache only applies to REST")
    for required in (
        "ELT-Environment/runtime/elt_bench_sources.py",
        "ELT-taskgen/src/elt_taskgen/runtime/source_server.py",
    ):
        if not (args.code_root / required).is_file():
            parser.error(f"missing {required} under --code-root")
    sys.path[:0] = [
        str(args.code_root / "ELT-Environment/runtime"),
        str(args.code_root / "ELT-taskgen/src"),
    ]
    if args.all:
        args.stream = list(all_streams(args))
    args.stream = args.stream or [
        "retails/partsupp" if args.mongo else "language_corpus/langs_words"
    ]
    if args.step == "serve":
        serve(args.folder, args.code_root)
    elif args.step == "seed":
        seed(args.folder)
    elif args.step == "stage":
        report = stage(
            args.assets / ("data_db.zip" if args.mongo else "data_api.zip"),
            f"data/{args.stream[0]}.csv",
            args.folder,
            args.mongo,
            args.rest_cache,
        )
        print(json.dumps(report))
    else:
        benchmark(args)


if __name__ == "__main__":
    main()
