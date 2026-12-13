"""Read all flat-file fixtures and Parquet trailers over a verified loopback TLS connection."""

from __future__ import annotations

import argparse
import hashlib
import json
import ssl
import statistics
import sys
import threading
import time
from http.client import HTTPSConnection
from http.server import ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def trial(port, context, files):
    conn = HTTPSConnection("127.0.0.1", port, context=context, timeout=30)
    totals = dict(
        files=0, full_bytes=0, trailers=0, trailer_bytes=0, revalidated_bytes=0, connections=0
    )
    digest = hashlib.sha256()

    def request(method, route, **headers):
        totals["connections"] += conn.sock is None
        conn.request(method, route, headers=headers)
        response = conn.getresponse()
        return response, response.read()

    start = time.monotonic()
    try:
        for route, expected in files.items():
            head, head_body = request("HEAD", route)
            if (
                head.status != 200
                or head_body
                or int(head.getheader("Content-Length")) != len(expected)
            ):
                raise ValueError(f"bad file metadata for {route}")
            response, body = request("GET", route)
            if response.status != 200 or body != expected:
                raise ValueError(f"wrong file bytes for {route}")
            digest.update(body)
            totals["files"] += 1
            totals["full_bytes"] += len(body)
            if route.endswith(".parquet"):
                trailer, body = request("GET", route, Range="bytes=-8")
                if trailer.status == 206:
                    if body != expected[-8:]:
                        raise ValueError(f"wrong Parquet trailer for {route}")
                elif trailer.status != 200 or body != expected:
                    raise ValueError(f"invalid range response for {route}")
                totals["trailers"] += 1
                totals["trailer_bytes"] += len(body)
            tag = response.getheader("ETag")
            headers = {"If-None-Match": tag} if tag else {}
            repeat, body = request("GET", route, **headers)
            if repeat.status != (304 if tag else 200) or body != (b"" if tag else expected):
                raise ValueError(f"failed repeat download for {route}")
            totals["revalidated_bytes"] += len(body)
    finally:
        conn.close()
    return dict(totals, sha256=digest.hexdigest()), time.monotonic() - start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code-root", type=Path, default=ROOT)
    parser.add_argument(
        "--directory",
        type=Path,
        default=ROOT / "ELT-Environment/.state/elt-bench-100/assets/flat_files",
    )
    parser.add_argument("--tls", type=Path, default=ROOT / "ELT-taskgen/source_tls")
    parser.add_argument("--runs", type=int, default=5)
    args = parser.parse_args()
    sys.path.insert(0, str(args.code_root / "ELT-taskgen/src/elt_taskgen/runtime"))
    import source_server
    from source_server import Route, make_handler

    paths = {
        "/" + path.name: path
        for path in sorted(args.directory.iterdir())
        if path.is_file() and path.suffix in {".csv", ".parquet", ".jsonl"}
    }
    if not paths or args.runs < 1:
        parser.error("need fixture files and at least one run")
    files = {route: path.read_bytes() for route, path in paths.items()}
    routes = {route: Route("files", route, path) for route, path in paths.items()}
    client = ssl.create_default_context(cafile=str(args.tls / "ca.crt"))
    server = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server.load_cert_chain(args.tls / "server.crt", args.tls / "server.key")
    server_type = getattr(source_server, "SourceHTTPServer", ThreadingHTTPServer)
    with server_type(("127.0.0.1", 0), make_handler(routes)) as httpd:
        httpd.socket = server.wrap_socket(httpd.socket, server_side=True)
        worker = threading.Thread(target=httpd.serve_forever, args=(0.02,), daemon=True)
        worker.start()
        try:
            runs = [trial(httpd.server_port, client, files) for _ in range(args.runs)]
        finally:
            httpd.shutdown()
            worker.join()
    result = runs[0][0]
    if any(r != result for r, _ in runs):
        raise ValueError("inconsistent results across runs")
    print(
        json.dumps(
            dict(result, runs=len(runs), median_wall_s=statistics.median(t for _, t in runs))
        )
    )


if __name__ == "__main__":
    main()
