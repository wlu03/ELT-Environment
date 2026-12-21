"""Exercise two or more isolated Airbyte replays without inference or a benchmark task."""

import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from uuid import uuid4

from grader_cluster import BASE, run
from worker_graders import client, health, store

from elt_environment.airbyte_runtime import LOCAL_AIRBYTE_ROOT, airbyte_lease
from elt_environment.duckdb_grader import warehouse_rows
from elt_environment.elt_bench_grader import replay_connections
from elt_environment.grader_worker import POOL, current_worker

SERVER = """
import http.server, ssl
server=http.server.HTTPServer(('0.0.0.0',8443),http.server.SimpleHTTPRequestHandler)
context=ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
context.load_cert_chain('/tls/server.crt','/tls/server.key')
server.socket=context.wrap_socket(server.socket,server_side=True)
server.serve_forever()
"""


def replay_fixture(barrier, count):
    sys.path.insert(0, str(BASE / "runtime"))
    from elt_bench_evaluation import DUCKDB_IMAGE_TAG, file_tls, register_duckdb, register_sources

    worker = current_worker()
    if worker is None or LOCAL_AIRBYTE_ROOT != worker.storage:
        raise RuntimeError("Refusing to sync outside the worker pool")
    api = client(worker)
    api.timeout = 300
    token = uuid4().hex[:12]
    host = "parity-" + token
    with ExitStack() as stack:
        root = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=POOL)))
        tls = file_tls(root, host)
        (root / "files").mkdir()
        n = worker.number + 1
        (root / "files/fixture.csv").write_text("item\n" + "".join(f"{i}\n" for i in range(n)))
        cid = run(
            "docker",
            "run",
            "--pull=never",
            "--detach",
            "--rm",
            "--name",
            host,
            "--network",
            worker.name + "-net",
            "--read-only",
            "--cap-drop=ALL",
            "--user",
            f"{os.getuid()}:{os.getgid()}",
            "--security-opt=no-new-privileges",
            "--pids-limit=20",
            "--memory=128m",
            "-v",
            f"{tls}:/tls:ro",
            "-v",
            f"{root}/files:/files:ro",
            "-w",
            "/files",
            "python:3.12-slim",
            "python",
            "-c",
            SERVER,
        )
        stack.callback(run, "docker", "stop", "-t", "2", cid)
        parent = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=worker.storage)))
        parent.chmod(0o711)
        db = parent / "elt-duckdb-parity"
        db.mkdir()
        ws = api.create_workspace(host)
        stack.callback(api.delete_workspace, ws)
        cfg = {"Airbyte": {"config": {}}, "flat_files": {}}
        register_sources(api, ws, cfg, None)
        target = register_duckdb(api, ws, image_tag=DUCKDB_IMAGE_TAG)
        source = api.request(
            "POST",
            "sources",
            {
                "name": host,
                "workspaceId": ws,
                "definitionId": cfg["Airbyte"]["config"]["files_definition_id"],
                "configuration": {
                    "dataset_name": "fixture",
                    "format": "csv",
                    "provider": {"storage": "HTTPS"},
                    "url": f"https://{host}:8443/fixture.csv",
                },
            },
        )
        dest = api.request(
            "POST",
            "destinations",
            {
                "name": host,
                "workspaceId": ws,
                "definitionId": target,
                "configuration": {
                    "destination_path": f"/local/{parent.name}/{db.name}/warehouse.duckdb",
                    "schema": "main",
                },
            },
        )
        link = api.request(
            "POST",
            "connections",
            {
                "name": host,
                "sourceId": source["sourceId"],
                "destinationId": dest["destinationId"],
                "schedule": {"scheduleType": "manual"},
                "namespaceDefinition": "destination",
                "configurations": {
                    "streams": [{"name": "fixture", "syncMode": "full_refresh_append"}]
                },
            },
        )
        connection = link["connectionId"]
        with airbyte_lease("elt-bench-grading.lock", parent):
            (barrier / worker.name).touch()
            until = time.monotonic() + 360
            while len(list(barrier.glob("elt-grader-*"))) < count:
                if time.monotonic() > until:
                    raise TimeoutError("Another fixture did not enter grading")
                time.sleep(0.5)
            start = time.time()
            jobs = replay_connections(api, [connection], [connection], db, sync_timeout=900)
            end = time.time()
            rows = warehouse_rows(db, "main", ["fixture"], [])
            if rows != {"fixture": n}:
                raise RuntimeError(f"Expected {n} isolated rows, received {rows!r}")
            print(
                json.dumps(
                    {
                        "worker": worker.number,
                        "started": start,
                        "ended": end,
                        "job_ids": jobs,
                        "rows": rows,
                    }
                )
            )


def exercise(workers):
    with ExitStack() as stack:
        for w in workers:
            stack.enter_context(w.claim())
            health(w)
        tmp = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=POOL)))

        def invoke(worker):
            return json.loads(
                subprocess.check_output(
                    [sys.executable, __file__, tmp, str(len(workers))],
                    text=True,
                    env=dict(os.environ, **worker.environment()),
                    timeout=2400,
                )
            )

        with ThreadPoolExecutor(max_workers=len(workers)) as pool:
            results = list(pool.map(invoke, workers))
    overlap = min(r["ended"] for r in results) - max(r["started"] for r in results)
    if overlap <= 0:
        raise RuntimeError("Airbyte replay windows did not overlap")
    path = POOL / f"sync-{len(workers)}-{time.time_ns()}.json"
    store(path, {"workers": results, "replay_overlap_seconds": overlap})
    print(f"Concurrent replay verified in {path}")


if __name__ == "__main__":
    replay_fixture(Path(sys.argv[1]), int(sys.argv[2]))
