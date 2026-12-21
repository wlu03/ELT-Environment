"""Initialize and verify a pool of independent grading services. Never launch benchmark tasks."""

import json
import os
import subprocess
import time
from argparse import ArgumentParser
from base64 import b64decode, b64encode
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from pathlib import Path
from threading import Event, Thread
from urllib.request import Request, urlopen

from connectors import versions
from elt_taskgen.runtime.airbyte import access_token_provider
from grader_cluster import BASE, install, kube

from elt_environment.airbyte_runtime import ReplayAirbyteClient
from elt_environment.grader_worker import MAX_WORKERS, POOL, GraderWorker


def store(path, data):
    tmp = path.with_suffix(".pending")
    with tmp.open("w") as file:
        json.dump(data, file, indent=2)
        file.write("\n")
    tmp.chmod(0o600)
    tmp.replace(path)


def client(worker):
    credentials = json.loads(worker.credentials.read_text())
    return ReplayAirbyteClient(
        worker.api,
        token_provider=access_token_provider(
            worker.api, credentials["client_id"], credentials["client_secret"]
        ),
        timeout=30,
    )


def gateway_alive(worker):
    if not worker.gateway_credentials.exists():
        return False
    auth = json.loads(worker.gateway_credentials.read_text())
    token = b64encode(f"{auth['username']}:{auth['password']}".encode()).decode()
    url = f"http://127.0.0.1:{worker.gateway_port}/api/public/v1/workspaces"
    try:
        with urlopen(Request(url, headers={"Authorization": "Basic " + token}), timeout=10) as r:
            return {w["workspaceId"] for w in json.load(r)["data"]}
    except OSError:
        return False


def start_gateway(worker):
    if gateway_alive(worker):
        return
    with (worker.root / "gateway.log").open("ab") as log:
        process = subprocess.Popen(
            [
                BASE / ".venv/bin/elt-taskgen",
                "runtime",
                "airbyte-gateway",
                "--listen",
                f"127.0.0.1:{worker.gateway_port}",
                "--upstream",
                worker.api.removesuffix("/api/public/v1/"),
                "--airbyte-credential",
                worker.credentials,
                "--gateway-credential",
                worker.gateway_credentials,
                "--create-credential",
                "--quiet",
            ],
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
        )
    (worker.root / "gateway.pid").write_text(str(process.pid))
    for _ in range(40):
        if process.poll() is not None:
            raise RuntimeError(f"{worker.name} gateway stopped during startup")
        if gateway_alive(worker):
            return
        time.sleep(1)
    process.terminate()
    raise TimeoutError(f"{worker.name} gateway did not become ready")


def identity(worker):
    api_ids = {ws["workspaceId"] for ws in client(worker).list_workspaces()}
    if not api_ids or gateway_alive(worker) != api_ids:
        raise RuntimeError(f"{worker.name} API and gateway disagree")
    return api_ids


def health(worker):
    worker.verify()
    ids = identity(worker)
    ready = json.loads((worker.root / "ready.json").read_text())
    if ready["default_workspace"] not in ids:
        raise RuntimeError(f"{worker.name} changed Airbyte instance")
    return ids


def provision(worker):
    worker.root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if worker.root.is_symlink() or worker.root.stat().st_uid != os.getuid():
        raise RuntimeError("Unsafe worker directory")
    with worker.claim():
        ready = worker.root / "ready.json"
        if ready.exists():
            worker.verify()
            start_gateway(worker)
            health(worker)
            return
        install(worker)
        worker.credentials.parent.mkdir(mode=0o700, exist_ok=True)
        secret = json.loads(kube(worker, "get", "secret", "airbyte-auth-secrets", "-o", "json"))
        store(
            worker.credentials,
            {
                "client_" + k: b64decode(secret["data"]["instance-admin-client-" + k]).decode()
                for k in ("id", "secret")
            },
        )
        start_gateway(worker)
        configured = versions(pin=True, worker=worker)
        if any(v["installed"] != v["required"] for v in configured.values()):
            raise RuntimeError("Pinned connector mismatch")
        ids = identity(worker)
        store(
            ready,
            {
                "node_id": worker.check_node(),
                "api": worker.api,
                "initialized": time.time(),
                "default_workspace": min(ids),
                "connectors": configured,
            },
        )
        health(worker)


def test_pool(workers):
    # Create no tasks, submit no solutions and delete only the test workspaces we created.
    with ExitStack() as stack:
        for w in workers:
            stack.enter_context(w.claim())
        clients = [client(w) for w in workers]
        seen = set()
        for worker in workers:
            own = health(worker)
            if own & seen:
                raise RuntimeError("Two slots see the same Airbyte workspace")
            seen.update(own)
        with ThreadPoolExecutor(max_workers=len(workers)) as pool:
            jobs = [pool.submit(c.create_workspace, "elt-isolation-test") for c in clients]
            created = []
            for c, job in zip(clients, jobs):
                if job.exception() is None:
                    created.append(job.result())
                    stack.callback(c.delete_workspace, job.result())
            for job in jobs:
                job.result()
            for w, own, visible in zip(workers, created, pool.map(identity, workers)):
                if visible.intersection(created) != {own}:
                    raise RuntimeError(f"{w.name} workspace isolation failed")
        from grade_parity import exercise

        result = exercise(workers)
        result.update(
            workspace_isolation=True,
            tested_at=time.time(),
            scope="Live workspace and gateway checks plus dbt parity with synthetic input",
        )
    saved = POOL / f"parity-{len(workers)}-{time.time_ns()}.json"
    store(saved, result)
    print(f"Validated {len(workers)} independent workspaces and gateways. Scores in {saved}")


@contextmanager
def profile(workers):
    """Record sampled per-node resource use during a bounded validation run."""
    stop = Event()
    ready = {w.number: w.check_node() for w in workers}
    log = POOL / f"resources-{len(workers)}-{time.time_ns()}.jsonl"

    def record():
        with log.open("x") as stream:
            while True:
                for number, cid in ready.items():
                    c = Path("/sys/fs/cgroup/system.slice") / f"docker-{cid}.scope"
                    row = {"worker": number, "timestamp": time.time(), "node": cid}
                    try:
                        for f, keys in [
                            ("memory.stat", ["anon", "file"]),
                            ("memory.events", ["oom", "oom_kill"]),
                            ("cpu.stat", ["usage_usec"]),
                        ]:
                            data = dict(line.split() for line in (c / f).read_text().splitlines())
                            row.update({k: int(data[k]) for k in keys})
                        row["current_bytes"] = int((c / "memory.current").read_text())
                    except (OSError, ValueError, KeyError) as error:
                        row["unavailable"] = type(error).__name__
                    stream.write(json.dumps(row) + "\n")
                stream.flush()
                if stop.wait(5):
                    return

    watcher = Thread(target=record, daemon=True)
    watcher.start()
    try:
        yield
    finally:
        stop.set()
        watcher.join()


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["up", "check", "test", "sync"])
    parser.add_argument("--workers", type=int, choices=range(1, MAX_WORKERS + 1), required=True)
    args = parser.parse_args()
    workers = [GraderWorker(i + 1) for i in range(args.workers)]
    if args.action == "sync":
        from sync_parity import exercise

        with profile(workers):
            exercise(workers)
        return
    if args.action == "test":
        with profile(workers):
            test_pool(workers)
        return
    for w in workers:
        if args.action == "up":
            provision(w)
        health(w)
        print(w.name, "ready", flush=True)


if __name__ == "__main__":
    main()
