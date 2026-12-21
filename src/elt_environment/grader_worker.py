"""Opt-in worker-local Airbyte deployment. No global state or credentials in task metadata."""

import fcntl
import json
import os
import subprocess
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

POOL = Path(__file__).resolve().parents[2] / ".state/grader-workers"
WORKER_ENV = "ELT_GRADER_WORKER"
MAX_WORKERS = 6


@dataclass(frozen=True)
class GraderWorker:
    number: int

    def __post_init__(self):
        if not 1 <= self.number <= MAX_WORKERS:
            raise ValueError(f"Worker number must be in 1..{MAX_WORKERS}")

    @property
    def name(self):
        return f"elt-grader-{self.number:02d}"

    @property
    def node(self):
        return self.name + "-control-plane"

    @property
    def root(self):
        return POOL / self.name

    @property
    def storage(self):
        return self.root / "data/elt-environment-duckdb"

    @property
    def api_port(self):
        return 18100 + self.number

    @property
    def gateway_port(self):
        return 18200 + self.number

    @property
    def api(self):
        return f"http://127.0.0.1:{self.api_port}/api/public/v1/"

    @property
    def credentials(self):
        return self.root / "secrets/airbyte-base.json"

    @property
    def gateway_credentials(self):
        return self.root / "secrets/airbyte-gateway.json"

    def environment(self):
        return {WORKER_ENV: str(self.number), "AIRBYTE_HARNESS_URL": self.api}

    @contextmanager
    def claim(self):
        # Setup, retirement and evaluation must all contend for the same slot.
        with (self.root / "worker.lock").open("a") as fd:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError(f"{self.name} is already in use") from None
            yield

    def check_node(self):
        raw = subprocess.check_output(
            ["docker", "inspect", "--type", "container", self.node], text=True, timeout=20
        )
        (info,) = json.loads(raw)
        mounts = {m["Destination"]: m["Source"] for m in info["Mounts"]}
        ports = info["NetworkSettings"]["Ports"]
        if not (
            info["State"]["Running"]
            and info["Config"]["Labels"].get("io.x-k8s.kind.cluster") == self.name
            and mounts.get("/var/local-path-provisioner") == str(self.root / "data")
            and ports.get("30081/tcp") == [{"HostIp": "127.0.0.1", "HostPort": str(self.api_port)}]
        ):
            raise RuntimeError(f"Unexpected container, storage or port for {self.name}")
        return info["Id"]

    def verify(self):
        ready = json.loads((self.root / "ready.json").read_text())
        if ready["node_id"] != self.check_node() or ready["api"] != self.api:
            raise RuntimeError(f"Reinitialize {self.name} before use")
        for p in (self.credentials, self.gateway_credentials):
            if p.is_symlink() or not p.is_file() or p.stat().st_mode & 0o077:
                raise RuntimeError(f"Missing or unsafe credentials for {self.name}")
        if self.storage.resolve(strict=True) != self.storage:
            raise RuntimeError(f"Unsafe storage path for {self.name}")


def current_worker():
    value = os.environ.get(WORKER_ENV)
    return None if value is None else GraderWorker(int(value))


def configured_workers():
    count = int(os.environ.get("ELT_GRADER_WORKERS", "0"))
    if not 0 <= count <= MAX_WORKERS:
        raise ValueError(f"ELT_GRADER_WORKERS must be in 0..{MAX_WORKERS}")
    return tuple(GraderWorker(i) for i in range(1, count + 1))


def available_worker(workers, active):
    occupied = {meta["grader_worker"] for _, meta in active.values()}
    return next((w for w in workers if w.number not in occupied), None)
