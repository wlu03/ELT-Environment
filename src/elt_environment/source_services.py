"""Prepare source services, check readiness and batch fixture uploads."""

from __future__ import annotations

import json
import re
import subprocess
from functools import lru_cache
from pathlib import Path

from elt_taskgen.runtime.source_environment import SourceEnvironment, SourceEnvironmentError
from elt_taskgen.runtime.source_images import SOURCE_SERVICE_IMAGES


@lru_cache(maxsize=1)
def _docker_kernel() -> str:
    """Consult the engine, which may run in a Linux VM on another OS."""
    try:
        return subprocess.run(
            ["docker", "info", "--format", "{{.KernelVersion}}"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def mongo_environment(image: str) -> dict[str, str]:
    """Avoid the observed TCMalloc crash on affected LinuxKit VMs only.

    The pinned 8.2 image forces glibc.pthread.rseq=0. On LinuxKit 7.0.12
    this crashed mongod during bulk loads. Let glibc register rseq instead.
    https://github.com/docker-library/mongo/discussions/748
    """
    if image != SOURCE_SERVICE_IMAGES["elt-mongodb"] or not image.startswith("mongo:8.2@"):
        return {}
    match = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)-linuxkit(?:[-+].*)?", _docker_kernel())
    if match and (6, 19, 0) <= tuple(map(int, match.groups())) < (7, 0, 14):
        return {"GLIBC_TUNABLES": "glibc.pthread.rseq=1"}
    return {}


def configure_mongo(services: dict) -> None:
    service = services.get("elt-mongodb")
    if not service or not isinstance(service.get("environment", {}), dict):
        return
    for name, value in mongo_environment(service.get("image", "")).items():
        service.setdefault("environment", {}).setdefault(name, value)


@lru_cache(maxsize=1)
def supports_start_interval() -> bool:
    """Check both Docker Engine and the local Compose parser once per coordinator."""
    options = dict(capture_output=True, text=True, check=True, timeout=5)
    try:
        engine = subprocess.run(
            ["docker", "version", "--format", "{{.Server.Version}}"], **options
        ).stdout
        if int(engine.split(".")[0]) < 25:
            return False
        # An older plugin can reject or silently omit the new property.
        sample = {
            "image": "scratch",
            "healthcheck": {"test": ["CMD", "true"], "start_interval": "1s"},
        }
        parsed = subprocess.run(
            [
                "docker",
                "compose",
                "-p",
                "elt-check-health",
                "-f",
                "-",
                "config",
                "--format",
                "json",
            ],
            input=json.dumps({"services": {"probe": sample}}),
            **options,
        ).stdout
        return json.loads(parsed)["services"]["probe"]["healthcheck"]["start_interval"] == "1s"
    except (OSError, subprocess.SubprocessError, ValueError, TypeError, KeyError):
        return False


# The pinned service images include Bash, OpenSSL and the MongoDB database
# tools. Keep the original steady-state intervals, timeouts and retry counts.
# Check the actual status and body. TLS also verifies the CA and host name.
_REQUEST = r"printf 'GET /healthz HTTP/1.0\r\nHost: localhost\r\n\r\n'"
_RESPONSE = r"""awk 'NR == 1 && /^HTTP\/[0-9.]+ 200 / {ok=1} /^\{"status":"ok"\}$/ {body=1} END {exit !(ok && body)}'"""
_CHECK_API = f"exec 3<>/dev/tcp/127.0.0.1/5005; {_REQUEST} >&3; {_RESPONSE} <&3"
_CHECK_FILES = (
    f"{_REQUEST} | openssl s_client -quiet -ignore_unexpected_eof -connect 127.0.0.1:8443 "
    "-servername localhost -verify_hostname localhost -verify_return_error -CAfile /tls/ca.crt "
    f"| {_RESPONSE}"
)
# A primary read of the replica configuration is much cheaper than a fresh
# JavaScript shell. The shell still handles initial setup and failed reads.
_CHECK_MONGO = (
    "if test -e /tmp/elt-rs-ready; then "
    "timeout -k 1 2 mongoexport --quiet --uri='mongodb://127.0.0.1:27017/?replicaSet=rs0"
    "&serverSelectionTimeoutMS=650&connectTimeoutMS=500' --readPreference=primary "
    "--db=local --collection=system.replset --fields=_id --limit=1 "
    """| grep -Fx '{"_id":"rs0"}' && exit 0; fi; """
    'mongosh --quiet --eval "try { if (rs.status().myState !== 1) quit(1) } '
    "catch (e) { rs.initiate({_id:'rs0',members:[{_id:0,host:'elt-mongodb:27017'}]}); quit(1) }\""
    " && touch /tmp/elt-rs-ready"
)


def tune_healthchecks(services: dict) -> None:
    """Use fast probes on the known images while retaining failure and recovery timing."""
    fast_start = supports_start_interval()
    for name, service in services.items():
        health = service.get("healthcheck")
        if not health or name not in SOURCE_SERVICE_IMAGES:
            continue
        if service.get("image") != SOURCE_SERVICE_IMAGES[name]:
            continue
        if fast_start and "start_interval" not in health:
            health.update(start_interval="500ms", start_period="10s")
        if name == "elt-postgres":
            # During initialization a temporary server accepts only Unix sockets.
            health["test"] = [
                "CMD",
                "pg_isready",
                "-U",
                "postgres",
                "-d",
                "postgres",
                "-h",
                "127.0.0.1",
            ]
        elif name == "elt-mongodb":
            health["test"] = ["CMD-SHELL", _CHECK_MONGO]
        elif name in {"elt-api", "elt-files"}:
            command = _CHECK_API if name == "elt-api" else _CHECK_FILES
            health["test"] = ["CMD", "bash", "-eo", "pipefail", "-c", command]


def mount_input(service: dict, folder: Path, target: str) -> None:
    if folder.is_symlink() or not folder.is_dir():
        raise SourceEnvironmentError(f"invalid {folder.name} fixture directory")
    service.setdefault("volumes", []).append(
        {
            "type": "bind",
            "source": str(folder.resolve()),
            "target": target,
            "read_only": True,
            "bind": {"create_host_path": False},
        }
    )


def configure_generated(compose: dict, manifest: dict, rendered: Path) -> None:
    """Select services after the solver and source networks have been configured."""
    services = compose["services"]
    backends = {entry["backend"] for entry in manifest["tables"].values()}
    kinds = {
        "elt-postgres": "postgres",
        "elt-mongodb": "mongodb",
        "elt-localstack": "s3",
        "elt-api": "rest",
        "elt-files": "files",
    }
    if backends and backends <= set(kinds.values()):
        for name, kind in kinds.items():
            if kind in backends:
                continue
            if name == "elt-api" and "agent" in compose["networks"] and "files" not in backends:
                # One HTTP container must still create the internal solver network.
                continue
            services.pop(name, None)
    if "postgres" in backends and (rendered / "postgres").is_dir():
        mount_input(services["elt-postgres"], rendered / "postgres", "/bench-input")
    if "s3" in backends:
        for name in ("s3", "files"):
            if name in backends and (rendered / name).is_dir():
                mount_input(services["elt-localstack"], rendered / name, f"/bench-input/{name}")
    configure_mongo(services)
    tune_healthchecks(services)


class GeneratedSources(SourceEnvironment):
    """Batch validated PostgreSQL and S3 inputs for both development and hidden populations."""

    def _seed_postgres(self, runner, database, scripts):
        directory = self.rendered_root.resolve() / "postgres"
        if (
            any(path.parent != directory for path in scripts)
            or sum(len(path.name.encode()) + 14 for path in scripts) > 100_000
        ):
            return super()._seed_postgres(runner, database, scripts)
        runner.run(
            self._compose(
                "exec",
                "--no-TTY",
                "elt-postgres",
                "sh",
                "-eu",
                "-c",
                POSTGRES_IMPORT,
                "sh",
                database,
                *(f"/bench-input/{path.name}" for path in scripts),
            )
        )

    def _seed_s3(self, runner, uploads):
        root = self.rendered_root.resolve()
        objects = []
        for bucket, key, parts in uploads:
            paths = []
            for part in parts:
                relative = part.relative_to(root)
                if relative.parts[0] not in ("s3", "files") or part.is_symlink():
                    # A legacy layout may need the original stdin transport.
                    return super()._seed_s3(runner, uploads)
                paths.append(relative.as_posix())
            objects.append((bucket, key, paths[0] if len(paths) == 1 else paths))
        payload = json.dumps(objects)
        if len(payload) > 100_000:
            return super()._seed_s3(runner, uploads)
        runner.run(
            self._compose("exec", "--no-TTY", "elt-localstack", "python", "-c", S3_IMPORT, payload)
        )


# Pass each path as a distinct argument. Start a new psql session for each
# script, preserving the former error handling, order and session isolation.
POSTGRES_IMPORT = """\
db="$1"
shift
dropdb -U postgres --if-exists --force "$db"
createdb -U postgres "$db"
for file do
    psql -v ON_ERROR_STOP=1 -U postgres -d "$db" < "$file"
done
"""


# Runs inside the pinned LocalStack image, which includes boto3. Use only
# the loopback emulator, with the same region and dummy key as awslocal.
# upload_file preserves the default multipart boundaries of "awslocal s3 cp -".
S3_IMPORT = """\
import json, sys
import boto3

entries = json.loads(sys.argv[1])
s3 = boto3.client(
    "s3", endpoint_url="http://127.0.0.1:4566", region_name="us-east-1",
    aws_access_key_id="test", aws_secret_access_key="test",
)
existing = {b["Name"] for b in s3.list_buckets()["Buckets"]}
for bucket in sorted({b for b, key, path in entries}):
    if bucket in existing:
        # On a replay, reset only the task's own bucket, including stale keys.
        for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket):
            keys = [{"Key": obj["Key"]} for obj in page.get("Contents", [])]
            if keys:
                result = s3.delete_objects(Bucket=bucket, Delete={"Objects": keys})
                if result.get("Errors"):
                    raise RuntimeError("Could not reset fixture bucket")
        s3.delete_bucket(Bucket=bucket)
    s3.create_bucket(Bucket=bucket)
for bucket, key, path in entries:
    if isinstance(path, str):
        s3.upload_file("/bench-input/" + path, bucket, key)
    else:
        # One logical key may span several lexicographically ordered files.
        import shutil, tempfile
        with tempfile.SpooledTemporaryFile(max_size=4 << 20) as combined:
            for part in path:
                with open("/bench-input/" + part, "rb") as source:
                    shutil.copyfileobj(source, combined, 1 << 20)
            combined.seek(0)
            s3.upload_fileobj(combined, bucket, key)
"""
