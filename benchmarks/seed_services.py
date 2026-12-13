"""Time Docker input and read-only mounts on disposable, networkless source services.

Use the taskgen environment and resident digest-pinned images. Neither a
running service nor Docker's socket is ever mounted in a container.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlsplit
from zipfile import ZipFile

from elt_taskgen.runtime.source_images import SOURCE_SERVICE_IMAGES

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "ELT-Environment/runtime"), str(ROOT / "ELT-Environment/src")]
from elt_bench_imports import import_commands  # noqa: E402
from elt_bench_sources import copy_member, load_task, read_yaml, write_records  # noqa: E402
from elt_environment.source_services import mongo_environment  # noqa: E402

CHECK_S3 = """\
import boto3, hashlib, json, sys
s3 = boto3.client("s3", endpoint_url="http://127.0.0.1:4566", region_name="us-east-1",
                  aws_access_key_id="test", aws_secret_access_key="test")
entries = json.loads(sys.argv[1])
for bucket in {b for b,k,p in entries}:
    stored = sorted(o["Key"] for o in s3.list_objects_v2(Bucket=bucket)["Contents"])
    if stored != sorted(k for b,k,p in entries if b == bucket):
        raise ValueError("S3 key inventory differs")
report = []
for bucket, key, relative in entries:
    obj = s3.get_object(Bucket=bucket, Key=key, ChecksumMode="ENABLED")
    digest = hashlib.sha256()
    for block in obj["Body"].iter_chunks(1<<20):
        digest.update(block)
    expected = hashlib.sha256()
    for part in ([relative] if isinstance(relative, str) else relative):
        with open("/bench-input/" + part, "rb") as f:
            for block in iter(lambda: f.read(1<<20), b""):
                expected.update(block)
    if expected.digest() != digest.digest():
        raise ValueError("object differs from archive")
    fields = ("Metadata", "ContentType", "ETag", "ContentEncoding", "StorageClass",
              "ChecksumSHA256", "ChecksumCRC32", "ChecksumType", "ContentLength")
    report.append([bucket, key, digest.hexdigest(), {k:obj.get(k) for k in fields}])
print(json.dumps(report, sort_keys=True))
"""
# This specific collection has no _id column. Ignore only generated ObjectIds
# and insertion order. Preserve BSON types, all other fields and duplicates.
CHECK_MONGO = r"""
mongoexport --db=bench --collection=partsupp --jsonFormat=canonical --quiet |
    sed -E 's/"_id":\{"\$oid":"[[:xdigit:]]+"\},//' |
    LC_ALL=C sort -S 40M | sha256sum
"""


def docker(*args, stdin=None, timeout=180):
    result = subprocess.run(
        ["docker", *args],
        stdin=stdin or subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout,
    )
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace")[-500:])
    return result.stdout


@contextmanager
def service(kind, directory, *, replica=False, stock_allocator=False, original_mount=False):
    if kind == "s3":
        image = SOURCE_SERVICE_IMAGES["elt-localstack"]
        config = [
            "-e",
            "SERVICES=s3",
            "-e",
            "DISABLE_EVENTS=1",
            "-e",
            "EAGER_SERVICE_LOADING=1",
            image,
        ]
        ready = ["curl", "-sf", "http://127.0.0.1:4566/_localstack/health"]
    elif kind == "postgres":
        image = SOURCE_SERVICE_IMAGES["elt-postgres"]
        config = ["-e", "POSTGRES_PASSWORD=testelt", image]
        ready = ["pg_isready", "-h", "127.0.0.1", "-U", "postgres", "-d", "postgres"]
    else:
        image = SOURCE_SERVICE_IMAGES["elt-mongodb"]
        config = [image, "--wiredTigerCacheSizeGB", "0.3", "--bind_ip", "127.0.0.1", "--quiet"]
        if replica:
            config = [
                image,
                "--replSet",
                "rs0",
                "--oplogSize",
                "256",
                "--wiredTigerCacheSizeGB",
                "0.4",
                "--bind_ip",
                "127.0.0.1",
                "--quiet",
            ]
        elif not stock_allocator:
            # Match the benchmark coordinator's memory return rate on both
            # transports. Keep the same 1,400 MiB cgroup limit for every run.
            config.extend(["--setParameter", "tcmallocReleaseRate=33554432"])
        for key, value in mongo_environment(image).items():
            config[:0] = ["--env", f"{key}={value}"]
        ready = ["mongosh", "--norc", "--quiet", "--eval", "db.adminCommand({ping:1}).ok"]
    container = (
        docker(
            "run",
            "--detach",
            "--pull=never",
            "--network",
            "none",
            "--memory=1400m",
            "--cpus=2",
            "--mount",
            f"type=bind,src={directory},dst={'/original' if original_mount else '/bench-input'},readonly",
            *config,
        )
        .decode()
        .strip()
    )
    if not re.fullmatch("[0-9a-f]{64}", container):
        raise RuntimeError("expected a disposable container ID")

    def execute(*command, stdin=None):
        # The multi-GB fixtures can take as long as a real seed.
        return docker(
            "exec",
            "-i",
            container,
            *command,
            stdin=stdin,
            timeout=900 if kind in ("mongodb", "postgres") else 180,
        )

    try:
        for _ in range(60):
            try:
                status = execute(*ready)
            except RuntimeError:
                status = None
            if status:
                if kind == "postgres" or (kind == "mongodb" and status.strip() == b"1"):
                    break
                if kind == "s3" and json.loads(status)["services"]["s3"] in (
                    "available",
                    "running",
                ):
                    break
            time.sleep(0.5)
        else:
            raise RuntimeError("source service did not become ready")
        yield execute
    except Exception as error:
        # Inspect our own container before removing it. Auto-removal used to
        # mask the original error if the server died during a transfer.
        try:
            state = docker(
                "inspect",
                "--format",
                "exit={{.State.ExitCode}} oom={{.State.OOMKilled}} running={{.State.Running}}",
                container,
            )
            error.add_note(f"{kind} {state.decode().strip()}")
            if kind == "mongodb" and b"running=false" in state:
                # Include event IDs for diagnosis without leaking any log text or data.
                events = []
                for line in docker("logs", "--tail", "100", container).splitlines():
                    try:
                        entry = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(entry, dict) and entry.get("s") in ("F", "E"):
                        events.append(entry.get("id"))
                if events:
                    error.add_note(f"MongoDB error event IDs {events[-8:]}")
        except (RuntimeError, subprocess.SubprocessError):
            pass
        raise
    finally:
        docker("rm", "-f", "-v", container)


def fixtures(kind, root):
    assets = ROOT / "ELT-Environment/.state/elt-bench-100/assets"
    bench = ROOT / "ELT-Bench"
    with ZipFile(assets / "data_db.zip") as database:
        if kind == "mongodb":
            path = root / kind / "partsupp.jsonl"
            with database.open("data/retails/partsupp.csv") as data:
                write_records(data, path, for_mongo=True)
            entry = {"backend": kind, "rendered_file": "mongodb/partsupp.jsonl"}
            yield {"database": "bench", "tables": {"partsupp": entry}}
            return
        upstream = read_yaml(bench / "setup/elt_snowflake.yaml")
        members = {name.casefold(): name for name in database.namelist()}
        for name in sorted(json.loads((bench / "evaluation/table.json").read_bytes())):
            task = load_task(bench, assets, name, upstream, {"elt-api": "localhost"})
            entries = {}
            for obj in task.config.get("aws_s3", {}).get("data", []):
                url = urlsplit(obj["path"])
                member = members[f"data/{name}{url.path}".casefold()]
                table = obj["table"]
                relative = Path("s3") / table
                file = Path(member).name
                copy_member(database, member, root / relative / file)
                entries[table] = dict(
                    backend="s3",
                    bucket=url.hostname,
                    object_key=url.path.lstrip("/"),
                    rendered_dir=str(relative),
                    rendered_parts_glob=file,
                )
            if entries:
                yield {"database": name, "tables": entries}
                for table in entries:
                    shutil.rmtree(root / kind / table)


def baseline(execute, commands, folder):
    """Reproduce the former data transfer, excluding Docker Compose argument parsing."""
    for service_name, *args in commands:
        if service_name == "elt-localstack":
            entries = json.loads(args[-1])
            for bucket in sorted({b for b, _, _ in entries}):
                execute(
                    "sh",
                    "-ceu",
                    'awslocal s3 rb "$1" --force >/dev/null 2>&1 || true; awslocal s3 mb "$1"',
                    "sh",
                    f"s3://{bucket}",
                )
            for bucket, key, relative in entries:
                with (folder / relative).open("rb") as stream:
                    execute("awslocal", "s3", "cp", "-", f"s3://{bucket}/{key}", stdin=stream)
        elif args[0] == "mongoimport":
            with (folder / Path(args[-1]).name).open("rb") as stream:
                execute(*args[:-2], stdin=stream)
        else:
            execute(*args)


def _time_import(execute, commands, folder, updated):
    def cpu():
        return int(execute("cat", "/sys/fs/cgroup/cpu.stat").splitlines()[0].split()[-1]) / 1e6

    before = cpu()
    previous = os.times()
    start = time.monotonic()
    if updated:
        for service_name, *args in commands:
            execute(*args)
    else:
        baseline(execute, commands, folder)
    elapsed = time.monotonic() - start
    current = os.times()
    return dict(
        wall_s=elapsed,
        docker_client_cpu_s=current.children_user
        + current.children_system
        - previous.children_user
        - previous.children_system,
        container_cpu_s=cpu() - before,
    )


def replica_trial(root, runs):
    """Alternate transports on the same writable single-node replica."""
    cases = [("retails/partsupp", 800000), ("donor/projects", 664098)]
    folder = root / "mongodb"
    folder.mkdir()
    order = [
        label
        for i in range(runs)
        for label in (("mount", "stdin") if i % 2 == 0 else ("stdin", "mount"))
    ]
    collections = {}
    with ZipFile(ROOT / "ELT-Environment/.state/elt-bench-100/assets/data_db.zip") as db:
        for stream, _ in cases:
            with db.open(f"data/{stream}.csv") as data:
                write_records(data, folder / f"{Path(stream).name}.jsonl", for_mongo=True)
    with service("mongodb", folder, replica=True) as execute:

        def shell(js):
            return execute("mongosh", "--norc", "--quiet", "--eval", js).strip()

        shell('rs.initiate({_id:"rs0",members:[{_id:0,host:"127.0.0.1:27017"}]})')
        for _ in range(30):
            if shell("db.hello().isWritablePrimary") == b"true":
                break
            time.sleep(0.3)
        else:
            raise RuntimeError("no writable primary")
        for stream, count in cases:
            name = Path(stream).name
            entry = {"backend": "mongodb", "rendered_file": f"mongodb/{name}.jsonl"}
            reset, command = import_commands(root, {"database": "bench", "tables": {name: entry}})
            records = {"mount": [], "stdin": []}
            hashes = set()
            for mode in order:
                execute(*reset[1:])
                measurement = _time_import(execute, [command], folder, mode == "mount")
                records[mode].append(measurement)
                observed = int(shell(f'db.getSiblingDB("bench").{name}.countDocuments({{}})'))
                if observed != count:
                    raise ValueError("unexpected document count")
                export = CHECK_MONGO.replace("collection=partsupp", "collection=" + name)
                digest = execute("bash", "-eo", "pipefail", "-c", export).split()[0].decode()
                hashes.add(digest)
                if len(hashes) != 1:
                    raise ValueError("canonical documents differ")
                print(name, mode, round(measurement["wall_s"], 3), file=sys.stderr, flush=True)
            collections[name] = dict(
                documents=count, sha256=digest, bytes=(folder / f"{name}.jsonl").stat().st_size
            )
            for mode, samples in records.items():
                collections[name][mode] = {
                    key: statistics.median(r[key] for r in samples) for key in samples[0]
                }
    return dict(benchmark="mongo_replica", runs=runs, order=order, collections=collections)


def trial(root, kind, updated, *, stock_allocator=False):
    folder = root / kind
    folder.mkdir()
    report = Counter()
    fingerprint = hashlib.sha256()
    with service(kind, folder, stock_allocator=stock_allocator) as execute:
        for manifest in fixtures(kind, root):
            commands = import_commands(root, manifest)
            report["tasks"] += 1
            report["inputs"] += len(manifest["tables"])
            report["bytes"] += sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())
            report.update(_time_import(execute, commands, folder, updated))
            if kind == "s3":
                fingerprint.update(execute("python", "-c", CHECK_S3, commands[-1][-1]))
            else:
                count = execute(
                    "mongosh",
                    "--norc",
                    "--quiet",
                    "--eval",
                    'db.getSiblingDB("bench").partsupp.countDocuments({})',
                )
                report["documents"] = int(count.strip())
                if report["documents"] != 800000:
                    raise ValueError("unexpected document count")
                fingerprint.update(execute("bash", "-eo", "pipefail", "-c", CHECK_MONGO))
        report["container_peak_bytes"] = int(execute("cat", "/sys/fs/cgroup/memory.peak"))
    return dict(report, sha256=fingerprint.hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("service", choices=("s3", "mongodb", "replica"))
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument(
        "--stock-allocator",
        action="store_true",
        help="For standalone MongoDB omit the coordinator's memory return setting",
    )
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("runs must be positive")
    if args.stock_allocator and args.service != "mongodb":
        parser.error("--stock-allocator applies only to standalone MongoDB")
    if args.service == "replica":
        with tempfile.TemporaryDirectory() as private:
            print(json.dumps(replica_trial(Path(private), args.runs), indent=2))
        return
    samples = {"before": [], "after": []}
    metrics = ("wall_s", "docker_client_cpu_s", "container_cpu_s", "container_peak_bytes")
    reference = None
    for run in range(args.runs):
        for label in list(samples) if run % 2 == 0 else list(reversed(samples)):
            with tempfile.TemporaryDirectory() as private:
                data = trial(
                    Path(private),
                    args.service,
                    label == "after",
                    stock_allocator=args.stock_allocator,
                )
            values = {name: data.pop(name) for name in metrics}
            if reference is not None and reference != data:
                raise ValueError("source contents or output changed")
            reference = data
            samples[label].append(values)
            print(
                f"{args.service} {run + 1} {label} {values['wall_s']:.2f} seconds",
                file=sys.stderr,
                flush=True,
            )
    summary = {
        label: {k: statistics.median(row[k] for row in rows) for k in metrics}
        for label, rows in samples.items()
    }
    if args.service == "mongodb":
        reference["tcmalloc_release_rate"] = None if args.stock_allocator else 33554432
    print(
        json.dumps(
            dict(benchmark=args.service + "_service", runs=args.runs, **reference, **summary),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
