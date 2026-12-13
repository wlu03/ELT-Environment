"""Measure five idle fixture services and optional failure and recovery delays."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path
from uuid import uuid4

import yaml
from elt_taskgen.runtime import source_server
from elt_taskgen.runtime.source_environment import _compose_document
from elt_taskgen.runtime.source_images import SOURCE_SERVICE_IMAGES

from seed_services import docker
from elt_environment.source_services import (
    configure_mongo,
    supports_start_interval,
    tune_healthchecks,
)


def snapshot(ids):
    values = {}
    for identifier in ids:
        stats = docker(
            "exec", identifier, "cat", "/sys/fs/cgroup/cpu.stat", "/sys/fs/cgroup/memory.stat"
        )
        fields = {name: int(count) for name, count in (line.split() for line in stats.splitlines())}
        values[identifier] = (fields[b"usage_usec"] / 1e6, fields[b"anon"])
    return values


def trial(updated, seconds):
    with tempfile.TemporaryDirectory() as private:
        root = Path(private)
        path = root / "compose.yaml"
        data = root / "rendered"
        data.mkdir()
        manifest = root / "manifest.json"
        manifest.write_text('{"database":"bench","tables":{}}')
        name = "elt-health-" + uuid4().hex[:14]
        config = _compose_document(
            rendered_root=data,
            manifest_path=manifest,
            server_script=Path(source_server.__file__),
            network=name + "-internal",
        )
        config["networks"]["default"]["internal"] = True
        for service, settings in config["services"].items():
            settings.update(
                mem_limit={"elt-mongodb": "1050m", "elt-localstack": "740m"}.get(service, "300m"),
                cpus=1.2,
            )
            if service == "elt-mongodb":
                settings["command"].extend(
                    [
                        "--wiredTigerCacheSizeGB",
                        "0.3",
                        "--setParameter",
                        "tcmallocReleaseRate=33554432",
                    ]
                )
            if service == "elt-localstack":
                settings["environment"]["DISABLE_EVENTS"] = "1"
        configure_mongo(config["services"])
        if updated:
            tune_healthchecks(config["services"])
        path.write_text(yaml.safe_dump(config))
        command = ["compose", "-p", name, "-f", str(path)]
        try:
            start = time.monotonic()
            docker(*command, "up", "-d", "--wait", "--wait-timeout", "120", "--pull", "never")
            ready = time.monotonic() - start
            ids = docker(*command, "ps", "-q").decode().splitlines()
            names = (
                docker(
                    "inspect",
                    "--format",
                    '{{index .Config.Labels "com.docker.compose.service"}}',
                    *ids,
                )
                .decode()
                .splitlines()
            )
            if len(ids) != 5 or set(names) != set(config["services"]):
                raise ValueError("source stack changed")
            time.sleep(4)
            start = time.monotonic()
            old = snapshot(ids)
            time.sleep(max(0, seconds - (time.monotonic() - start)))
            new = snapshot(ids)
            states = docker("inspect", "--format", "{{.State.Health.Status}}", *ids).splitlines()
            if states != [b"healthy"] * 5:
                raise ValueError("a source did not remain healthy")
            cpu = {label: new[uid][0] - old[uid][0] for label, uid in zip(names, ids, strict=True)}
            return dict(
                ready_s=ready,
                idle_cpu_s=sum(cpu.values()),
                anon_bytes=sum(item[1] for item in new.values()),
                **{label + "_cpu_s": elapsed for label, elapsed in cpu.items()},
            )
        finally:
            docker(*command, "down", "--volumes", "--timeout", "3")


def outage():
    # A marker controls an otherwise identical probe in two test containers.
    # The interval is measured from just after both become healthy.
    with tempfile.TemporaryDirectory() as private:
        marker = Path(private) / "ready"
        marker.touch()
        base = dict(
            test=["CMD-SHELL", "test -f /probe/ready"], interval="2s", timeout="5s", retries=30
        )
        tuned = base.copy()
        tune_healthchecks(
            {"elt-api": {"image": SOURCE_SERVICE_IMAGES["elt-api"], "healthcheck": tuned}}
        )
        tuned["test"] = base["test"]
        services = []
        try:
            for check in (base, tuned):
                args = [
                    "run",
                    "-d",
                    "--rm",
                    "--pull=never",
                    "--network",
                    "none",
                    "--read-only",
                    "--cpus=0.2",
                    "--memory=72m",
                    "--mount",
                    f"type=bind,src={private},dst=/probe,readonly",
                    "--health-cmd",
                    check["test"][1],
                ]
                for key, value in check.items():
                    if key != "test":
                        args.extend(["--health-" + key.replace("_", "-"), str(value)])
                uid = (
                    docker(*args, "--entrypoint", "sleep", SOURCE_SERVICE_IMAGES["elt-api"], "240")
                    .decode()
                    .strip()
                )
                services.append(uid)

            def delays(target):
                started = time.monotonic()
                result = {}
                while len(result) < 2:
                    statuses = (
                        docker("inspect", "--format", "{{.State.Health.Status}}", *services)
                        .decode()
                        .splitlines()
                    )
                    elapsed = time.monotonic() - started
                    if elapsed > 100:
                        raise TimeoutError(target)
                    for name, status in zip(("before", "after"), statuses, strict=True):
                        if status == target:
                            result.setdefault(name, elapsed)
                    if len(result) < 2:
                        time.sleep(0.5)
                return result

            delays("healthy")
            marker.unlink()
            failure = delays("unhealthy")
            marker.touch()
            return dict(failure_s=failure, recovery_s=delays("healthy"))
        finally:
            if services:
                docker("rm", "-f", *services)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--seconds", type=int, default=65)
    parser.add_argument("--outage", action="store_true")
    args = parser.parse_args()
    if args.runs < 1 or args.seconds < 30:
        parser.error("choose at least one run and a window of 30 seconds or more")
    if not supports_start_interval():
        parser.error("Docker Engine and Compose must support start_interval")
    results = {"before": [], "after": []}
    for index in range(args.runs):
        for label in list(results) if index % 2 == 0 else list(reversed(results)):
            row = trial(label == "after", args.seconds)
            results[label].append(row)
            print(
                label,
                index + 1,
                "ready",
                round(row["ready_s"], 2),
                "idle CPU",
                round(row["idle_cpu_s"], 3),
                file=sys.stderr,
                flush=True,
            )
    summary = {
        label: {k: statistics.median(r[k] for r in rows) for k in rows[0]}
        for label, rows in results.items()
    }
    if args.outage:
        summary["outage"] = outage()
    print(
        json.dumps(
            dict(
                benchmark="source_health",
                runs=args.runs,
                seconds=args.seconds,
                services=5,
                **summary,
            ),
            indent=2,
        )
    )
