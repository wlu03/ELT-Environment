"""Run offline source and grading regressions from the local benchmark assets."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import tempfile
from pathlib import Path

from compare import check_limits, compare_reference, load

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
TASKGEN = HERE.parents[1] / "ELT-taskgen/.venv/bin/python"
ENVIRONMENT = HERE.parent / ".venv/bin/python"


def reference(name):
    return json.loads((RESULTS / f"{name}.json").read_text())


def run(python, program, *arguments, stdout=None):
    return subprocess.run(
        [python, HERE / program, *arguments],
        cwd=HERE.parent,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        check=True,
        text=True,
        stdout=stdout,
    )


def ratio(raw):
    value = float(raw)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("expected a finite positive ratio")
    return value


def check_measurement(label, actual, reference, limit):
    if not all(math.isfinite(v) and v > 0 for v in (actual, reference)):
        raise ValueError(f"{label} must be finite and positive")
    if limit and actual > limit * reference:
        raise ValueError(f"{label} exceeds the specified limit")


def verify_services(max_time_ratio, max_memory_ratio):
    for service, name in (("s3", "localstack"), ("mongodb", "mongo-service")):
        saved = reference(name)
        memory = saved.get("memory_replay", saved)
        result = run(TASKGEN, "seed_services.py", service, "--runs", "1", stdout=subprocess.PIPE)
        actual = json.loads(result.stdout)
        for field in ("tasks", "inputs", "bytes", "documents", "sha256"):
            if actual.get(field) != saved.get(field):
                raise ValueError(f"{service} {field} changed")
        if actual.get("tcmalloc_release_rate") != memory.get("tcmalloc_release_rate"):
            raise ValueError(f"{service} allocator settings changed")
        for field in ("wall_s", "container_cpu_s", "container_peak_bytes"):
            limit = max_memory_ratio if field == "container_peak_bytes" else max_time_ratio
            baseline = memory if field == "container_peak_bytes" else saved
            check_measurement(
                f"{service} {field}", actual["after"][field], baseline["after"][field], limit
            )
        peak = actual["after"]["container_peak_bytes"] / 1e6
        print(f"{service}   {actual['inputs']} inputs   {peak:.0f} MB container peak", flush=True)

    saved = reference("health")
    result = run(TASKGEN, "service_health.py", "--runs", "1", stdout=subprocess.PIPE)
    actual = json.loads(result.stdout)
    if (actual["services"], actual["seconds"]) != (saved["services"], saved["seconds"]):
        raise ValueError("source health workload changed")
    for field in ("ready_s", "idle_cpu_s", "anon_bytes"):
        limit = max_memory_ratio if field == "anon_bytes" else max_time_ratio
        check_measurement(
            f"source health {field}", actual["after"][field], saved["after"][field], limit
        )


def verify_postgres(args):
    name = "postgres-bulk-service" if args.services else "postgres-bulk"
    saved = reference(name)
    options = ["--docker"] if args.services else ["--runs", "3"]
    result = run(
        TASKGEN,
        "postgres_bulk.py",
        "--reference",
        RESULTS / f"{name}.json",
        *options,
        stdout=subprocess.PIPE,
    )
    actual = json.loads(result.stdout)
    elapsed = ["stage_s"]
    cpu = ["stage_cpu_s"]
    if args.services:
        elapsed.append("wall_s")
        cpu.extend(("container_cpu_s", "docker_client_cpu_s"))
        check_measurement(
            "PostgreSQL peak",
            actual["bulk"]["container_peak_bytes"],
            saved["bulk"]["container_peak_bytes"],
            args.max_memory_ratio,
        )
    # Compare the complete preparation cost. The small staging step can overlap
    # unrelated host I/O and is much shorter than the database restore.
    for label, fields in (("elapsed", elapsed), ("CPU", cpu)):
        for field in fields:
            check_measurement(
                f"PostgreSQL {field}", actual["bulk"][field], saved["bulk"][field], None
            )
        check_measurement(
            f"PostgreSQL {label}",
            sum(actual["bulk"][field] for field in fields),
            sum(saved["bulk"][field] for field in fields),
            args.max_time_ratio,
        )
    print(f"PostgreSQL   {actual['tables']} tables   {actual['compressed']} compressed", flush=True)


def verify_binary(args):
    name = "mongo-binary-service" if args.services else "mongo-binary"
    saved = reference(name)
    options = ["--docker"] if args.services else []
    result = run(
        TASKGEN,
        "mongo_binary.py",
        "--reference",
        RESULTS / f"{name}.json",
        *options,
        stdout=subprocess.PIPE,
    )
    actual = json.loads(result.stdout)
    fields = ["stage_s", "stage_cpu_s"]
    if args.services:
        fields += ["wall_s", "container_cpu_s"]
    for field in fields:
        check_measurement(
            f"BSON {field}", actual["bson"][field], saved["bson"][field], args.max_time_ratio
        )
    check_measurement(
        "BSON peak RSS",
        actual["bson"]["peak_rss_bytes"],
        saved["bson"]["peak_rss_bytes"],
        args.max_memory_ratio,
    )
    print(
        f"BSON   {actual['documents']} documents"
        f"   {actual['bson']['staged_bytes'] / 1e6:.1f} MB staged",
        flush=True,
    )


def verify_mongo_cache(max_time_ratio):
    saved = reference("mongo-cache")
    result = run(
        TASKGEN,
        "mongo_cache.py",
        "--runs",
        "1",
        "--reference",
        RESULTS / "mongo-cache.json",
        stdout=subprocess.PIPE,
    )
    actual = json.loads(result.stdout)
    for mode in ("direct", "cold", "warm"):
        for field in ("wall_s", "cpu_s"):
            check_measurement(
                f"MongoDB {mode} {field}", actual[mode][field], saved[mode][field], max_time_ratio
            )
    print(
        f"MongoDB cache   {actual['collections']} collections"
        f"   {actual['warm']['wall_s']:.3f} s warm",
        flush=True,
    )


def verify_generated(args):
    for program, offline, live in (
        ("generated_services.py", "generated-inputs", "generated-localstack"),
        ("generated_postgres.py", "postgres-inputs", "generated-postgres"),
    ):
        options = ["--docker"] if args.generated_docker else []
        expected = reference(live if args.generated_docker else offline)
        plan = json.loads(run(TASKGEN, program, *options, stdout=subprocess.PIPE).stdout)
        if args.generated_docker:
            after = plan.pop("after_s")
            target = expected.pop("after_s")
            plan.pop("before_s")
            expected.pop("before_s")
            check_measurement(program, after, target, args.max_time_ratio)
        if plan != expected:
            raise ValueError(f"{program} fixture bytes, roster or commands changed")
        print(f"{program}   {plan['tasks']} tasks   {plan['populations']} populations", flush=True)
    saved = reference("startup-roster")
    result = run(
        ENVIRONMENT,
        "startup.py",
        "roster",
        "--runs",
        "3",
        "--reference",
        RESULTS / "startup-roster.json",
        stdout=subprocess.PIPE,
    )
    actual = json.loads(result.stdout)
    for field in ("wall_s", "cpu_s", "peak_rss_bytes"):
        limit = args.max_memory_ratio if field == "peak_rss_bytes" else args.max_time_ratio
        check_measurement(
            f"task discovery {field}", actual["after"][field], saved["after"][field], limit
        )
    inputs = run(
        TASKGEN,
        "agent_inputs.py",
        "--reference",
        RESULTS / "agent-inputs.json",
        stdout=subprocess.PIPE,
    )
    report = json.loads(inputs.stdout)
    total = report["original"]["tasks"] + report["generated"]["tasks"]
    print(f"Agent startup   {total} task workspaces", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--agents",
        action="store_true",
        help="Run both eight-client startup checks and synthetic four-population reward controls",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Check generated CSVs, PostgreSQL and MongoDB imports, caching and all 193 REST streams",
    )
    parser.add_argument(
        "--duckdb-export",
        metavar="IMAGE",
        help="Also check the full grading path against a local DuckDB Docker image",
    )
    parser.add_argument(
        "--services",
        action="store_true",
        help="Replay S3, PostgreSQL, MongoDB and idle checks in disposable local Docker containers",
    )
    parser.add_argument(
        "--generated-inputs",
        action="store_true",
        help="Check the generated 50-task roster, S3 payloads and PostgreSQL scripts",
    )
    parser.add_argument(
        "--generated-docker",
        action="store_true",
        help="Run the generated checks with full S3 read-back and PostgreSQL dumps in Docker",
    )
    parser.add_argument(
        "--max-time-ratio", type=ratio, help="Limit elapsed and CPU seconds relative to saved runs"
    )
    parser.add_argument(
        "--max-memory-ratio",
        type=ratio,
        help="Limit RSS and container memory relative to saved runs",
    )
    args = parser.parse_args()
    for python in (TASKGEN, ENVIRONMENT):
        if not python.is_file():
            parser.error(f"missing project interpreter {python}")
    limits = []
    if args.max_time_ratio:
        limits += [f"{field}={args.max_time_ratio}" for field in ("wall_s", "cpu_s")]
    if args.max_memory_ratio:
        limits.append(f"peak_rss_bytes={args.max_memory_ratio}")
    run(TASKGEN, "../runtime/elt_bench_evaluation.py", "--check")

    with tempfile.TemporaryDirectory(prefix="elt-regression-") as private:
        out = Path(private) / "results.jsonl"

        def verify(name, python, program, *parameters):
            with out.open("w") as stream:
                run(python, program, *parameters, stdout=stream)
            saved = reference(name)
            report = compare_reference(saved, load(out), saved["cases"])
            metrics = report["metrics"]
            if report.get("scope") == "shared":
                detail = f"{metrics['response_body_bytes']['after'] / 1e6:.1f} MB transferred"
            else:
                detail = (
                    f"{metrics['wall_s']['after']:.2f} s"
                    f"   {metrics['peak_rss_bytes']['after'] / 1e6:.0f} MB peak"
                )
            print(f"{name}   {report['cases']} cases   {detail}", flush=True)
            bounds = list(limits)
            if report["benchmark"] == "rest":
                bounds += ["connections=1", "response_body_bytes=1.1", "staged_bytes=1.1"]
            elif report["benchmark"] == "mongo":
                bounds += ["temporary_bytes=0"]
            check_limits(report, bounds)

        def rest(name, *parameters):
            verify(name, TASKGEN, "fixtures.py", *parameters)

        large = [
            arg for stream in reference("rest-large")["streams"] for arg in ("--stream", stream)
        ]
        rest("rest-large", *large)
        if args.full:
            run(TASKGEN, "generated_csv.py", "--cases", "100")
            # Keep the isolated large-stream smoke test above in both modes.
            all_streams = ["--all"] if limits else ["--all", "--in-process"]
            rest("rest", *all_streams)
            cache = Path(private) / "pages"
            rest("rest-cold", *all_streams, "--rest-cache", cache)
            rest("rest-warm", *all_streams, "--rest-cache", cache)
        verify(
            "mongo",
            TASKGEN,
            "fixtures.py",
            "--mongo",
            "--stream",
            "retails/partsupp",
            "--stream",
            "donor/projects",
        )
        verify(
            "marts",
            ENVIRONMENT,
            "marts.py",
            "--scenario",
            "shuffled",
            "--scenario",
            "short",
            "--scenario",
            "mutated",
        )
        if args.duckdb_export:
            verify("roundtrip", ENVIRONMENT, "marts.py", "--duckdb-export", args.duckdb_export)

    files = json.loads(run(ENVIRONMENT, "files.py", "--runs", "3", stdout=subprocess.PIPE).stdout)
    expected = reference("files")["after"]
    for field in (
        "files",
        "full_bytes",
        "trailers",
        "trailer_bytes",
        "revalidated_bytes",
        "connections",
        "sha256",
    ):
        if files[field] != expected[field]:
            raise ValueError(f"HTTPS {field} differs from the verified run")
    if (
        args.max_time_ratio
        and files["median_wall_s"] > args.max_time_ratio * expected["median_wall_s"]
    ):
        raise ValueError("HTTPS time exceeds the specified limit")
    print(f"HTTPS   {files['files']} files   {files['median_wall_s']:.3f} s")
    if args.generated_inputs or args.generated_docker:
        verify_generated(args)
    if args.agents:
        for report, flags in (("agent-session", []), ("agent-feedback", ["--agent-feedback"])):
            run(
                ENVIRONMENT,
                "agent_session.py",
                *flags,
                "--reference",
                RESULTS / f"{report}.json",
                stdout=subprocess.PIPE,
            )
            print(f"{report}   all clients verified", flush=True)
        rotation = run(ENVIRONMENT, "warehouse_mounts.py", stdout=subprocess.PIPE)
        reads = json.loads(rotation.stdout)["after"]["correct"]
        print(f"Warehouse rotation   {reads} current values verified", flush=True)
        run(
            ENVIRONMENT,
            "reward_isolation.py",
            "--reference",
            RESULTS / "reward-isolation.json",
            stdout=subprocess.PIPE,
        )
        print("Reward isolation   all controls verified", flush=True)
    if args.services:
        verify_services(args.max_time_ratio, args.max_memory_ratio)
    if args.full or args.services:
        verify_binary(args)
        verify_postgres(args)
    if args.full:
        verify_mongo_cache(args.max_time_ratio)
    print("All selected checks passed.")


if __name__ == "__main__":
    main()
