"""Start with pilot/host.sh python pilot/run.py. Only run the frozen matrix."""

import csv, fcntl, hashlib, json, os, shutil, subprocess, sys, time, uuid
from pathlib import Path
import psutil
from elt_environment.pilot_trace import redact
from elt_environment.grader_worker import WORKER_ENV, configured_workers, available_worker

workers = configured_workers()
if WORKER_ENV in os.environ:
    raise ValueError("Configure ELT_GRADER_WORKERS on the queue, not an individual worker")
root = Path(os.getenv("ELT_PILOT_RESULTS", "results/harness-tax-wosum/pilot/after")).resolve()
study = Path(".state/study").resolve()
GiB = 1024**3
reserve = max(4 * GiB, psutil.virtual_memory().total * 0.10)


def read(p):
    return json.loads(p.read_text())


def rows(path):
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text().splitlines() if l]


def write(path, data, exclusive=False):
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    if exclusive and path.exists():
        raise FileExistsError(path)
    tmp.replace(path)


def append(name, row):
    file = root / "resource_usage" / (name + ".csv")
    header = not file.exists()
    with file.open("a") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if header:
            w.writeheader()
        w.writerow(row)


def docker(*args):
    return subprocess.check_output(["docker", *args], text=True, timeout=30).strip()


def check():
    from elt_environment.runner import agent_image, AgentConfig
    import socket

    manifest = read(root / "manifest.json")
    matrix = manifest["preflight"] + manifest["remaining"]
    ids = [x["task_id"] for x in read(root / "task_selection.json")["selected"]]
    assert len(matrix) == 110 and set(map(tuple, matrix)) == {
        (a, t) for a in manifest["harnesses"] for t in ids
    }
    assert (
        hashlib.sha256((root / "task_selection.json").read_bytes()).hexdigest()
        == manifest["selection_sha256"]
    )
    assert os.environ["ELT_PILOT_MODEL"] == "thinkingmachines/Inkling-2-Mini:peft:65536:free"
    from connectors import versions

    errors = []
    for worker in workers or (None,):
        if worker:
            from worker_graders import health
            health(worker)
        node = docker(
            "exec", worker.node if worker else "airbyte-abctl-control-plane", "ctr", "-n", "k8s.io", "images", "ls", "-q"
        ).splitlines()
        for img in (
            "local/elt-pilot-file:0.6.0-ca-temporal1",
            "local/elt-destination-duckdb:0.6.0-state-alias-bounded-v4",
            "local/elt-source-postgres:3.8.5-bounded-fetch",
        ):
            if not any(i.removeprefix("docker.io/") == img for i in node):
                errors.append(img)
        for port in ((worker.api_port, worker.gateway_port) if worker else (8000, 8006)):
            try:
                socket.create_connection(("localhost", port), 3).close()
            except OSError:
                errors.append(f"localhost:{port}")
        if any(c["installed"] != c["required"] for c in versions(worker=worker).values()):
            raise SystemExit("Connector version mismatch")
    for agent in manifest["harnesses"]:
        cfg = AgentConfig(agent=agent)
        image = agent_image(cfg, "duckdb")
        if not docker("images", "-q", image):
            errors.append(image)
    if errors:
        raise SystemExit("Missing pilot dependencies: " + ", ".join(sorted(set(errors))))
    if "--check" in sys.argv:
        return
    gate = read(root / "validation/logging_validation.json")
    if manifest.get("experiment_version") != "after" or not manifest.get("explicit_finish"):
        raise SystemExit("Explicit-finish runs require a separate after matrix")
    if not gate.get("ready_for_preflight"):
        raise SystemExit("Instrumentation gate pending")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if manifest["execution_commit"] not in (None, commit):
        raise RuntimeError("Execution commit changed")
    subprocess.run(["git", "diff", "--quiet", "HEAD"], check=True)
    mode = "per-worker" if workers else "shared"
    prior_mode = manifest.get("grading_mode", "shared" if manifest["execution_commit"] else mode)
    if prior_mode != mode or (workers and not manifest.get("grading_mode") and
                               any(root.glob("trajectories/*/*/repeat-01/metadata.json"))):
        raise RuntimeError("Cannot mix shared and worker-local grading in one matrix")
    manifest.update(execution_commit=commit, grading_mode=mode, grader_workers=len(workers))
    write(root / "manifest.json", manifest)
    schedule(manifest)


def result(folder, code):
    trace = rows(folder / "trajectory.jsonl")
    statuses = [e["status"] for e in trace if isinstance(e.get("status"), str)]
    summary = list((folder / "evaluation" / "inkling-mini").glob("*/summary.json"))
    measured = read(summary[0]) if summary else {}
    reason = str(measured.get("discard_reasons_by_task", {})).lower()
    errors = (folder / "stderr.log").read_text(errors="replace").lower() + " " + reason
    for probe in (folder / "evaluation").glob("*/*/probe.log"):
        errors += " " + probe.read_text(errors="replace").lower()
    if (
        (folder / "logging_failure").exists()
        or "pilot_trace.py" in errors
        and "traceback" in errors
    ):
        return "logging_failure"
    if any(e.get("kind") == "summarization" for e in rows(folder / "context_events.jsonl")):
        return "unexpected_summarization"
    if statuses:
        return statuses[-1]
    if "agent_worker_failed" in reason and (folder / "worker.jsonl").exists():
        if "LLMTimeoutError: litellm.Timeout: LLM hard timeout" in (folder / "worker.jsonl").read_text(errors="replace"):
            return "timeout"
    if "provider_request_unsupported" in reason and len(rows(folder / "token_usage.jsonl")) == 100:
        requests = rows(folder / "model_requests.jsonl")
        if requests and requests[-1].get("body", {}).get("tool_choice") == "none":
            return "max_turns_exceeded"
    if "out of memory" in errors or "oomkilled" in errors:
        return "out_of_memory"
    if (
        "rate_limit" in errors
        or "rate limit exceeded" in errors
        or any(e.get("status") == 429 for e in trace)
    ):
        return "rate_limited"
    if "timeout" in reason or "timed out" in errors:
        return "timeout"
    if "docker" in reason or "container" in reason or "docker.errors." in errors:
        return "container_failure"
    if any(e.get("stage") == "sampling_error" for e in trace):
        return "model_api_failure"
    if code or not measured or measured.get("groups_discarded"):
        return "harness_implementation_failure"
    if not rows(folder / "token_usage.jsonl"):
        return "logging_failure"
    return "success" if measured.get("full_reward_rate") == 1 else "incorrect_submission"


def launch(pair, folder, grader=None):
    a, t = pair
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "submission").mkdir()
    for stream in "trajectory reasoning messages model_requests model_responses tool_calls tool_outputs context_metrics context_events token_usage resource_usage".split():
        (folder / (stream + ".jsonl")).touch()
    ns = "pw" + uuid.uuid4().hex[:10]
    worker = {"swe": "swe", "openhands": "openhands-1.66.0"}.get(a, "workers")
    cmd = [
        sys.executable,
        "runtime/elt_bench_evaluation.py",
        "--agent",
        a,
        "--bench",
        str(study / "ELT-Bench"),
        "--agent-python",
        str(Path.cwd() / ".state" / worker / "bin/python"),
        "--model",
        "inkling-mini",
        "--parallel-with-generated",
        "--runtime-namespace",
        ns,
        "--task-id",
        t,
        "--output",
        str(folder / "evaluation"),
    ]
    env = dict(os.environ, ELT_PILOT_TRACE=str(folder), ELT_PILOT_EXPLICIT_FINISH="1")
    if grader:
        env.update(grader.environment())
    with (folder / "stdout.log").open("x") as out, (folder / "stderr.log").open("x") as err:
        proc = subprocess.Popen(
            cmd, env=env, stdout=out, stderr=err
        )
    meta = dict(
        harness=a,
        task_id=t,
        namespace=ns,
        pid=proc.pid,
        command=cmd,
        started=time.time(),
        peak_ram=0,
    )
    if grader:
        meta.update(grader_worker=grader.number, grader_node=grader.node)
    write(folder / "metadata.json", meta, True)
    return proc, meta


def monitor(folder, meta):
    names = ["elt-bench-rerun-" + meta["namespace"]]
    if "solver" not in meta:
        for e in rows(folder / "trajectory.jsonl"):
            if e.get("container"):
                meta["solver"] = e["container"]
                break
    if meta.get("solver"):
        names.append(meta["solver"].rsplit("-", 1)[0])
    containers = []
    for row in docker("ps", "--no-trunc", "--format", "{{.ID}} {{.Names}}").splitlines():
        cid, name = row.split()
        if name != meta.get("grader_node") and not name.startswith(tuple(names)):
            continue
        path = Path("/sys/fs/cgroup/system.slice") / f"docker-{cid}.scope"
        try:
            ram = int((path / "memory.current").read_text())
            if name == meta.get("grader_node"):
                # The node outlives this attempt. Do not assign its lifetime peak to every run.
                peak = meta["grader_peak_sampled_bytes"] = max(meta.get("grader_peak_sampled_bytes", 0), ram)
            else:
                peak = (
                    int((path / "memory.peak").read_text()) if (path / "memory.peak").exists() else ram
                )
            cpu = int((path / "cpu.stat").read_text().split()[1])
        except OSError:
            continue
        sample = dict(
            timestamp=time.time(),
            namespace=meta["namespace"],
            container=cid,
            name=name,
            ram_bytes=ram,
            peak_bytes=peak,
            cpu_usec=cpu,
        )
        containers.append(sample)
        append("container_metrics", sample)
    meta["peak_ram"] = max(meta["peak_ram"], sum(c["peak_bytes"] for c in containers))
    if "grader_node" in meta:
        task_peak = sum(c["peak_bytes"] for c in containers if c["name"] != meta["grader_node"])
        meta["task_peak_bytes"] = max(meta.get("task_peak_bytes", 0), task_peak)
    with (folder / "resource_usage.jsonl").open("a") as f:
        f.write(json.dumps(dict(timestamp=time.time(), containers=containers)) + "\n")


def disk_pressure():
    return shutil.disk_usage("/").free < 9 * GiB


def worker_capacity(cap, slots, pressure=Path("/proc/pressure/io")):
    """Limit new admissions during sustained system-wide I/O stalls. Never cancel active tasks."""
    if not slots:
        return cap
    cap = min(cap, len(slots))
    try:
        for line in pressure.read_text().splitlines():
            if line.startswith("full "):
                fields = dict(field.split("=", 1) for field in line.split()[1:])
                if float(fields["avg60"]) >= 10:
                    return min(cap, 1)
    except (OSError, ValueError, KeyError):
        pass  # The normal load, free disk and RAM checks still run without Linux PSI.
    return cap


def schedule(manifest):
    host_log = root / "resource_usage/host_metrics.csv"
    start = time.time()
    peak = 0
    if host_log.exists():
        with host_log.open() as f:
            total = psutil.virtual_memory().total
            for prior in csv.DictReader(f):
                start = min(start, float(prior["timestamp"]))
                peak = max(peak, total - int(prior["ram_available"]))
    matrix = manifest["preflight"] + manifest["remaining"]
    paths = {(a, t): root / "trajectories" / a / t / "repeat-01" for a, t in matrix}
    active = {}
    done = {}
    halt = False
    for k, p in paths.items():
        if (p / "result.json").exists():
            done[k] = read(p / "result.json")
        elif p.exists():
            raise SystemExit(f"Interrupted attempt needs reconciliation: {p}")
    while True:
        for k, (proc, m) in list(active.items()):
            p = paths[k]
            try:
                monitor(p, m)
            except (subprocess.SubprocessError, OSError) as exc:
                with (p / "resource_usage.jsonl").open("a") as log:
                    log.write(
                        json.dumps(
                            {
                                "timestamp": time.time(),
                                "containers": [],
                                "unavailable": type(exc).__name__,
                            }
                        )
                        + "\n"
                    )
            if proc.poll() is None:
                continue
            status = result(p, proc.returncode)
            for log in ("stdout.log", "stderr.log"):
                f = p / log
                f.write_text(redact(f.read_text(errors="replace")))
            done[k] = dict(
                m, status=status, seconds=time.time() - m["started"], exit_code=proc.returncode
            )
            write(p / "result.json", done[k], True)
            del active[k]
            if (
                status in ("logging_failure", "out_of_memory")
                or (status == "unexpected_summarization" and not any(
                    ev.get("stage") == "blocked_compaction" for ev in rows(p / "trajectory.jsonl")
                ))
                or not (p / "token_usage.jsonl").stat().st_size
            ):
                halt = True
        vm = psutil.virtual_memory()
        peak = max(peak, vm.total - vm.available)
        preflight = len(done) < 11
        gate = read(root / "validation/logging_validation.json")
        cap = gate.get("preflight_cap", 1) if preflight else gate.get("validated_capacity", 0)
        cap = worker_capacity(cap, workers)
        if cap and (
            vm.available < reserve + 12 * GiB
            or disk_pressure()
            or psutil.getloadavg()[0] > 1.25 * len(os.sched_getaffinity(0))
        ):
            cap = max(1, cap // 2)
        if preflight:
            cap = min(cap, 11 - len(done))
        if len(done) >= gate.get("pause_after", 110):
            halt = True
        if not cap:
            halt = True
        pending = [k for k in paths if k not in done and k not in active]
        available = vm.available - reserve
        disk = shutil.disk_usage("/").free
        # Warm control planes are already included in vm.available.
        cost = {
            a: max([r.get("task_peak_bytes", r["peak_ram"]) for r in done.values()
                    if r["harness"] == a] + [6 * GiB]) * 1.25
            for a in manifest["harnesses"]
        }
        if (
            pending
            and not halt
            and len(active) < cap
            and available > sum(cost[k[0]] for k in active) + cost[pending[0][0]]
            and disk > 8 * GiB
            and shutil.disk_usage(root).free > 10 * GiB
        ):
            k = pending.pop(0)
            grader = available_worker(workers, active) if workers else None
            if workers and grader is None:
                raise RuntimeError("No unassigned grader. Refusing shared fallback.")
            active[k] = launch(k, paths[k], grader)
        successes = sum(r["status"] == "success" for r in done.values())
        elapsed = time.time() - start
        state = dict(
            planned=110,
            pending=len(pending),
            running=len(active),
            completed=len(done),
            successful=successes,
            failed=len(done) - successes,
            context_overflows=sum(r["status"] == "context_length_exceeded" for r in done.values()),
            unexpected_summarizations=sum(
                r["status"] == "unexpected_summarization" for r in done.values()
            ),
            current_concurrency=len(active),
            current_ram_gib=(vm.total - vm.available) / GiB,
            peak_ram_gib=peak / GiB,
            elapsed_seconds=elapsed,
            estimated_remaining_seconds=(110 - len(done))
            * sum(r["seconds"] for r in done.values())
            / len(done)
            / max(1, cap or 0)
            if done and (not halt or len(done) == 110)
            else None,
            state="complete" if len(done) == 110 else "paused" if halt else "running",
        )
        write(root / "experiment_status.json", state)
        append(
            "host_metrics",
            dict(
                timestamp=time.time(),
                ram_available=vm.available,
                cpu_pct=psutil.cpu_percent(),
                docker_disk_free=disk,
            ),
        )
        append(
            "concurrency_history",
            dict(timestamp=time.time(), active=len(active), cap=cap, reserve=reserve, halt=halt),
        )
        if not active and (halt or not pending):
            break
        time.sleep(3)


if __name__ == "__main__":
    with (root / ".queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check()
