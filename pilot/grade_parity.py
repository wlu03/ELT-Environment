"""Exercise the actual dbt runner and mart comparison on an isolated, deterministic fixture."""

import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from elt_environment.airbyte_runtime import LOCAL_AIRBYTE_ROOT, airbyte_lease
from elt_environment.duckdb_grader import reward, run_dbt, stage_submission
from elt_environment.elt_bench_grader import compare_marts
from elt_environment.grader_worker import POOL, current_worker


def grade(root, barrier):
    worker = current_worker()
    if worker is None or worker.storage != LOCAL_AIRBYTE_ROOT:
        raise RuntimeError("A worker-local grading lock is required")
    attempt = root / worker.name
    attempt.mkdir()
    storage = attempt / "warehouse"
    storage.mkdir()
    acl = Path(".state/acl/bin/setfacl")
    subprocess.run([acl, "-m", "u:0:rwx", storage], check=True)
    files = {
        "elt/dbt_project.yml": "name: parity\nversion: '1.0.0'\nprofile: elt_environment\n",
        "elt/models/answer.sql": "select 42 as answer",
    }
    submission = attempt / "submission"
    project = stage_submission(files, submission)
    (attempt / "sort_key.json").write_text("{}")
    with airbyte_lease("elt-bench-grading.lock", worker.storage / attempt.name):
        entered = time.time()
        (attempt / "held").touch()
        until = time.monotonic() + 30
        while len(list(root.glob("*/held"))) < barrier:
            if time.monotonic() > until:
                raise RuntimeError("Unable to hold independent grading locks concurrently")
            time.sleep(0.1)
        run_dbt(storage, submission, project, "parallel-parity")
        scores = []
        for expected in (42, 41):
            gold = attempt / f"gold-{expected}"
            gold.mkdir()
            (gold / "answer.csv").write_text(f"answer\n{expected}\n")
            tables = compare_marts(storage, attempt, gold, "parity", attempt / f"result-{expected}")
            scores.append(reward(True, float(tables["answer"]["match"]))["reward"])
        result = {
            "worker": worker.number,
            "lock_entered": entered,
            "lock_exited": time.time(),
            "scores": scores,
        }
        print(json.dumps(result))


def exercise(workers):
    """The caller owns the selected workers' exclusive leases for the whole test."""

    def invoke(worker, dest, count):
        return json.loads(
            subprocess.check_output(
                [sys.executable, __file__, dest, str(count)],
                text=True,
                env=dict(os.environ, **worker.environment()),
                timeout=360,
            )
        )

    with tempfile.TemporaryDirectory(dir=POOL, prefix="parity-") as temp:
        dest = Path(temp)
        serial = dest / "serial"
        parallel = dest / "parallel"
        serial.mkdir()
        parallel.mkdir()
        reference = invoke(workers[0], serial, 1)
        with ThreadPoolExecutor(max_workers=len(workers)) as pool:
            results = list(pool.map(lambda worker: invoke(worker, parallel, len(workers)), workers))
        if reference["scores"] != [1.0, 0.5] or any(
            r["scores"] != reference["scores"] for r in results
        ):
            raise RuntimeError("Different serial and parallel fixture scores")
        overlap = min(r["lock_exited"] for r in results) - max(r["lock_entered"] for r in results)
        if overlap <= 0:
            raise RuntimeError("No simultaneous grading observed")
        return {"serial": reference, "parallel": results, "overlapping_seconds": overlap}


if __name__ == "__main__":
    grade(Path(sys.argv[1]), int(sys.argv[2]))
