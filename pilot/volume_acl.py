"""Grant each pilot DuckDB writer access to the attempt's file without changing its contents."""

import json
import os
import re
import stat
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from elt_environment.grader_worker import GraderWorker

host = Path.home() / ".airbyte/abctl/data/elt-environment-duckdb"
out = Path(os.getenv("ELT_PILOT_RESULTS", "results/harness-tax-wosum/pilot/after"))
single = os.getenv("ELT_COMPARISON_META")
seen = set()
while True:
    for meta in ([Path(single)] if single else (out / "trajectories").glob("*/*/repeat-01/metadata.json")):
        if (meta.parent / "result.json").exists():
            continue

        record = json.loads(meta.read_text())
        ns = record["namespace"]
        if not re.fullmatch("pw[0-9a-f]{10}", ns):
            continue
        slot = record.get("grader_worker")
        base = GraderWorker(slot).storage if slot else host
        path = base / ("elt-bench-rerun-" + ns)
        if path.is_symlink() or not path.is_dir() or path.stat().st_uid != os.getuid():
            continue
        for d in path.iterdir():
            try:
                if (
                    not d.name.startswith("elt-")
                    or d.is_symlink()
                    or not d.is_dir()
                    or d.stat().st_uid != os.getuid()
                ):
                    continue
                if d not in seen:
                    subprocess.run(
                        [
                            ".state/acl/bin/setfacl",
                            "-P",
                            "-m",
                            "u:0:rwx,u:1000:rwx,d:u:0:rwx,d:u:1000:rwx",
                            str(d),
                        ],
                        check=True,
                    )
                    seen.add(d)
                file = d / "warehouse.duckdb"
                if file.exists() and not file.is_symlink() and file.is_file():
                    s = file.lstat()
                    if s.st_uid in (0, 1000) and s.st_nlink == 1 and not s.st_mode & stat.S_IWGRP:
                        subprocess.run(
                            [
                                "sudo",
                                "-n",
                                str(Path(".state/acl/bin/setfacl").resolve()),
                                "-P",
                                "-m",
                                "u:0:rw,u:1000:rw",
                                str(file),
                            ],
                            check=True,
                        )
                        print(time.time(), ns, d.name, "writer ACL", flush=True)
            except (OSError, subprocess.CalledProcessError) as exc:
                print(type(exc).__name__, flush=True)
    if single:
        if os.getppid() == 1 or (Path(single).parent / "result.json").exists():
            break
    elif json.loads((out / "experiment_status.json").read_text())["state"] == "complete":
        break
    time.sleep(1)
