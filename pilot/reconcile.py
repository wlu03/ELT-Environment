"""Quarantine the preflight logging fault only. Never replace a valid failed run."""

from pathlib import Path
import fcntl, json, subprocess, sys
from run import root, read, write


def reconcile():
    manifest = read(root / "manifest.json")
    prior = manifest["execution_commit"]
    if prior != "e7bec56e8a4845e27a23caacb32e7ecb8d658bac":
        raise ValueError("This correction only applies to the initial preflight")
    stage = root / "validation/attempts" / prior
    stage.mkdir(parents=True, exist_ok=True)
    write(stage / "manifest.json", manifest, True)
    write(stage / "experiment_status.json", read(root / "experiment_status.json"), True)
    for a, t in manifest["preflight"]:
        d = root / "trajectories" / a / t / "repeat-01"
        logs = list(d.glob("evaluation/*/*/probe.log"))
        if not logs:
            continue
        log = logs[0].read_text(errors="replace")
        # Traceback source text can change after a deployment. Match the original function and line too.
        submission_logger = "files.json" in log or 'env.py", line 266, in _grade_workspace' in log
        if "NameError: name 'json' is not defined" not in log or not submission_logger:
            continue
        r = read(d / "result.json")
        if r["status"] in ("context_length_exceeded", "max_turns_exceeded", "timeout"):
            # The run reached a terminal outcome before the logger fault. Never resample it.
            write(stage / (a + "-" + t + "-post-terminal.json"),
                  dict(status=r["status"], secondary="submission logging failed after termination",
                       task_id=t, harness=a, counted=True, rerun=False), True)
            continue
        target = stage / a / t / "repeat-01"
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            raise FileExistsError(target)
        d.rename(target)
        write(
            target / "invalidation.json",
            dict(
                status="logging_failure",
                original=r["status"],
                cause="Missing json import in preflight submission logging prevented grading",
                disposition="Debug attempt excluded from final count. Preserve traces and run one valid attempt.",
            ),
            True,
        )
        print("Archived pre-grading logger failure", a, t)
    manifest["initial_preflight_commit"] = prior
    manifest["execution_commit"] = None
    write(root / "manifest.json", manifest)
    gate = read(root / "validation/logging_validation.json")
    gate.update(preflight_cap=5, pause_after=11, submission_regression_test=True)
    write(root / "validation/logging_validation.json", gate)


if __name__ == "__main__":
    with (root / ".queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        reconcile()
