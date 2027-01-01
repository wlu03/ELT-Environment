"""One isolated ELT-Bench attempt using the study's native solver and grader."""

import argparse
import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path


def command(args, namespace):
    worker = {"swe": "swe", "openhands": "openhands-1.66.0"}.get(args.agent, "workers")
    return [
        sys.executable,
        "-Bu",
        "runtime/elt_bench_evaluation.py",
        "--bench",
        str(Path(".state/study/ELT-Bench").resolve()),
        "--model",
        args.model,
        "--agent",
        args.agent,
        "--agent-python",
        str(Path.cwd() / ".state" / worker / "bin/python"),
        "--max-turns",
        str(args.max_turns),
        "--parallel-with-generated",
        "--runtime-namespace",
        namespace,
        "--task-id",
        args.task,
        "--output",
        str(args.output / "evaluation"),
    ]


def main():
    models = json.loads(Path("pilot/model_catalog.json").read_text())
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="inkling-2-mini", choices=sorted(models))
    for flag in ("agent", "task", "arm", "summarization"):
        parser.add_argument("--" + flag, required=True)
    parser.add_argument("--max-turns", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    modes = {"original": "native", "pilot1": "off", "pilot2": "off"}
    if modes.get(args.arm) != args.summarization or args.max_turns not in (100, 300):
        parser.error("Wrong comparison settings")
    if not args.output.is_absolute() or args.output.name != args.task:
        parser.error("Expected the absolute task output directory")
    checkpoint, renderer = models[args.model]
    ns = "pw" + uuid.uuid4().hex[:10]
    cmd = command(args, ns)
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    trace = root / "pilot_trace"
    trace.mkdir()
    for name in (
        "trajectory",
        "reasoning",
        "messages",
        "model_requests",
        "model_responses",
        "tool_calls",
        "tool_outputs",
        "context_metrics",
        "context_events",
        "token_usage",
    ):
        (trace / (name + ".jsonl")).touch()
    meta = root / "metadata.json"
    meta.write_text(
        json.dumps(
            dict(
                model=checkpoint,
                renderer=renderer,
                namespace=ns,
                command=cmd,
                started=time.time(),
                arm=args.arm,
                summarization=args.summarization,
                max_turns=args.max_turns,
            ),
            indent=2,
        )
    )
    env = dict(
        os.environ,
        ELT_PILOT_TRACE=str(trace),
        ELT_PILOT_MODEL=checkpoint,
        ELT_PILOT_ARM=args.arm,
        ELT_PILOT_EXPLICIT_FINISH="1" if args.arm == "pilot2" else "0",
    )
    watcher = subprocess.Popen(
        [sys.executable, "-Bu", "pilot/volume_acl.py"],
        env=dict(os.environ, ELT_COMPARISON_META=str(meta)),
    )
    try:
        with (root / "stdout.log").open("x") as out, (root / "stderr.log").open("x") as err:
            rc = subprocess.run(cmd, env=env, stdout=out, stderr=err).returncode
    finally:
        if watcher.poll() is None:
            watcher.terminate()
        watcher.wait()
    path = root / "evaluation" / args.model / args.task / "summary.json"
    record = dict(
        benchmark="elt-bench",
        task_id=args.task,
        db="duckdb",
        status="error",
        returncode=rc,
        harness_errors="missing ELT-Bench summary",
    )
    if path.is_file():
        result = json.loads(path.read_text())
        record["native_result"] = result
        reward = result.get("full_reward_rate")
        if (
            result.get("agent") == args.agent
            and result.get("model") == env["ELT_PILOT_MODEL"]
            and result.get("renderer") == renderer
            and result.get("rollouts") == 1
            and result.get("groups_discarded") == 0
            and reward in (0, 1)
            and list(result.get("per_task", {})) == [args.task]
        ):
            record.update(status="evaluated", native_reward=reward, harness_errors=None)
        else:
            record["harness_errors"] = (
                result.get("discard_reasons_by_task") or "invalid ELT-Bench summary"
            )
    with (root / "result.json").open("x") as out:
        json.dump(record, out, indent=2)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
