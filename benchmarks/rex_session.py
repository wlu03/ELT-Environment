"""Compare paired SWE-ReX shell sessions in fresh, networkless DuckDB solvers."""

import argparse
import hashlib
import json
import statistics
import subprocess
import sys
from pathlib import Path

SERVER = Path(__file__).resolve().parents[1] / "src/elt_environment/swe_rex_server.py"
WORKER = r"""
import asyncio, hashlib, json, runpy, sys, time
from pathlib import Path
from swerex.runtime.local import BashSession, BashAction, CreateBashSessionRequest

def cpu():
    lines = Path('/sys/fs/cgroup/cpu.stat').read_text().splitlines()
    return int(dict(line.split() for line in lines)['usage_usec']) / 1e6

async def main():
    fast = sys.argv[1] == 'ready'
    if fast and not runpy.run_path('/server.py')['configure_session'](BashSession):
        raise RuntimeError("unrecognized SWE-ReX version")
    session = BashSession(CreateBashSessionRequest())
    commands = [
        ("pwd", 0), ("printf '%s' 'ok'", 0), ("cd /tmp", 0), ("false", 1),
        ("printf 'a\\nb\\n' > tiny; tail -1 tiny", 0), ("echo x; (exit 4)", 4),
        ("cat <<'EOF'\nvalue\nEOF", 0), ("python -c 'print(2+3)'", 0),
        ("env F=17 sh -c 'printf %s $F'", 0), ("printf '%s' 'x▁y'", 0),
    ]
    outputs = []
    base = cpu()
    started = time.monotonic()
    await session.start()
    try:
        if session.shell.getecho() or (session.shell.delaybeforesend is None) != fast:
            raise AssertionError("unexpected PTY readiness or delay")
        for n in range(int(sys.argv[2])):
            for command, code in [commands[n % len(commands)], ('printf "directory=%s\\n" "$PWD"', 0)]:
                result = await session.run(BashAction(command=command, check='silent', timeout=5))
                if result.exit_code != code:
                    raise AssertionError("shell exit code changed")
                outputs.append([result.output, result.exit_code])
        elapsed = time.monotonic() - started
        cost = cpu() - base
        peak = int(Path('/sys/fs/cgroup/memory.peak').read_text())
        print('RESULT=' + json.dumps([outputs, dict(wall_s=elapsed, cpu_s=cost, peak_bytes=peak)]))
    finally:
        await session.close()

asyncio.run(main())
"""


def trial(args, mode):
    result = subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "--pull=never",
            "--network=none",
            "--read-only",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--memory=512m",
            "--cpus=2",
            "--tmpfs",
            "/tmp:rw,exec,nosuid,size=128m",
            "--tmpfs",
            "/root:rw,exec,nosuid,size=64m",
            "--mount",
            f"type=bind,source={SERVER},target=/server.py,readonly",
            "--entrypoint",
            "python",
            args.image,
            "-I",
            "-c",
            WORKER,
            mode,
            str(args.turns),
        ],
        text=True,
        capture_output=True,
        timeout=90 + args.turns,
    )
    if result.returncode:
        raise RuntimeError(result.stderr[-1000:])
    (record,) = (row for row in result.stdout.splitlines() if row.startswith("RESULT="))
    outputs, metrics = json.loads(record.removeprefix("RESULT="))
    if len(outputs) != 2 * args.turns:
        raise ValueError("incomplete command sequence")
    return hashlib.sha256(json.dumps(outputs).encode()).hexdigest(), metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", default="elt-swe-duckdb")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--turns", type=int, default=50)
    parser.add_argument("--max-ratio", type=float)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    if min(args.runs, args.turns) < 1 or (
        args.max_ratio is not None and not 0 < args.max_ratio < float("inf")
    ):
        parser.error("expected positive runs, turns, and finite time limit")
    reference = json.loads(args.reference.read_bytes()) if args.reference else {}
    expected = reference.get("output_sha256")
    results = {"original": [], "ready": []}
    for run in range(args.runs):
        for mode in reversed(results) if run % 2 else results:
            digest, metrics = trial(args, mode)
            if expected and digest != expected:
                raise ValueError("different terminal output or exit status")
            expected = digest
            print(run + 1, mode, round(metrics["wall_s"], 3), file=sys.stderr, flush=True)
            results[mode].append(metrics)
    medians = {
        mode: {key: statistics.median(row[key] for row in rows) for key in rows[0]}
        for mode, rows in results.items()
    }
    if (
        args.max_ratio
        and medians["ready"]["wall_s"] > args.max_ratio * medians["original"]["wall_s"]
    ):
        raise ValueError("session elapsed time exceeded the requested ratio")
    print(
        json.dumps(
            dict(turns=args.turns, runs=args.runs, output_sha256=expected, **medians), indent=2
        )
    )


if __name__ == "__main__":
    main()
