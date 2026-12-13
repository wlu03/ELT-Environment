"""Run the legacy Spider client on published Snowflake ELT tasks."""

import argparse
import json
from pathlib import Path
import re
import sys
import tempfile
from uuid import uuid4

AGENTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AGENTS))

from common import preflight_solver_roster, prepare_destination  # noqa: E402
from common.attempts import archive_attempt, copy_solver_input  # noqa: E402

IMAGE = "elt_agent-image"
NETWORK = "elt-docker_elt_network"
ROOT = AGENTS.parent
if not (ROOT / "elt-bench").is_dir() and (ROOT.parent / "ELT-Bench").is_dir():
    ROOT = ROOT.parent / "ELT-Bench"


def config(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max_steps", type=int, default=100)
    parser.add_argument("--max_memory_length", type=int, default=25)
    parser.add_argument("--suffix", "-s", default="gpt-4-try1")
    parser.add_argument("--model", default="gpt-4o")
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--max_tokens", type=int, default=2500)
    parser.add_argument("--test_path", "-t", type=Path, default=ROOT / "inputs")
    parser.add_argument("--elt_bench", type=Path, default=ROOT / "elt-bench/snowflake")
    selected = parser.add_mutually_exclusive_group()
    selected.add_argument(
        "--example_index",
        "-i",
        default="all",
        help="Zero-based indices or inclusive ranges, e.g. 0-10 or 2,3",
    )
    selected.add_argument("--example_name", "-n")
    parser.add_argument("--output_dir", type=Path, default=Path("output"))
    parser.add_argument("--credential", type=Path, help="Host credential for namespace setup")
    parser.add_argument("--overwriting", action="store_true")
    parser.add_argument("--retry_failed", action="store_true")
    parser.add_argument("--sf_only", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate selected inputs without resetting Snowflake or starting a model",
    )
    return parser.parse_args(argv)


def selected_tasks(args):
    roster = sorted(p.name for p in args.elt_bench.iterdir() if p.is_dir())
    if not roster:
        raise ValueError("No Snowflake tasks found")
    if args.example_name is not None:
        if args.example_name not in roster:
            raise ValueError("Unknown Snowflake task")
        return [args.example_name]
    if args.example_index == "all":
        return roster
    indices = set()
    for item in args.example_index.split(","):
        match = re.fullmatch(r"(\d+)(?:-(\d+))?", item.strip())
        if not match:
            raise ValueError("Use zero-based task indices or inclusive ranges")
        first = int(match[1])
        last = int(match[2] or match[1])
        if not first <= last < len(roster):
            raise ValueError("Invalid task index range")
        indices.update(range(first, last + 1))
    return [roster[i] for i in sorted(indices)]


def needs_run(output, args):
    if output.is_symlink():
        raise ValueError("Task output must not be a symbolic link")
    if args.overwriting or not output.exists():
        return True
    result = output / "spider/result.json"
    if not result.is_file():
        return True
    if not args.retry_failed:
        return False
    previous = json.loads(result.read_bytes())
    # Only the separate warehouse evaluator judges correctness.
    return not previous.get("finished") or previous.get("result") == "FAIL"


def check_runtime(args):
    """Check the local requirements before touching a warehouse."""
    import docker
    from spider_agent.agent.models import model_endpoint

    model_endpoint(args.model)
    client = docker.from_env()
    try:
        client.images.get(IMAGE)
        client.networks.get(NETWORK)
    finally:
        client.close()


def run_one(args, task, output):
    from spider_agent.agent.agents import PromptAgent
    from spider_agent.envs.spider_agent import Spider_Agent_Env

    agent = PromptAgent(
        model=args.model,
        max_tokens=args.max_tokens,
        top_p=args.top_p,
        temperature=args.temperature,
        max_memory_length=args.max_memory_length,
        max_steps=args.max_steps,
    )
    source = args.test_path / task
    prepare_destination("snowflake", source, args.credential)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".spider-", dir=output.parent) as tmp:
        workspace = Path(tmp) / "workspace"
        public = Path(tmp) / "public"
        copy_solver_input(source, public)
        env = Spider_Agent_Env(
            env_config={
                "init_args": {
                    "name": "elt-spider-" + uuid4().hex[:16],
                    "work_dir": "/workspace",
                    "network": NETWORK,
                },
                "image_name": IMAGE,
            },
            task_config={
                "instance_id": task,
                "instruction": "",
                "config": [{"type": "copy_all_subfiles", "parameters": {"dirs": [str(public)]}}],
            },
            cache_dir=str(Path(tmp) / "cache"),
            mnt_dir=str(workspace),
        )
        try:
            agent.set_env_and_task(env)
            done, result = agent.run()
            trajectory = agent.get_trajectory()
            summary = {
                "finished": done,
                "steps": len(trajectory["trajectory"]),
                "result": result,
                "result_files": env.post_process(),
                **trajectory,
            }
        finally:
            env.close()
        # The solver never receives a prior attempt, including when retrying.
        workspace.chmod(0o700)
        (workspace / "spider").mkdir()
        (workspace / "spider/result.json").write_text(json.dumps(summary, indent=2) + "\n")
        old = archive_attempt(output)
        try:
            workspace.rename(output)
        except BaseException:
            if old:
                old.rename(output)
            raise


def main(argv=None):
    args = config(argv)
    experiment = args.model.split("/")[-1] + (f"-{args.suffix}" if args.suffix else "")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", experiment):
        raise ValueError("Use a simple model label and suffix")
    root = args.output_dir / experiment
    tasks = [t for t in selected_tasks(args) if needs_run(root / t, args)]
    preflight_solver_roster("snowflake", args.test_path, args.elt_bench, tasks)
    if min(args.max_tokens, args.max_steps, args.max_memory_length) <= 0:
        raise ValueError("Use positive step, token and memory limits")
    if tasks and not args.dry_run:
        check_runtime(args)
    for task in tasks:
        if args.dry_run:
            print("Validated", task)
        else:
            print("Starting", task, flush=True)
            run_one(args, task, root / task)
    if not tasks:
        print("Selected attempts already have results.")


if __name__ == "__main__":
    main()
