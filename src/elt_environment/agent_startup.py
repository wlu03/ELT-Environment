"""Identify the DuckDB instructions and scoring code when resuming runs."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from functools import lru_cache
from pathlib import Path

from elt_environment.agent_worker import DUCKDB_TOOLS, duckdb_task_prompt


MODELS = {
    "inkling": ("thinkingmachines/Inkling-2-Small", "tml_v0"),
    "nemotron": (
        "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16",
        "nemotron3_ultra_disable_thinking",
    ),
    "inkling-mini": ("thinkingmachines/Inkling-2-Mini:peft:65536:free", "tml_v0"),
}


@lru_cache(maxsize=24)
def _version_hash(path: Path, version: tuple[int, ...]) -> str:
    """Reuse unchanged files only. Launchers can stay alive across many attempts."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _file_hash(name: str) -> str:
    path = Path(__file__).with_name(name)
    stat = path.stat()
    version = stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns
    return _version_hash(path, version)


def startup_identity(agent: str, feedback: bool = False) -> dict:
    """Hash static instructions and code without recording installed credentials."""
    prompt = duckdb_task_prompt(agent_feedback=feedback, swe=agent == "swe")
    files = ["duckdb_start.md", "duckdb_guide.py", "wait_for_job.py", "artifact.py"]
    if feedback:
        files.append("development_preflight.py")
    return {
        "agent": agent,
        "feedback": feedback,
        "worker_sha256": _file_hash("agent_worker.py"),
        "connection_check_sha256": _file_hash("terraform_evidence.py"),
        "replay_sha256": {
            name: _file_hash(name) for name in ("duckdb_grader.py", "elt_bench_grader.py")
        },
        "task_prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "tool_instructions_sha256": hashlib.sha256(
            DUCKDB_TOOLS.get(agent, "").encode()
        ).hexdigest(),
        "helpers_sha256": {name: _file_hash(name) for name in files},
    }


def check_saved_score(path: Path, result: dict, expected: dict) -> None:
    """An unscored attempt can be retried. Protect completed runs from silent mixing."""
    if not isinstance(result, dict) or type(result.get("groups_discarded")) is not int:
        raise ValueError(f"{path} is not a valid attempt summary.")
    if result["groups_discarded"] == 1 and result.get("rollouts", 0) == 0:
        return
    if result.get("agent") != expected["agent"] or result.get("agent_startup") != expected:
        raise ValueError(
            f"{path} was scored with different or unrecorded instructions or grading code. "
            "Use a separate --output directory to keep the earlier results intact."
        )
    check_completion(path, result)


def check_completion(path: Path, result: dict) -> None:
    """Check attribution separately so historical audits never authorize score reuse."""
    # These launchers run one rollout of one task per <model>/<task> path.
    # An otherwise compatible score copied to a different path must never
    # be attributed to the task or model named by its new directory.
    label, task = path.parent.parent.name, path.parent.name
    if label not in MODELS or (result.get("model"), result.get("renderer")) != MODELS[label]:
        raise ValueError(f"{path} has a different model or renderer. Use a separate --output.")
    reward = result.get("mean_reward")
    if (
        type(result.get("groups_discarded")) is not int
        or result["groups_discarded"] != 0
        or type(result.get("tasks")) is not int
        or result["tasks"] != 1
        or type(result.get("rollouts")) is not int
        or result["rollouts"] != 1
        or type(reward) not in (int, float)
        or not 0 <= reward <= 1
        or result.get("per_task") != {task: [reward]}
        or type(result["per_task"][task][0]) not in (int, float)
    ):
        raise ValueError(f"{path} is not a single score for this task. Use a separate --output.")


def check_saved_scores(
    output: Path,
    labels: Iterable[str],
    agent: str,
    feedback: bool = False,
    *,
    task_ids: set[str] | None = None,
) -> list[Path]:
    """Return verified completions, optionally restricted to the selected roster."""
    expected = startup_identity(agent, feedback)
    completed = []
    for label in labels:
        for path in sorted((output / label).glob("*/summary.json")):
            if task_ids is not None and path.parent.name not in task_ids:
                continue
            result = json.loads(path.read_bytes())
            check_saved_score(path, result, expected)
            if not result["groups_discarded"]:
                completed.append(path)
    return completed


def suite_statistics(roster: Sequence[str], scores: Mapping[str, float]) -> dict:
    """Keep the scored mean and show what unobserved tasks can still change."""
    count = len(roster)
    if not count or len(set(roster)) != count or set(scores).difference(roster):
        raise ValueError("Expected one unique roster covering every reported score")
    if any(type(value) not in (int, float) or not 0 <= value <= 1 for value in scores.values()):
        raise ValueError("Expected finite task scores in [0, 1]")
    missing = sorted(set(roster).difference(scores))
    total = sum(scores.values())
    return {
        "task_count": count,
        "scored": len(scores),
        "coverage": len(scores) / count,
        "missing_tasks": missing,
        "mean_reward": total / len(scores) if scores else None,
        "full_roster_mean_bounds": {
            "lower": total / count,
            "upper": (total + len(missing)) / count,
        },
        "full_passes": sum(value == 1.0 for value in scores.values()),
    }
