"""Sample and grade multi-turn agent trajectories without updating the model.

Run this before GRPO: a task whose group rewards are all equal gives no
gradient, so a model that scores 0 on every task cannot improve.

Example::

    See README.md for runtime and grader configuration.
"""

from __future__ import annotations

import asyncio
import collections
import json
import logging
import os
import shlex
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import chz
import tinker
from tinker_cookbook.completers import TinkerTokenCompleter
from tinker_cookbook.rl.rollouts import do_group_rollout

from elt_environment.admission import admit_tasks
from elt_environment.agent_startup import startup_identity
from elt_environment.env import (
    EltGroupBuilder,
    GroupRetryExhausted,
    RetryWholeGroup,
    cached_renderer,
)
from elt_environment.grading import GraderConfig
from elt_environment.runner import AgentConfig
from elt_environment.tasks import TaskRef, split_by_family
from elt_environment.trajectory import write_trajectory
from elt_environment.train import (
    DEFAULT_MODEL,
    DEFAULT_RELEASES,
    PROJECT_ROOT,
    STATE_ROOT,
    agent_config,
    check_run,
    default_renderer_name,
    load_env_file,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ProbeGroupBuilder(EltGroupBuilder):
    """Cookbook 0.9 reads the rollout strategy from the builder."""

    strategy: RetryWholeGroup

    def rollout_strategy(self) -> RetryWholeGroup:
        return self.strategy

    async def sample_group(self, policy):
        if hasattr(EltGroupBuilder, "rollout_strategy"):
            return await do_group_rollout(self, policy)
        # The base environment pins Cookbook 0.7.1.
        return await do_group_rollout(self, policy, strategy=self.strategy)


@chz.chz
class ProbeConfig:
    """Which model, which tasks, and how many samples per task."""

    releases_root: str = str(DEFAULT_RELEASES)
    agent: str = "spider"
    inputs_root: str = ""
    agent_python: str = AgentConfig().python
    max_turns: int = 100
    agent_timeout_s: float = 7200
    agent_image: str | None = None
    duckdb_local_root: str | None = None
    duckdb_control_port: int | None = None
    agent_feedback: bool = False
    agent_network: str = "elt-docker_elt_network"
    bridge_bind_host: str = "127.0.0.1"
    bridge_container_host: str = "host.docker.internal"
    grader_command: str = ""
    grader_deadline_s: float | None = None
    model_name: str = DEFAULT_MODEL
    model_path: str | None = None
    renderer_name: str | None = None
    context_length: int = 65536
    max_tokens: int = 10240
    temperature: float = 1.0
    tasks: int = 6
    task_ids: str | None = None
    samples: int = 4
    max_group_attempts: int = 3
    eval_families: int = 5
    seed: int = 0
    grader_concurrency: int = 8
    out_dir: str | None = None
    compress_trajectories: bool = False


def choose_tasks(train: Sequence[TaskRef], count: int, task_ids: str | None) -> list[TaskRef]:
    """Return the tasks named in ``task_ids``, or ``count`` tasks spread evenly over ``train``.

    A name that is not an admitted training task, a count below one, or an
    empty choice raises ``ValueError`` before any sampling starts.
    """

    if task_ids:
        wanted = set(task_ids.split(","))
        chosen = [task for task in train if task.task_id in wanted]
        missing = wanted - {task.task_id for task in chosen}
        if missing:
            raise ValueError(f"not admitted training tasks: {', '.join(sorted(missing))}")
    else:
        if count < 1:
            raise ValueError("tasks must be at least 1")
        chosen = train[:: max(1, len(train) // count)][:count]
    if not chosen:
        raise ValueError("no training task to probe")
    return chosen


def solver_exit_status(metrics: dict) -> str | None:
    return next(
        (key.split("/", 1)[1] for key, value in metrics.items()
         if key.startswith("solver_exit_status/") and value == 1.0),
        None,
    )


async def probe(config: ProbeConfig) -> dict:
    """Grade ``samples`` agent attempts per chosen task and summarize rewards."""

    if min(config.samples, config.max_group_attempts) < 1:
        raise ValueError("samples and max_group_attempts must be at least 1")
    # Admission rechecks each input against the roster we actually preflighted.
    tasks = check_run(config)
    arm = os.getenv("ELT_PILOT_ARM")
    if arm:
        from elt_environment import explicit_finish
        if arm not in ("original", "pilot1", "pilot2") or explicit_finish.enabled() != (arm == "pilot2"):
            raise ValueError("Inconsistent comparison arm")
        settings = dict(comparison_arm=arm, harness=config.agent, model=config.model_name,
                        renderer=config.renderer_name, summarization="native" if arm == "original" else "off",
                        explicit_finish=explicit_finish.enabled(), max_turns=config.max_turns,
                        max_tokens=config.max_tokens, input_budget=config.context_length - config.max_tokens,
                        temperature=config.temperature, timeout_s=config.agent_timeout_s)
        if config.agent == "codex-cli" and config.model_name == "moonshotai/Kimi-K2.6:peft:131072":
            from kimi_codex import VERSION
            if os.environ.get("ELT_PILOT_MODEL") != config.model_name:
                raise ValueError("Kimi adapter and checkpoint disagree")
            settings["tool_id_adapter"] = VERSION
        with (Path(os.environ["ELT_PILOT_TRACE"]) / "sampler_settings.json").open("x") as stream:
            json.dump(settings, stream, indent=2)
    admitted, _ = admit_tasks(tasks, agent=agent_config(config))
    train, _ = split_by_family([a.task for a in admitted], config.eval_families, config.seed)
    chosen = choose_tasks(train, config.tasks, config.task_ids)
    startup = (
        startup_identity(config.agent, config.agent_feedback)
        if any(task.destination == "duckdb" for task in chosen)
        else None
    )
    renderer_name = config.renderer_name or default_renderer_name(config.model_name)
    renderer = cached_renderer(config.model_name, renderer_name)
    out_dir = Path(
        config.out_dir or STATE_ROOT / "probes" / datetime.now().strftime("%Y%m%d-%H%M%S")
    )
    grader = GraderConfig(
        attempts_root=STATE_ROOT / "attempts",
        command=tuple(shlex.split(config.grader_command)),
        grader_deadline_s=config.grader_deadline_s,
    )
    service = tinker.ServiceClient()
    sampling = await service.create_sampling_client_async(
        model_path=config.model_path, base_model=None if config.model_path else config.model_name
    )
    policy = TinkerTokenCompleter(
        sampling, max_tokens=config.max_tokens, temperature=config.temperature
    )
    strategy = RetryWholeGroup(max_attempts=config.max_group_attempts)

    def turns(trajectory, input_lengths):
        for transition, length in zip(trajectory.transitions, input_lengths, strict=True):
            truncated = bool(transition.metrics.get("output_truncated"))
            if truncated:
                message, termination = None, "length"
            else:
                parsed, termination = renderer.parse_response(transition.ac.tokens)
                message = renderer.to_openai_message(parsed)
            yield {
                "message": message,
                "input_tokens": length,
                "output_tokens": len(transition.ac.tokens),
                "tokens": transition.ac.tokens,
                "logprobs": transition.ac.logprobs,
                "parse_termination": str(termination),
                "output_truncated": truncated,
                "reward": transition.reward,
            }

    async def one(task) -> dict:
        builder = ProbeGroupBuilder(
            strategy=strategy,
            task=task,
            group_size=config.samples,
            model_name=config.model_name,
            renderer_name=renderer_name,
            grader=grader,
            grader_concurrency=config.grader_concurrency,
            agent=agent_config(config),
        )
        try:
            group = await builder.sample_group(policy)
        except GroupRetryExhausted as error:
            return {"task_id": task.task_id, "discarded": str(error),
                    "discard_reasons": list(error.reason_codes)}
        task_dir = out_dir / task.task_id
        task_dir.mkdir(parents=True, exist_ok=True)
        rewards, metrics = [], []
        for index, trajectory in enumerate(group.trajectories_G):
            last = trajectory.transitions[-1]
            # Count the actual model inputs, including repeated prefixes, tool
            # declarations and retry turns. No re-tokenization or prompt logging.
            lengths = [step.ob.length for step in trajectory.transitions]
            suffix = ".json.gz" if config.compress_trajectories else ".json"
            write_trajectory(task_dir / f"trajectory_{index}{suffix}", turns(trajectory, lengths))
            rewards.append(last.reward)
            metrics.append({
                **last.metrics,
                "input_tokens": sum(lengths),
                "output_tokens": sum(len(step.ac.tokens) for step in trajectory.transitions),
                "max_input_tokens": max(lengths),
            })
        return {"task_id": task.task_id, "rewards": rewards, "metrics": metrics}

    results = await asyncio.gather(*(one(task) for task in chosen))
    scored = [r for r in results if "rewards" in r]
    all_metrics = [m for r in scored for m in r["metrics"]]
    exit_statuses = {r["task_id"]: [solver_exit_status(m) for m in r["metrics"]] for r in scored}
    rollouts = len(all_metrics)
    phases = collections.Counter(
        next(
            (k[len("phase_") :] for k, v in m.items() if k.startswith("phase_") and v == 1.0),
            "policy" if m.get("policy_violation") else "format",
        )
        for m in all_metrics
    )
    summary = {
        "model": config.model_path or config.model_name,
        "renderer": renderer_name,
        "agent": config.agent,
        "tasks": len(chosen),
        "rollouts": rollouts,
        "token_usage": {
            "input_tokens": sum(m["input_tokens"] for m in all_metrics),
            "output_tokens": sum(m["output_tokens"] for m in all_metrics),
            "max_input_tokens": max((m["max_input_tokens"] for m in all_metrics), default=0),
        },
        "trajectory_format": "json.gz" if config.compress_trajectories else "json",
        "mean_reward": sum(sum(r["rewards"]) for r in scored) / max(1, rollouts),
        "el_pass_rate": sum(m.get("el_pass", 0.0) for m in all_metrics) / max(1, rollouts),
        "mean_transform_reward": sum(m.get("r_t", 0.0) for m in all_metrics) / max(1, rollouts),
        "full_reward_rate": sum(1 for r in scored for x in r["rewards"] if x == 1.0)
        / max(1, rollouts),
        "format_error_rate": sum(m.get("format_error", 0.0) for m in all_metrics)
        / max(1, rollouts),
        "output_truncation_rate": sum(m.get("output_truncated", 0.0) for m in all_metrics)
        / max(1, rollouts),
        "policy_violation_rate": sum(m.get("policy_violation", 0.0) for m in all_metrics)
        / max(1, rollouts),
        "first_failed_phase": dict(phases),
        "groups_with_reward_variance": sum(1 for r in scored if len(set(r["rewards"])) > 1),
        "groups_discarded": len(results) - len(scored),
        "discard_reasons_by_task": {
            r["task_id"]: r["discard_reasons"] for r in results if "discard_reasons" in r
        },
        "solver_exit_status_by_task": exit_statuses,
        "solver_exit_status_counts": dict(collections.Counter(
            status for statuses in exit_statuses.values() for status in statuses if status
        )),
        "per_task": {r["task_id"]: r.get("rewards", r.get("discarded")) for r in results},
        "metrics_by_task": {r["task_id"]: r["metrics"] for r in scored},
        "replies": str(out_dir),
    }
    if startup is not None:
        if startup != startup_identity(config.agent, config.agent_feedback):
            raise RuntimeError(
                "DuckDB instructions or grading code changed during this probe. "
                "No new score was published. Use a fresh output directory."
            )
        summary["agent_startup"] = startup
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    pending_summary = summary_path.with_suffix(".tmp")
    pending_summary.write_text(json.dumps(summary, indent=2))
    pending_summary.replace(summary_path)
    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    config = chz.entrypoint(ProbeConfig)
    load_env_file(PROJECT_ROOT / ".env")
    if not os.environ.get("TINKER_API_KEY"):
        raise SystemExit("TINKER_API_KEY is not set; put it in .env or the environment")
    print(json.dumps(asyncio.run(probe(config)), indent=2))
