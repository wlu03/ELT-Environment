"""Tinker Cookbook environment, group builder, rollout strategy and dataset for ELT tasks."""

from __future__ import annotations

import asyncio
from elt_environment import explicit_finish, pilot_trace as trace
import os
import time
import functools
import logging
import json
import random
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import chz
import tinker
from tinker_cookbook import renderers
from tinker_cookbook.completers import StopCondition, TokenCompleter
from tinker_cookbook.rl.rollout_strategy import RolloutResult, RolloutStrategy
from tinker_cookbook.rl.types import (
    Action,
    ActionExtra,
    Env,
    EnvGroupBuilder,
    Metrics,
    Observation,
    RLDataset,
    RLDatasetBuilder,
    RolloutError,
    StepResult,
)
from tinker_cookbook.tokenizer_utils import get_tokenizer
from tinker_cookbook.utils import logtree
from tinker_cookbook.utils.logtree_formatters import ConversationFormatter

from elt_environment.admission import admit_tasks
from elt_environment.agent_worker import UNIQUE_CHAT_TOOL_ID_AGENTS
from elt_environment.grading import GraderConfig, grade_artifact
from elt_environment.outcomes import DiscardGroupSignal, GraderOutcome, require_tinker_reward
from elt_environment.protocol import completion
from elt_environment.runner import AgentConfig, AgentFault, AgentSession, SubmissionViolation
from elt_environment.tasks import TaskRef, discover_tasks, split_by_family

logger = logging.getLogger(__name__)


@functools.lru_cache(maxsize=8)
def cached_renderer(model_name: str, renderer_name: str) -> renderers.Renderer:
    """Return one renderer per model and renderer name for the whole process."""

    return renderers.get_renderer(renderer_name, tokenizer=get_tokenizer(model_name))


@functools.cache
def _grader_pool(workers: int) -> ThreadPoolExecutor:
    return ThreadPoolExecutor(max_workers=workers, thread_name_prefix="elt-grader")


async def run_grader(
    task: TaskRef, files: Mapping[str, str], grader: GraderConfig, workers: int,
    runtime: dict | None = None,
) -> GraderOutcome:
    """Grade on a shared pool of ``workers`` threads and return the outcome.

    A pool thread stays occupied until its grade returns, even when the
    awaiting rollout is cancelled, so at most ``workers`` grades run at once.
    A cancelled grade that has not started is removed from the queue.
    """

    loop = asyncio.get_running_loop()
    args = (task, files, grader) if runtime is None else (task, files, grader, runtime)
    return await loop.run_in_executor(_grader_pool(workers), grade_artifact, *args)


@dataclass
class SessionPolicy(TokenCompleter):
    """Include sampling waits in the same wall clock as the worker."""

    policy: TokenCompleter
    session: AgentSession

    async def __call__(self, model_input, stop, *, max_tokens=None):
        remaining = self.session.remaining_seconds()
        if remaining <= 0:
            raise DiscardGroupSignal("agent_wall_timeout")
        try:
            async with asyncio.timeout(remaining):
                started=time.monotonic()
                if trace.enabled():
                    trace.emit("trajectory",stage="sampling",stop=stop,actual_input=model_input.length,
                               model=os.environ.get("ELT_PILOT_MODEL"),temperature=getattr(self.policy,"temperature",None),
                               max_tokens=max_tokens or getattr(self.policy,"max_tokens",None))
                try:
                    if max_tokens is None:
                        answer=await self.policy(model_input, stop)
                    else:
                        answer=await self.policy(model_input, stop, max_tokens=max_tokens)
                except BaseException as exc:
                    trace.emit("trajectory",stage="sampling_error",error=type(exc).__name__,
                               status=getattr(exc,"status_code",None))
                    raise
                trace.emit("token_usage",input_tokens=model_input.length,output_tokens=len(answer.tokens),
                           latency_s=time.monotonic()-started,cached_input_tokens=getattr(answer,"prompt_cache_hit_tokens",None),reasoning_tokens=None,
                           sequence_id=getattr(answer,"sequence_id",None),finish_reason=answer.stop_reason)
                return answer
        except TimeoutError as exc:
            raise DiscardGroupSignal("model_sampling_timeout") from exc


class EltEnv(Env):
    """One original agent session; every model request is a sampled RL step."""

    def __init__(
        self,
        task: TaskRef,
        renderer: renderers.Renderer,
        grader: GraderConfig,
        grader_concurrency: int,
        agent: AgentConfig,
        session_factory=AgentSession,
    ) -> None:
        self.task = task
        if agent.agent == "codex-cli" and os.getenv("ELT_PILOT_MODEL") == "moonshotai/Kimi-K2.6:peft:131072":
            from kimi_codex import KimiCodex
            renderer = KimiCodex(renderer)
        self.renderer = renderer
        self.grader = grader
        self.grader_concurrency = grader_concurrency
        self.agent = agent
        self.session = session_factory(task, renderer, agent)
        self.pending = None
        self.turns = 0
        self.format_retries = 0
        self.truncation_retries = 0
        self.explicit_finish = explicit_finish.enabled()
        self.planning_turns = 0
        self.terminal_action = None
        self.retrying_format = False

    @property
    def stop_condition(self) -> StopCondition:
        return self.renderer.get_stop_sequences()

    async def initial_observation(self) -> tuple[Observation, StopCondition]:
        try:
            await self.session.start()
            self.pending = await self.session.next_request()
            if self.pending is None:
                raise AgentFault("agent_finished_without_sampling")
            if self.pending.observation.length + self.agent.max_tokens > self.agent.context_length:
                trace.emit("trajectory",status="context_length_exceeded")
                raise AgentFault("initial_prompt_over_context")
            return self.pending.observation, self.stop_condition
        except AgentFault as error:
            raise DiscardGroupSignal(str(error)) from error

    def _final(self, reward: float, metrics: Metrics) -> StepResult:
        return StepResult(
            reward=reward,
            episode_done=True,
            next_observation=tinker.ModelInput.empty(),
            next_stop_condition=self.stop_condition,
            metrics=metrics,
        )

    async def step(self, action: Action, *, extra: ActionExtra | None = None) -> StepResult:
        self.turns += 1
        stop_reason = (extra or {}).get("stop_reason")
        if trace.enabled():
            trace.emit("model_responses",stage="sampler",tokens=list(action),finish_reason=stop_reason)
        if stop_reason == "length":
            trace.emit("reasoning",status="unavailable",cause="length")
            return await self._handle_format_error(truncated=True)

        message, termination = self.renderer.parse_response(action)
        trace.response(message,stop_reason)
        with logtree.scope_header("Policy Response"):
            logtree.log_formatter(ConversationFormatter(messages=[message]))
        if message.get("unparsed_tool_calls") or not termination.is_clean:
            if stop_reason is None and len(action) >= self.agent.max_tokens:
                return await self._handle_format_error(truncated=True)
            return await self._handle_format_error()
        action_kind = "dispatch"
        if self.explicit_finish:
            visible = renderers.get_text_content(message)
            calls = message.get("tool_calls") or []
            action_kind = explicit_finish.decision(self.agent.agent, calls, visible)
            if action_kind == "continue":
                return await self._continue_planning(visible)
            if action_kind == "invalid":
                return await self._handle_format_error()
            if action_kind == "submit":
                return await self._submit("submit")
        try:
            reply = completion(
                self.pending.request, message, self.pending.observation.length, len(action),
                default_terminal_timeout_s=60 if self.agent.agent == "openhands" else None,
                unique_chat_tool_ids=self.agent.agent in UNIQUE_CHAT_TOOL_ID_AGENTS,
            )
        except (ValueError, TypeError):
            return await self._handle_format_error()
        if self.pending.reply.done():
            raise DiscardGroupSignal("provider_connection_lost")
        self.retrying_format = False
        self.pending.reply.set_result(reply)
        try:
            self.pending = await self.session.next_request()
            if action_kind == "cli_submit" and explicit_finish.cli_confirmed(reply, self.pending):
                return await self._submit("/tmp/elt-submit")
            if self.explicit_finish and self.pending is None and self.session.native_submitted():
                return await self._submit("native")
            budget = self.turns >= self.agent.max_turns or (
                self.pending is not None
                and self.pending.observation.length + self.agent.max_tokens
                > self.agent.context_length
            )
            if self.pending is not None and not budget:
                return StepResult(
                    reward=0.0,
                    episode_done=False,
                    next_observation=self.pending.observation,
                    next_stop_condition=self.stop_condition,
                    metrics={},
                )
            if self.explicit_finish and self.pending is None and not budget:
                trace.emit("trajectory", stage="unsubmitted_exit", status="harness_implementation_failure")
            if budget:
                trace.emit("trajectory",status="context_length_exceeded" if self.pending is not None
                           and self.pending.observation.length+self.agent.max_tokens>self.agent.context_length
                           else "max_turns_exceeded")
            return await self._grade_workspace(budget=budget)
        except AgentFault as error:
            raise DiscardGroupSignal(str(error)) from error

    async def _submit(self, action: str) -> StepResult:
        self.terminal_action = action
        trace.emit("trajectory", stage="explicit_submission", agent=self.agent.agent, action=action,
                   sampled_turn=self.turns)
        return await self._grade_workspace(budget=False)

    async def _continue_planning(self, visible: str) -> StepResult:
        """Hold the provider call open. No fake tool result or private reasoning enters the prompt."""
        self.planning_turns += 1
        self.retrying_format = False
        trace.emit("trajectory", stage="planning_turn", visible_chars=len(visible),
                   sampled_turn=self.turns, action_executed=False)
        if self.turns >= self.agent.max_turns:
            trace.emit("trajectory", status="max_turns_exceeded")
            return await self._grade_workspace(budget=True)
        if self.pending.reply.done():
            raise DiscardGroupSignal("provider_connection_lost")
        request = explicit_finish.continuation(self.pending.request, visible)
        trace.begin({"messages": request.messages, "tools": request.tools,
                     "source": "in-process continuation"}, "reasoning_continuation", False, None)
        limit = self.agent.context_length - self.agent.max_tokens
        observation = request.render(self.renderer, max_input_tokens=limit)
        if observation.length > limit:
            trace.emit("trajectory", status="context_length_exceeded")
            return await self._grade_workspace(budget=True)
        self.pending.request = request
        self.pending.observation = observation
        return StepResult(reward=0.0, episode_done=False, next_observation=observation,
                          next_stop_condition=self.stop_condition, metrics={"planning_turn": 1.0})

    async def _handle_format_error(self, *, truncated: bool = False) -> StepResult:
        if self.pending.reply.done():
            raise DiscardGroupSignal("provider_connection_lost")
        budget = self.turns >= self.agent.max_turns
        if not self.retrying_format and not budget:
            request = self.pending.request
            if truncated:
                feedback = ("Your previous reply hit the output limit. No tool call ran. "
                            "Split long edits into smaller steps and send only the first complete action.")
            else:
                feedback = ("Your previous response could not be parsed. No tool call ran. "
                            "Send the next tool call with complete, valid JSON, including every closing brace.")
            correction = {"role": "user", "content": feedback}
            trace.begin({"correction":correction},"format_retry",False,None)
            observation = replace(request, messages=[*request.messages, correction]).render(
                self.renderer, max_input_tokens=self.agent.context_length - self.agent.max_tokens,
            )
            if observation.length + self.agent.max_tokens <= self.agent.context_length:
                self.pending.observation = observation
                if truncated:
                    self.truncation_retries += 1
                    metrics = {"output_truncated": 1.0, "truncation_retry": 1.0}
                else:
                    self.format_retries += 1
                    metrics = {"format_retry": 1.0}
                self.retrying_format = True
                return StepResult(reward=0.0, episode_done=False, next_observation=observation,
                                  next_stop_condition=self.stop_condition, metrics=metrics)
            trace.emit("trajectory",status="context_length_exceeded")
            budget = True
        return await self._grade_workspace(budget=budget, format_error=not truncated, truncated=truncated)

    async def _grade_workspace(self, *, budget: bool, truncated: bool = False,
                               format_error: bool = False) -> StepResult:
        metrics = {
            "format_error": float(format_error),
            "model_calls": float(self.turns),
            "agent_budget_exhausted": float(budget),
            "output_truncated": float(truncated),
        }
        if self.format_retries:
            metrics["format_retries"] = float(self.format_retries)
        if self.truncation_retries:
            metrics["truncation_retries"] = float(self.truncation_retries)
        try:
            await self.session.stop_worker()
            metrics.update(self.session.solver_metrics())
            if self.explicit_finish:
                metrics["planning_turns"] = float(self.planning_turns)
                metrics["explicit_submission"] = float(self.terminal_action is not None)
                if self.terminal_action and self.terminal_action != "native":
                    metrics.pop("solver_exit_status/incomplete", None)
                    metrics["solver_exit_status/submitted"] = 1.0
            try:
                files = self.session.artifact()
                if trace.enabled():
                    out=Path(os.environ["ELT_PILOT_TRACE"])/"submission"
                    out.mkdir(exist_ok=True)
                    (out/"files.json").write_text(json.dumps(trace.redact(dict(files))))
            except SubmissionViolation:
                return self._final(0.0, {**metrics, "policy_violation": 1.0})
            grader_args = (self.task, files, self.grader, self.grader_concurrency)
            if self.task.destination == "duckdb":
                grader_args += (self.session.duckdb_replay_receipt(),)
            grading = asyncio.create_task(run_grader(*grader_args))
            try:
                outcome = await asyncio.shield(grading)
            except asyncio.CancelledError:
                await grading
                raise
            reward = require_tinker_reward(outcome)
            return self._final(reward, {**metrics, **outcome.metrics})
        except AgentFault as error:
            raise DiscardGroupSignal(str(error)) from error

    async def close(self):
        await self.session.close()


@dataclass(frozen=True)
class EltGroupBuilder(EnvGroupBuilder):
    """``group_size`` independent attempts at the same task."""

    task: TaskRef
    group_size: int
    model_name: str
    renderer_name: str
    grader: GraderConfig
    grader_concurrency: int
    agent: AgentConfig

    async def make_envs(self) -> Sequence[Env]:
        renderer = cached_renderer(self.model_name, self.renderer_name)
        return [
            EltEnv(self.task, renderer, self.grader, self.grader_concurrency, self.agent)
            for _ in range(self.group_size)
        ]

    def logging_tags(self) -> list[str]:
        return ["elt", self.task.origin]


class GroupRetryExhausted(RuntimeError):
    """Every attempt at a group had at least one rollout without a label."""

    def __init__(self, message: str, *, reason_codes: tuple[str, ...] = ()):
        super().__init__(message)
        self.reason_codes = reason_codes


@dataclass(frozen=True)
class RetryWholeGroup(RolloutStrategy):
    """Discard the whole group when any rollout has no label, then sample a fresh group.

    Every rollout of an attempt runs to completion before the next attempt
    starts, so no grader from a discarded attempt is still running when the
    fresh group is graded; a grade cannot outlast taskgen's grader deadline.
    No trajectory from a discarded attempt is kept, so a group is never a mix
    of attempts. After ``max_attempts`` discards, ``GroupRetryExhausted``
    propagates and stops the run, so the trainer never trains on a batch
    with fewer groups than configured.
    """

    max_attempts: int = 3

    @property
    def catches_group_errors(self) -> bool:
        return False

    async def execute(
        self,
        env_group_builder: EnvGroupBuilder,
        policy: TokenCompleter,
    ) -> RolloutResult:
        from tinker_cookbook.rl.rollouts import do_single_rollout

        errors: list[RolloutError] = []
        for _ in range(self.max_attempts):
            envs = await env_group_builder.make_envs()

            async def rollout(env):
                try:
                    sampler = SessionPolicy(policy, env.session) if isinstance(env, EltEnv) else policy
                    return await do_single_rollout(sampler, env)
                finally:
                    if hasattr(env, "close"):
                        cleanup = asyncio.create_task(env.close())
                        try:
                            await asyncio.shield(cleanup)
                        except asyncio.CancelledError:
                            await cleanup
                            raise

            results = await asyncio.gather(*(rollout(env) for env in envs), return_exceptions=True)
            failures = [result for result in results if isinstance(result, BaseException)]
            for failure in failures:
                if not isinstance(failure, DiscardGroupSignal):
                    raise failure
            if failures:
                errors.extend(
                    RolloutError(error_type="discard_group", error_message=failure.reason_code)
                    for failure in failures
                )
                continue
            return RolloutResult(trajectories=list(results), envs=envs, errors=errors)
        reason_codes = tuple(error.error_message for error in errors)
        raise GroupRetryExhausted(
            f"{self.max_attempts} attempts each had a rollout without a label: "
            + ", ".join(reason_codes),
            reason_codes=reason_codes,
        )


class EltDataset(RLDataset):
    """Complete batches of task groups in a seeded order.

    Each epoch is shuffled again. When the task occurrences do not fill the
    last batch, it is filled from a further pass over the tasks, so every task
    is trained at least ``epochs`` times and every batch has
    ``groups_per_batch`` groups.
    """

    def __init__(
        self,
        tasks: Sequence[TaskRef],
        *,
        groups_per_batch: int,
        epochs: int,
        seed: int,
        shuffle: bool,
        make_builder: Callable[[TaskRef], EltGroupBuilder],
    ) -> None:
        if groups_per_batch < 1:
            raise ValueError("groups_per_batch must be at least 1")
        if not tasks:
            raise ValueError("a dataset needs at least one task")
        rng = random.Random(seed)

        def one_pass() -> list[TaskRef]:
            items = list(tasks)
            if shuffle:
                rng.shuffle(items)
            return items

        order: list[TaskRef] = []
        for _ in range(max(1, epochs)):
            order.extend(one_pass())
        while len(order) % groups_per_batch:
            order.extend(one_pass()[: groups_per_batch - len(order) % groups_per_batch])
        self.order = order
        self.groups_per_batch = groups_per_batch
        self.make_builder = make_builder

    def get_batch(self, index: int) -> Sequence[EnvGroupBuilder]:
        start = index * self.groups_per_batch
        return [
            self.make_builder(task) for task in self.order[start : start + self.groups_per_batch]
        ]

    def __len__(self) -> int:
        return len(self.order) // self.groups_per_batch


@chz.chz
class EltDatasetBuilder(RLDatasetBuilder):
    """Discover releases, admit tasks, split by family, and build train and eval datasets."""

    releases_root: str
    attempts_root: str
    model_name: str
    renderer_name: str
    group_size: int = 8
    groups_per_batch: int = 8
    epochs: int = 4
    eval_families: int = 5
    seed: int = 0
    max_tokens: int = 10240
    context_length: int = 65536
    grader_concurrency: int = 8
    grader_deadline_s: float | None = None
    agent: AgentConfig = AgentConfig()
    grader_command: tuple[str, ...] = ()

    async def __call__(self) -> tuple[EltDataset, EltDataset | None]:
        tasks = discover_tasks(Path(self.releases_root))
        admitted, excluded = await asyncio.to_thread(
            admit_tasks,
            tasks,
            agent=self.agent,
        )
        for exclusion in excluded:
            logger.warning("excluded %s: %s", exclusion.task_id, exclusion.reason)
        train, evaluation = split_by_family(
            [admission.task for admission in admitted], self.eval_families, self.seed
        )
        if not train:
            raise ValueError(
                f"no training tasks: {len(tasks)} found, {len(admitted)} admitted, "
                f"{len(evaluation)} held out for evaluation"
            )
        logger.info(
            "tasks: %d found, %d admitted, %d train, %d eval (%s)",
            len(tasks),
            len(admitted),
            len(train),
            len(evaluation),
            ", ".join(task.task_id for task in evaluation),
        )
        grader = GraderConfig(
            attempts_root=Path(self.attempts_root),
            grader_deadline_s=self.grader_deadline_s,
            command=self.grader_command,
        )

        def builder(group_size: int) -> Callable[[TaskRef], EltGroupBuilder]:
            return lambda task: EltGroupBuilder(
                task=task,
                group_size=group_size,
                model_name=self.model_name,
                renderer_name=self.renderer_name,
                grader=grader,
                grader_concurrency=self.grader_concurrency,
                agent=self.agent,
            )

        train_dataset = EltDataset(
            train,
            groups_per_batch=self.groups_per_batch,
            epochs=self.epochs,
            seed=self.seed,
            shuffle=True,
            make_builder=builder(self.group_size),
        )
        eval_dataset = (
            EltDataset(
                evaluation,
                groups_per_batch=len(evaluation),
                epochs=1,
                seed=self.seed,
                shuffle=False,
                make_builder=builder(1),
            )
            if evaluation
            else None
        )
        return train_dataset, eval_dataset
