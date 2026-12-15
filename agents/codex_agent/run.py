"""Codex Agent runner for ELT-Bench.

Uses the OpenAI Agents SDK (`openai-agents`) to drive a Codex-family model
(e.g. ``gpt-5-codex``) against each ELT task in ``../../elt-bench/``. For
every database it:

  1. Resets the configured Snowflake, Databricks, or Redshift namespace on
     the host (the agent never sees the separate credential file).
  2. Copies the destination-specific task inputs into the
     per-run output directory, which is bind-mounted as ``/workspace``
     inside a fresh ``elt-swe`` Docker container on the
     ``elt-docker_elt_network`` network.
  3. Drives an ``Agent`` with the two Codex-native tools shipped by the
     SDK — ``shell`` (``ShellTool`` in local-environment mode) and
     ``apply_patch`` (``ApplyPatchTool``). The ``ShellExecutor`` and
     ``ApplyPatchEditor`` we plug in route every operation through
     ``docker exec`` into the per-task container, so the agent only sees
     paths under ``/workspace`` and only its own container's filesystem.
     The host process owns the LLM call but never executes agent-issued
     work itself. A separate submit tool records the final outcome.
  4. Streams the run, captures the trajectory, and writes
     ``codex/result.json`` plus ``codex/stats.json`` with the transcript,
     turn count, token usage, and final status.

Usage:
    export OPENAI_API_KEY=...
    python run.py --destination snowflake --suffix eltbench --model gpt-5-codex
"""

from __future__ import annotations

import argparse
import asyncio
import codecs
import datetime
import json
import logging
import posixpath
import shlex
import shutil
import subprocess
import sys
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agents import (
    Agent,
    ApplyPatchOperation,
    ApplyPatchResult,
    ApplyPatchTool,
    MaxTurnsExceeded,
    ModelSettings,
    Runner,
    ShellCallOutcome,
    ShellCommandOutput,
    ShellCommandRequest,
    ShellResult,
    ShellTool,
    StopAtTools,
    Usage,
    apply_diff,
    function_tool,
)

AGENTS_DIR = Path(__file__).resolve().parents[1]
if str(AGENTS_DIR) not in sys.path:
    sys.path.insert(0, str(AGENTS_DIR))

from common import (  # noqa: E402
    DestinationPreparationError,
    Submission,
    adapt_prompt,
    destination_choices,
    get_destination,
    prepare_destination,
    resolve_benchmark_path,
    resolve_inputs_path,
)


# ---------- logging ----------

logger = logging.getLogger("codex_agent")
logger.setLevel(logging.DEBUG)

LOG_DIR = AGENTS_DIR / "logs/codex"
LOG_DIR.mkdir(parents=True, exist_ok=True)
_ts = datetime.datetime.now().strftime("%Y%m%d@%H%M%S")
_fmt = logging.Formatter(
    "[%(asctime)s %(levelname)s %(name)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
_file = logging.FileHandler(LOG_DIR / f"run-{_ts}.log", encoding="utf-8")
_file.setFormatter(_fmt)
_file.setLevel(logging.DEBUG)
_std = logging.StreamHandler(sys.stdout)
_std.setFormatter(_fmt)
_std.setLevel(logging.INFO)
logger.addHandler(_file)
logger.addHandler(_std)


# ---------- constants ----------

IMAGE_NAME = "elt-swe"
NETWORK_NAME = "elt-docker_elt_network"
CONTAINER_WORKDIR = "/workspace"
DEFAULT_BASH_TIMEOUT_SEC = 600
FILE_IO_TIMEOUT_SEC = 120
MAX_SHELL_OUTPUT_CHARS = 16_000
SHELL_TIMEOUT_GRACE_SEC = 0.25
_SHELL_OUTPUT_OMITTED = "\n[... shell output shortened ...]\n"

SYSTEM_PROMPT_TEMPLATE = """You are a data engineer skilled in databases, SQL, and building ELT pipelines.

You are running inside Docker container `{container}` ({image} image on the
{network} network). Your working directory is `{container_workdir}`. Your
tools (`shell`, `apply_patch`) execute inside this container — paths are
relative to {container_workdir}, and only files under {container_workdir} are
visible. You may only modify files under {container_workdir}/elt.

Your goal is to build an ELT pipeline by extracting data from multiple sources, such as custom APIs, PostgreSQL, MongoDB, flat files, and the cloud service S3.
The extracted data will be loaded into a target system, Snowflake, followed by writing transformation queries to construct final tables for downstream use.
This task is divided into two stages:
1. Data Extraction and Loading – Using Airbyte's Terraform provider.
2. Data Transformation – Using the DBT Project workflow for Snowflake.

TOOL USAGE:
  - shell: run shell commands inside the container — terraform, dbt, python,
    psql, plus everyday utilities (cat, ls, grep, find, rg, head, tail) for
    reading and searching files. Request targeted output (relevant lines or
    schema fields), and run long commands separately from other commands.
  - apply_patch: create, update, move, or delete files using the V4A diff
    format. Use this for all file edits.

Use a tool in every turn. A progress message alone will pause work.
Wait for the tool result before deciding the next step. Call submit on its
own after verifying both stages or reaching a genuine blocker.
"""

TASK_INSTRUCTION = """We're currently building the ELT pipeline using Airbyte Terraform and DBT. Here's the detailed instruction:

INSTRUCTIONS:
 # Stage 1: Data Extraction and Loading Hints#
1. Initialize the Airbyte Provider: Use /workspace/config.yaml to configure the username, password, and server URL in /workspace/elt/main.tf. You can refer to /workspace/documentation/airbyte_Provider.md, then run `terraform init`.
• Important: You must not modify any provided code in /workspace/elt/main.tf.
2. Configure Sources and Destinations: Use /workspace/config.yaml to set up the listed sources and destinations in in Terraform file located in /workspace/elt. The values in config.yaml represent the actual configurations required for the project.
3. Refer to Documentation for Configuration Guidance: You must consult the Airbyte documentation located in /workspace/documentation to understand how to configure sources and destinations.
• Important: The values in the documentation are for reference only. DO NOT use them directly. And you must not fill the fields with random values or placeholders. Instead, fill in the fields based on the field names in /workspace/documentation and the realistic values specified in /workspace/config.yaml. The field names in /workspace/documentation and /workspace/config.yaml may not match exactly. In such cases, you need to infer values for certain fields. If you forget the realistic values for configuring sources and destinations in Terraform file located in /workspace/elt, you must go back and read /workspace/config.yaml to retrieve them.
4. Establish Connections: After creating sources and destinations, establish connections between them by following /workspace/documentation/connection.md. For each connection, include the name and sync_mode fields in configuration.streams to streamline only the tables defined in /workspace/config.yaml.
5. Apply the Configuration: Once all necessary configurations are written, run `terraform apply` to create the resources.
6. Retrieve Connection IDs: After successfully creating sources, destinations and connections, obtain the connection IDs for all newly created connections from the terraform.tfstate file, as these will be needed to trigger the jobs.
7. Trigger Sync Jobs: For each connection ID, trigger the job using the Airbyte API (refer to /workspace/documentation/trigger_job.md and use /workspace/config.yaml to retrieve the required values).
8. Monitor Job Status: After all jobs have been triggered, check the status of all jobs by running `python /workspace/check_job_status.py --server <server> --username <username> --password <password>` (replace <server>, <username>, and <password> with the actual values). Keep checking until all jobs have completed. Proceed to the next stage only if all data extraction and loading jobs are successful. If any job fails, fix it and retry before moving on.
9. Error Handling: If an error occurs, DO NOT modify any provided files. Instead, verify the configuration against the provided documentation and review previous steps to identify and resolve the issue. If the issue persists after multiple retries, terminate the task.

#  Stage 2: Data Transformation Hints#
1. Initialize the DBT Project: Set up a new DBT project by configuring it with /workspace/config.yaml, and remove the example directory under the models directory.
2. Understand the Data Model: Review data_model.yaml in /workspace to understand the required data models and their column descriptions. Then, write SQL queries to generate these defined data models, referring to the files in the /workspace/schemas directory to understand the schemas of source tables.
• Important: Write a separate query for each data model, and if using any DBT project variables, ensure they have already been declared.
3. Validate Table Locations: Ensure all SQL queries reference the correct database and schema names for source tables. If you encounter a "table not found" error, refer to /workspace/config.yaml to obtain the correct configuration. If the table does not exist, the issue is likely due to a failure in data extraction and loading in Stage 1, and you should return to Stage 1 to resolve it.
4. Run the DBT Project: Execute `dbt run` to apply transformations and generate the final data models in Snowflake, fixing any errors reported by DBT.
5. Terminate the Task: Terminate the task if all transformations align with data_model.yaml and the final tables in Snowflake are accurate and verified. Alternatively, terminate if you are unable to resolve the issues after multiple retries.

Call submit with a message reporting the outcome:
    RESULT: SUCCESS   — pipeline built and final tables populated
    RESULT: FAIL: <short reason>
"""


# ---------- helpers ----------

def _run(cmd: list[str], check: bool = True, **kw: Any) -> subprocess.CompletedProcess:
    logger.debug("$ %s", " ".join(cmd))
    return subprocess.run(cmd, check=check, text=True, capture_output=True, **kw)


def ensure_container(container_name: str, mnt_dir: Path) -> None:
    """(Re)create a fresh ELT container with `mnt_dir` bind-mounted to /workspace."""
    existing = _run(
        ["docker", "ps", "-aq", "-f", f"name=^{container_name}$"], check=False
    ).stdout.strip()
    if existing:
        logger.info("Removing existing container %s", container_name)
        _run(["docker", "rm", "-f", container_name], check=False)

    mnt_abs = str(mnt_dir.resolve())
    logger.info("Starting container %s (mount %s -> %s)", container_name, mnt_abs, CONTAINER_WORKDIR)
    _run([
        "docker", "run", "-d", "--rm",
        "--name", container_name,
        "--network", NETWORK_NAME,
        "-v", f"{mnt_abs}:{CONTAINER_WORKDIR}",
        "-w", CONTAINER_WORKDIR,
        "-e", "DBT_LOG_PATH=/tmp/elt-dbt-logs",
        IMAGE_NAME,
        "sleep", "infinity",
    ])


def stop_container(container_name: str) -> None:
    _run(["docker", "rm", "-f", container_name], check=False)


def copy_initial_files(src: Path, dst: Path) -> None:
    """Mirror `src` contents into `dst` (like `cp -r src/. dst/`)."""
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        if item.name.endswith("_credential.json"):
            continue
        target = dst / item.name
        if item.is_dir():
            shutil.copytree(item, target, dirs_exist_ok=True)
        else:
            shutil.copy2(item, target)


@dataclass
class _ShellCapture:
    head: str = ""
    tail: str = ""
    length: int = 0

    def add(self, text: str, limit: int) -> None:
        self.length += len(text)
        if limit:
            self.head += text[:max(0, limit - len(self.head))]
            self.tail = (self.tail + text)[-limit:]

    def preview(self, limit: int) -> str:
        if self.length <= limit:
            return self.head
        if limit <= len(_SHELL_OUTPUT_OMITTED) + 1:
            return self.tail[-limit:] if limit else ""
        keep = limit - len(_SHELL_OUTPUT_OMITTED)
        prefix = keep // 2
        return self.head[:prefix] + _SHELL_OUTPUT_OMITTED + self.tail[-(keep - prefix):]


async def _capture_shell_stream(stream: asyncio.StreamReader, limit: int) -> _ShellCapture:
    capture = _ShellCapture()
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    while chunk := await stream.read(8192):
        capture.add(decoder.decode(chunk), limit)
    capture.add(decoder.decode(b"", final=True), limit)
    return capture


async def _capture_shell_output(proc: asyncio.subprocess.Process, limit: int) -> tuple[str, str]:
    assert proc.stdout is not None and proc.stderr is not None
    stdout, stderr = await asyncio.gather(
        _capture_shell_stream(proc.stdout, limit), _capture_shell_stream(proc.stderr, limit)
    )
    await proc.wait()
    # Reserve room for diagnostics even when stdout alone would fill the response.
    stderr_room = min(stderr.length, max(1, limit // 2)) if limit else 0
    stdout_room = min(stdout.length, limit - stderr_room)
    return stdout.preview(stdout_room), stderr.preview(limit - stdout_room)


async def _docker_exec(
    container_name: str,
    argv: list[str],
    *,
    stdin_data: str | None = None,
    timeout_sec: float = DEFAULT_BASH_TIMEOUT_SEC,
    output_limit: int | None = None,
) -> tuple[int, str, str]:
    """Run `argv` inside `container_name` via `docker exec`. Returns (rc, stdout, stderr)."""
    if output_limit is not None and stdin_data is not None:
        raise ValueError("bounded shell capture does not support stdin")
    deadline = asyncio.get_running_loop().time() + timeout_sec
    flags = ["-w", CONTAINER_WORKDIR]
    if stdin_data is not None:
        flags.append("-i")
    proc = await asyncio.create_subprocess_exec(
        "docker", "exec", *flags, container_name, *argv,
        stdin=asyncio.subprocess.PIPE if stdin_data is not None else None,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    async def read_output() -> tuple[str, str]:
        if output_limit is not None:
            return await _capture_shell_output(proc, output_limit)
        out, err = await proc.communicate(
            stdin_data.encode("utf-8") if stdin_data is not None else None
        )
        return out.decode("utf-8", errors="replace"), err.decode("utf-8", errors="replace")

    try:
        out, err = await asyncio.wait_for(
            read_output(), timeout=max(0, deadline - asyncio.get_running_loop().time())
        )
    except (asyncio.TimeoutError, asyncio.CancelledError):
        if proc.returncode is None:
            with suppress(ProcessLookupError):
                proc.kill()
        await proc.communicate()
        raise
    return proc.returncode if proc.returncode is not None else -1, out, err


# ---------- Codex-native tools (closed over the per-task container) ----------

def _workspace_patch_path(path: str) -> str:
    """Resolve the SDK's relative or absolute path inside the container workspace."""
    normalized = posixpath.normpath(posixpath.join(CONTAINER_WORKDIR, path))
    if not normalized.startswith(CONTAINER_WORKDIR + "/"):
        raise ValueError(f"file path must be under {CONTAINER_WORKDIR}, got: {path}")
    return normalized


def make_shell_tool(container_name: str) -> ShellTool:
    """Return a ShellTool (next-generation) whose executor runs commands inside `container_name`.

    The model emits a list of shell command strings; we run each via
    ``docker exec bash -lc`` and return a ``ShellResult`` with per-command
    stdout/stderr/exit-code.
    """

    async def executor(req: ShellCommandRequest) -> ShellResult:
        action = req.data.action
        commands = list(action.commands)
        timeout_sec = min(
            DEFAULT_BASH_TIMEOUT_SEC,
            max(0.001, action.timeout_ms / 1000) if action.timeout_ms else DEFAULT_BASH_TIMEOUT_SEC,
        )
        output_limit = (
            MAX_SHELL_OUTPUT_CHARS if action.max_output_length is None
            else min(MAX_SHELL_OUTPUT_CHARS, max(0, action.max_output_length))
        )
        clock = asyncio.get_running_loop().time
        deadline = clock() + timeout_sec
        outputs: list[ShellCommandOutput] = []
        share, extra = divmod(output_limit, max(1, len(commands)))
        for index, cmd in enumerate(commands):
            limit = share + int(index < extra)
            try:
                remaining = deadline - clock()
                if remaining <= 0:
                    raise asyncio.TimeoutError
                rc, out, err = await _docker_exec(
                    container_name,
                    # Killing the docker client alone can leave a command running in
                    # the container. Set an in-container backstop slightly later.
                    [
                        "timeout", "--kill-after=1s",
                        f"{remaining + SHELL_TIMEOUT_GRACE_SEC:.3f}s", "bash", "-lc", cmd,
                    ],
                    timeout_sec=remaining,
                    output_limit=limit,
                )
            except asyncio.TimeoutError:
                outputs.append(
                    ShellCommandOutput(
                        command=cmd,
                        stdout="",
                        stderr=f"TIMEOUT: shell call exceeded {timeout_sec:g}s"[:limit],
                        outcome=ShellCallOutcome(type="timeout"),
                    )
                )
                # Stop running further commands after a timeout.
                break
            outputs.append(
                ShellCommandOutput(
                    command=cmd,
                    stdout=out,
                    stderr=err,
                    outcome=ShellCallOutcome(type="exit", exit_code=rc),
                )
            )
        return ShellResult(output=outputs, max_output_length=output_limit)

    return ShellTool(executor=executor, environment={"type": "local"})


class ContainerApplyPatchEditor:
    """ApplyPatchEditor that performs file ops inside a Docker container.

    Uses ``apply_diff`` from the Agents SDK to materialize V4A diffs, then
    routes the resulting reads/writes through ``docker exec``. All paths are
    constrained to /workspace.
    """

    def __init__(self, container_name: str) -> None:
        self.container_name = container_name

    async def _read(self, path: str) -> str:
        rc, out, err = await _docker_exec(
            self.container_name, ["cat", path], timeout_sec=FILE_IO_TIMEOUT_SEC
        )
        if rc != 0:
            raise RuntimeError(f"cat {path} failed (rc={rc}): {err.strip()}")
        return out

    async def _write(self, path: str, text: str) -> None:
        qpath = shlex.quote(path)
        cmd = f"mkdir -p \"$(dirname {qpath})\" && cat > {qpath}"
        rc, _, err = await _docker_exec(
            self.container_name,
            ["bash", "-lc", cmd],
            stdin_data=text,
            timeout_sec=FILE_IO_TIMEOUT_SEC,
        )
        if rc != 0:
            raise RuntimeError(f"write {path} failed (rc={rc}): {err.strip()}")

    async def _delete(self, path: str) -> None:
        rc, _, err = await _docker_exec(
            self.container_name, ["rm", "-f", path], timeout_sec=FILE_IO_TIMEOUT_SEC
        )
        if rc != 0:
            raise RuntimeError(f"rm {path} failed (rc={rc}): {err.strip()}")

    async def _move(self, src: str, dst: str) -> None:
        qsrc, qdst = shlex.quote(src), shlex.quote(dst)
        rc, _, err = await _docker_exec(
            self.container_name,
            ["bash", "-lc", f"mkdir -p \"$(dirname {qdst})\" && mv {qsrc} {qdst}"],
            timeout_sec=FILE_IO_TIMEOUT_SEC,
        )
        if rc != 0:
            raise RuntimeError(f"mv {src} -> {dst} failed (rc={rc}): {err.strip()}")

    async def create_file(self, op: ApplyPatchOperation) -> ApplyPatchResult:
        try:
            path = _workspace_patch_path(op.path)
            text = apply_diff("", op.diff or "", mode="create")
            await self._write(path, text)
        except Exception as e:
            return ApplyPatchResult(status="failed", output=f"create_file failed: {e}")
        return ApplyPatchResult(status="completed", output=f"created {path}")

    async def update_file(self, op: ApplyPatchOperation) -> ApplyPatchResult:
        try:
            path = _workspace_patch_path(op.path)
            move_to = _workspace_patch_path(op.move_to) if op.move_to is not None else None
            existing = await self._read(path)
            new_text = apply_diff(existing, op.diff or "")
            await self._write(path, new_text)
            if move_to is not None and move_to != path:
                await self._move(path, move_to)
                return ApplyPatchResult(
                    status="completed",
                    output=f"updated and moved {path} -> {move_to}",
                )
        except Exception as e:
            return ApplyPatchResult(status="failed", output=f"update_file failed: {e}")
        return ApplyPatchResult(status="completed", output=f"updated {path}")

    async def delete_file(self, op: ApplyPatchOperation) -> ApplyPatchResult:
        try:
            path = _workspace_patch_path(op.path)
            await self._delete(path)
        except Exception as e:
            return ApplyPatchResult(status="failed", output=f"delete_file failed: {e}")
        return ApplyPatchResult(status="completed", output=f"deleted {path}")


def make_apply_patch_tool(container_name: str) -> ApplyPatchTool:
    return ApplyPatchTool(editor=ContainerApplyPatchEditor(container_name))


def build_tools(container_name: str) -> list[Any]:
    return [
        make_shell_tool(container_name),
        make_apply_patch_tool(container_name),
    ]


# ---------- trajectory capture ----------

class TrajectoryRecorder:
    """Collects Agents SDK stream events into a JSON-serializable transcript."""

    def __init__(self) -> None:
        self.turns: list[dict[str, Any]] = []
        self.num_turns: int = 0
        self.total_cost_usd: float | None = None
        self.usage: dict[str, Any] | None = None
        self.is_error: bool = False
        self.final_text: str = ""
        self.submission = Submission("submit")
        self.combined_usage = Usage()

    @staticmethod
    def _safe_dump(obj: Any) -> Any:
        if hasattr(obj, "model_dump"):
            try:
                return obj.model_dump(mode="json")
            except Exception:
                pass
        if hasattr(obj, "to_dict"):
            try:
                return obj.to_dict()
            except Exception:
                pass
        return repr(obj)

    @staticmethod
    def _attr(obj: Any, key: str, default: Any = None) -> Any:
        """Read `key` from either a pydantic-style attr or a plain dict."""
        if obj is None:
            return default
        if isinstance(obj, dict):
            return obj.get(key, default)
        return getattr(obj, key, default)

    def record_run_item(self, item: Any) -> None:
        item_type = getattr(item, "type", item.__class__.__name__)
        raw = getattr(item, "raw_item", None)

        if item_type == "message_output_item":
            text = ""
            content = self._attr(raw, "content")
            if isinstance(content, list):
                for c in content:
                    t = self._attr(c, "text")
                    if isinstance(t, str):
                        text += t
            elif isinstance(content, str):
                text = content
            if text:
                self.final_text = text
                logger.debug("assistant message:\n%s", text)
                logger.info("assistant: %s", text.strip()[:500])
            self.turns.append({
                "type": "message",
                "role": "assistant",
                "text": text,
                "raw": self._safe_dump(raw),
            })

        elif item_type == "tool_call_item":
            self.num_turns += 1
            raw_type = self._attr(raw, "type")
            is_shell_call = (
                raw_type in ("local_shell_call", "shell_call")
                or (isinstance(raw_type, str) and raw_type.endswith("shell_call"))
                or self._attr(raw, "action") is not None
                and isinstance(self._attr(self._attr(raw, "action"), "commands"), list)
            )
            if is_shell_call:
                name = "shell"
                action = self._attr(raw, "action")
                args = self._safe_dump(action) if action is not None else None
            else:
                name = (
                    self._attr(raw, "name")
                    or self._attr(raw, "tool_name")
                    or raw_type
                    or "?"
                )
                args = self._attr(raw, "arguments")
                if args is None:
                    args = self._attr(raw, "input")
            args_preview = args if isinstance(args, str) else json.dumps(args, default=str)
            logger.debug("tool_call %s args:\n%s", name, args_preview)
            logger.info("tool_call %s: %s", name, args_preview[:300])
            self.turns.append({
                "type": "tool_call",
                "name": name,
                "arguments": args,
                "raw": self._safe_dump(raw),
            })

        elif item_type == "tool_call_output_item":
            output = getattr(item, "output", None)
            if output is None:
                output = self._attr(raw, "output")
            text = output if isinstance(output, str) else json.dumps(output, default=str)
            preview = text.strip().replace("\n", " ⏎ ")[:500]
            logger.debug("tool_output:\n%s", text)
            logger.info("tool_output: %s", preview)
            self.turns.append({
                "type": "tool_output",
                "output": output,
                "raw": self._safe_dump(raw),
            })

        elif item_type == "reasoning_item":
            self.turns.append({
                "type": "reasoning",
                "raw": self._safe_dump(raw),
            })

        else:
            self.turns.append({"type": item_type, "raw": self._safe_dump(raw)})

    def record_error(self, exc: BaseException) -> None:
        self.is_error = True
        self.final_text = f"ERROR: {exc}"
        logger.error("agent error: %s", exc)
        self.turns.append({"type": "error", "error": repr(exc)})

    def finalize_usage(self, run_result: Any) -> None:
        usage_obj: Any = None
        try:
            ctx = getattr(run_result, "context_wrapper", None)
            if ctx is not None:
                usage_obj = getattr(ctx, "usage", None)
        except Exception:
            usage_obj = None
        if usage_obj is None:
            return
        self.combined_usage.add(usage_obj)
        usage_obj = self.combined_usage
        snapshot: dict[str, Any] = {}
        for field in (
            "requests",
            "input_tokens",
            "output_tokens",
            "total_tokens",
        ):
            val = getattr(usage_obj, field, None)
            if val is not None:
                snapshot[field] = val
        details = getattr(usage_obj, "input_tokens_details", None)
        if details is not None:
            snapshot["input_tokens_details"] = self._safe_dump(details)
        details = getattr(usage_obj, "output_tokens_details", None)
        if details is not None:
            snapshot["output_tokens_details"] = self._safe_dump(details)
        if snapshot:
            self.usage = snapshot


# ---------- the main loop ----------

def build_agent(name, system_prompt, model, container_name, recorder):
    @function_tool
    def submit(message: str) -> str:
        """Finish this task with a brief report of verified work or a blocker."""
        recorder.submission.message = message
        return message

    return Agent(
        name=name,
        instructions=system_prompt,
        tools=[*build_tools(container_name), submit],
        tool_use_behavior=StopAtTools(stop_at_tool_names=["submit"]),
        model=model,
        model_settings=ModelSettings(),
    )


async def run_until_submitted(agent, recorder: TrajectoryRecorder, prompt: str, max_turns: int) -> None:
    history = prompt
    remaining = max_turns
    while remaining > 0:
        result = Runner.run_streamed(agent, input=history, max_turns=remaining)
        progressed = False
        try:
            async for event in result.stream_events():
                if event.type == "run_item_stream_event":
                    item = event.item
                    if item.type == "tool_call_output_item" and recorder._attr(item.raw_item, "type") in {
                        "shell_call_output", "apply_patch_call_output",
                    }:
                        progressed = True
                    recorder.record_run_item(item)
        except MaxTurnsExceeded:
            return
        finally:
            recorder.finalize_usage(result)
        if recorder.submission.message is not None:
            recorder.final_text = recorder.submission.message
            return
        remaining -= max(1, len(result.raw_responses))
        if remaining <= 0:
            return
        follow_up = recorder.submission.follow_up(progressed=progressed)
        if not follow_up:
            return
        # Preserve native shell/patch calls and outputs, including the original IDs.
        history = [*result.to_input_list(), {"role": "user", "content": follow_up}]
        recorder.turns.append({"type": "continuation", "text": follow_up})


async def run_task(
    db: str,
    destination: str,
    credential: str | None,
    experiment_id: str,
    output_root: Path,
    inputs_root: Path,
    model: str,
    max_turns: int,
    overwrite: bool,
) -> None:
    instance_id = f"{experiment_id}/{db}"
    out_dir = output_root / instance_id
    result_path = out_dir / "codex" / "result.json"

    if result_path.exists() and not overwrite:
        logger.info("Skipping %s (result exists)", instance_id)
        return
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    db_ts = datetime.datetime.now().strftime("%Y%m%d@%H%M%S")
    db_log_path = LOG_DIR / f"{experiment_id}-{db}-{db_ts}.log"
    db_handler = logging.FileHandler(db_log_path, encoding="utf-8")
    db_handler.setFormatter(_fmt)
    db_handler.setLevel(logging.DEBUG)
    logger.addHandler(db_handler)

    logger.info("=== Running %s (log: %s) ===", instance_id, db_log_path)

    try:
        await _run_task_body(
            db=db,
            destination=destination,
            credential=credential,
            instance_id=instance_id,
            experiment_id=experiment_id,
            out_dir=out_dir,
            result_path=result_path,
            inputs_root=inputs_root,
            model=model,
            max_turns=max_turns,
        )
    finally:
        logger.removeHandler(db_handler)
        db_handler.close()


async def _run_task_body(
    db: str,
    destination: str,
    credential: str | None,
    instance_id: str,
    experiment_id: str,
    out_dir: Path,
    result_path: Path,
    inputs_root: Path,
    model: str,
    max_turns: int,
) -> None:
    task_input_dir = inputs_root / db

    # A failed reset means stale warehouse state: abort this attempt before
    # any container, agent session, or evaluation can observe it.
    namespace = prepare_destination(destination, task_input_dir, credential)
    logger.info("Prepared %s destination namespace %s", destination, namespace)

    # Copy seed files into the mount dir.
    copy_initial_files(task_input_dir, out_dir)

    # Spin up the container.
    container_name = f"{experiment_id}-{db}"
    ensure_container(container_name, out_dir)

    system_prompt = adapt_prompt(SYSTEM_PROMPT_TEMPLATE, destination).format(
        db=db,
        container=container_name,
        image=IMAGE_NAME,
        network=NETWORK_NAME,
        container_workdir=CONTAINER_WORKDIR,
    )

    recorder = TrajectoryRecorder()
    agent = build_agent(f"codex-{db}", system_prompt, model, container_name, recorder)
    destination_name = get_destination(destination).display_name
    prompt = (
        f"Build the ELT pipeline for the `{db}` now. "
        f"All configuration values (including the {destination_name} namespace) "
        "must come from /workspace/config.yaml.\n\n"
        f"{adapt_prompt(TASK_INSTRUCTION, destination)}"
    )

    try:
        await run_until_submitted(agent, recorder, prompt, max_turns)
    except Exception as e:
        logger.exception("Codex session raised: %s", e)
        recorder.record_error(e)
    finally:
        stop_container(container_name)

    # Persist result.
    (out_dir / "codex").mkdir(parents=True, exist_ok=True)
    result_json = {
        "instance_id": instance_id,
        "db": db,
        "model": model,
        **recorder.submission.result(error=recorder.is_error),
        "num_turns": recorder.num_turns,
        "total_cost_usd": recorder.total_cost_usd,
        "usage": recorder.usage,
        "result": recorder.final_text,
        "trajectory": recorder.turns,
    }
    with open(result_path, "w") as f:
        json.dump(result_json, f, indent=2, default=str)
    logger.info("Wrote %s", result_path)

    stats_path = out_dir / "codex" / "stats.json"
    stats_json = {
        "instance_id": instance_id,
        "db": db,
        "model": model,
        "num_turns": recorder.num_turns,
        "total_cost_usd": recorder.total_cost_usd,
        "usage": recorder.usage,
    }
    with open(stats_path, "w") as f:
        json.dump(stats_json, f, indent=2, default=str)
    logger.info("Wrote %s", stats_path)


async def main_async(args: argparse.Namespace) -> None:
    base_id = f"{args.model.split('/')[-1]}-{args.suffix}" if args.suffix else args.model.split("/")[-1]
    experiment_id = f"codex-{base_id}-{args.destination}"
    output_root = Path(args.output_dir)
    inputs_root = resolve_inputs_path(args.destination, args.test_path)
    elt_bench_root = resolve_benchmark_path(args.destination, args.elt_bench)

    if not inputs_root.is_dir():
        raise SystemExit(f"inputs dir not found: {inputs_root}")
    if not elt_bench_root.is_dir():
        raise SystemExit(f"elt-bench dir not found: {elt_bench_root}")

    databases = sorted(p.name for p in elt_bench_root.iterdir() if p.is_dir())
    if args.only:
        wanted = set(args.only.split(","))
        databases = [d for d in databases if d in wanted]
    if args.limit and args.limit > 0:
        databases = databases[: args.limit]

    logger.info("Experiment %s — %d tasks", experiment_id, len(databases))

    failures = 0
    for db in databases:
        try:
            await run_task(
                db=db,
                destination=args.destination,
                credential=args.credential,
                experiment_id=experiment_id,
                output_root=output_root,
                inputs_root=inputs_root,
                model=args.model,
                max_turns=args.max_turns,
                overwrite=args.overwrite,
            )
        except DestinationPreparationError as exc:
            failures += 1
            logger.error("Task %s aborted before the agent session: %s", db, exc)
        except Exception:
            logger.exception("Task %s failed", db)
    if failures:
        raise SystemExit(f"{failures} task(s) aborted: destination preparation failed")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run Codex (OpenAI Agents SDK) on ELT-Bench.")
    p.add_argument("--destination", choices=destination_choices(), default="snowflake")
    p.add_argument(
        "--credential",
        help="Optional host-side destination credential JSON override.",
    )
    p.add_argument("--model", default="openai/gpt-5.4-2026-03-05",
                   help="OpenAI model id (e.g. gpt-5-codex, gpt-5, gpt-4.1).")
    p.add_argument("--suffix", "-s", default="eltbench", help="Experiment id suffix.")
    p.add_argument("--max_turns", type=int, default=100)
    p.add_argument("--test_path", "-t",
                   help="Per-task inputs directory (default: destination-specific).")
    p.add_argument("--elt_bench",
                   help="Task directory (default: elt-bench/<destination>).")
    p.add_argument("--output_dir", default=str(AGENTS_DIR / "output"))
    p.add_argument("--only", default="", help="Comma-separated DBs to run (default: all).")
    p.add_argument("--limit", type=int, default=100,
                   help="Run only the first N DBs (after --only filter). "
                        "Default 100; pass 0 for no limit.")
    p.add_argument("--overwrite", action="store_true",
                   help="Rerun tasks even if result.json already exists.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
