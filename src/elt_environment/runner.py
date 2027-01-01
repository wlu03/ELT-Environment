"""Own an attempt's process, public workspace, provider bridge and cleanup."""

from __future__ import annotations

import asyncio
import fcntl
import hashlib
import json
import logging
import os
import re
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import time
import uuid
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import yaml

from elt_environment.agent_worker import (
    DUCKDB_AGENTS,
    MINIMAX_CODE_IMAGE,
    OPENHANDS_DUCKDB_IMAGE,
    OPENHANDS_RELEASE,
    SHORTLIST_AGENTS,
    SHORTLIST_IMAGE,
    SWE_RUNTIME_FAILURES,
    SWE_STARTUP_FAILURES,
    load,
)
from elt_environment import explicit_finish, pilot_trace as trace
from elt_environment.artifact import DBT_SUFFIXES, MAX_PROJECT_BYTES, MAX_PROJECT_FILES, PROJECT_SUFFIXES
from elt_environment.duckdb_target import (
    cleanup_duckdb_storage, stage_duckdb_input, task_settings, validate_duckdb_workspace,
)

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
AGENTS = ("spider", "swe", "openhands", "codex", "claude", *SHORTLIST_AGENTS)
DUCKDB_SDK_AGENTS = frozenset({"claude", "openhands"})
DUCKDB_RELAY_AGENTS = DUCKDB_SDK_AGENTS.union(SHORTLIST_AGENTS)
DUCKDB_ARTIFACT_AGENTS = DUCKDB_RELAY_AGENTS.union(("codex", "spider"))
IMAGES = {
    "spider": "elt_agent-image",
    "swe": "elt-swe",
    "codex": "elt-swe",
    "claude": "elt-swe-claude",
    "openhands": f"elt-swe-openhands:{OPENHANDS_RELEASE}",
}
MODULES = {
    "spider": ("docker", "gymnasium", "pandas", "requests", "snowflake.connector", "yaml"),
    "swe": ("sweagent", "swerex", "litellm", "yaml"),
    "codex": ("agents", "openai", "yaml"),
    "claude": ("claude_agent_sdk", "yaml"),
    "openhands": ("openhands.sdk", "openhands.tools", "yaml"),
    **dict.fromkeys(SHORTLIST_AGENTS, ()),  # Dependencies are in the toolchain image.
}


@dataclass(frozen=True)
class AgentConfig:
    agent: str = "spider"
    inputs_root: str = ""
    python: str = sys.executable
    agents_root: str = str(PROJECT_ROOT / "agents")
    attempts_root: str = str(PROJECT_ROOT / ".state/agent-attempts")
    network: str = "elt-docker_elt_network"
    image: str | None = None
    duckdb_local_root: str | None = None
    duckdb_control_port: int | None = None
    agent_feedback: bool = False
    max_turns: int = 100
    max_tokens: int = 10240
    context_length: int = 65536
    timeout_s: float = 7200
    bridge_bind_host: str = "127.0.0.1"
    bridge_container_host: str = "host.docker.internal"

    def validate(self):
        if self.agent not in AGENTS:
            raise ValueError(f"agent must be one of {', '.join(AGENTS)}")
        if not self.inputs_root or not Path(self.inputs_root).is_dir():
            raise ValueError("inputs_root must contain installed development tasks")
        if min(self.max_turns, self.max_tokens, self.context_length, self.timeout_s) <= 0:
            raise ValueError("turn, token, context and timeout limits must be positive")
        if self.max_tokens >= self.context_length:
            raise ValueError("max_tokens must leave room for the prompt")
        local_relay = self.agent in DUCKDB_SDK_AGENTS and self.duckdb_control_port is not None
        if self.agent in DUCKDB_SDK_AGENTS and self.bridge_bind_host == "127.0.0.1" and not local_relay:
            raise ValueError("container model calls require bridge_bind_host=0.0.0.0")


def worker_environment() -> dict[str, str]:
    names = (
        "PATH",
        "LANG",
        "LC_ALL",
        "TMPDIR",
        "SYSTEMROOT",
        "DOCKER_HOST",
        "DOCKER_CONTEXT",
        "DOCKER_CONFIG",
        "ELT_PILOT_TRACE",
        "ELT_PILOT_ARM",
        "ELT_PILOT_EXPLICIT_FINISH",
    )
    return {name: os.environ[name] for name in names if name in os.environ}


def preflight(config: AgentConfig, tasks=(), *, docker: bool = True):
    config.validate()
    code = "import importlib; " + "; ".join(
        f"importlib.import_module({name!r})" for name in MODULES[config.agent]
    )
    if config.agent == "codex":
        code += "; from agents import Agent, Runner, ShellTool, ApplyPatchTool, StopAtTools, Usage, function_tool"
    if config.agent == "claude":
        code += "; from claude_agent_sdk import ClaudeAgentOptions; ClaudeAgentOptions(tools=['Bash'])"
    checked = subprocess.run(
        [config.python, "-c", code],
        capture_output=True,
        text=True,
        timeout=60,
        env=worker_environment(),
        check=False,
    )
    if checked.returncode:
        raise ValueError(
            f"{config.agent} dependencies are missing from {config.python}; "
            "install that agent's requirements in its worker environment"
        )
    images = set()
    for task in tasks:
        validate_input(config, task)
        images.add(agent_image(config, task.destination))
    if docker:
        for args in (
            ["info"],
            *(["image", "inspect", image] for image in sorted(images or {agent_image(config)})),
            ["network", "inspect", config.network],
        ):
            result = subprocess.run(["docker", *args], capture_output=True, timeout=30, check=False)
            if result.returncode:
                raise ValueError(f"Docker preflight failed: docker {' '.join(args)}")


def agent_image(config: AgentConfig, destination: str | None = None) -> str:
    if config.agent in SHORTLIST_AGENTS:
        default = MINIMAX_CODE_IMAGE if config.agent == "minimax-code" else SHORTLIST_IMAGE
        return config.image or default
    if destination == "duckdb" and config.agent == "openhands":
        return config.image or OPENHANDS_DUCKDB_IMAGE
    if destination == "duckdb" and config.agent == "claude":
        return config.image or "elt-claude-duckdb"
    return config.image or ("elt-swe-duckdb" if destination == "duckdb" else IMAGES[config.agent])


def duckdb_storage_root(config: AgentConfig) -> Path:
    if not config.duckdb_local_root:
        raise ValueError("set duckdb_local_root to the host directory mounted as /local by Airbyte")
    root = Path(config.duckdb_local_root).resolve(strict=True)
    if not root.is_dir() or ":" in str(root):
        raise ValueError("duckdb_local_root must be a Docker-mountable directory")
    return root


def _identical_files(expected: Path, observed: Path) -> bool:
    if not observed.is_file() or expected.stat().st_size != observed.stat().st_size:
        return False
    with expected.open("rb") as left, observed.open("rb") as right:
        while True:
            block = left.read(128 * 1024)
            if block != right.read(128 * 1024):
                return False
            if not block:
                return True


@cache
def _cloud_installation():
    # Use the trusted local copy. Workers run in their own interpreter and
    # import this module as common.warehouse from the agent checkout.
    return load(PROJECT_ROOT / "agents/common/warehouse.py")


def validate_input(config: AgentConfig, task):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", task.task_id):
        raise ValueError("task id must be a single safe path component")
    if config.agent == "spider" and task.destination not in {"snowflake", "duckdb"}:
        raise ValueError("Spider supports DuckDB and Snowflake only")
    if config.agent in SHORTLIST_AGENTS and task.destination != "duckdb":
        raise ValueError(f"agent={config.agent} currently supports DuckDB only")
    if task.destination == "duckdb":
        if config.agent not in DUCKDB_AGENTS:
            raise ValueError("DuckDB development requires " + ", ".join(f"agent={a}" for a in DUCKDB_AGENTS))
        if config.agent in DUCKDB_SDK_AGENTS and not config.duckdb_control_port:
            raise ValueError(f"{config.agent} DuckDB development requires the private control relay")
        duckdb_storage_root(config)
    source = Path(config.inputs_root).resolve() / task.task_id
    if source.is_symlink() or not source.is_dir():
        raise ValueError(f"installed input missing: {task.task_id}")
    actual = set()
    for path in source.rglob("*"):
        if path.is_symlink():
            raise ValueError("installed task inputs must not contain symlinks")
        if not (path.is_dir() or path.is_file()):
            raise ValueError("installed task inputs must be regular files and directories")
        if path.name.casefold() in {"private", "answer_key", "gold", "oracle", "task_ir.json"}:
            raise ValueError("inputs_root must contain only installed public development inputs")
        if path.is_file():
            if path.name.endswith("_credential.json"):
                if path.parent != source:
                    raise ValueError("host credentials must be outside solver subdirectories")
            else:
                actual.add(path.relative_to(source))
    values = yaml.safe_load((source / "config.yaml").read_text())
    if task.destination not in values:
        raise ValueError(f"installed input destination mismatch: {task.task_id}")
    if task.destination == "duckdb":
        validate_duckdb_workspace(values, source)
    serialized = json.dumps(values)
    if "<" in serialized and ">" in serialized:
        raise ValueError(f"install runtime credentials before running {task.task_id}")
    # Only config.yaml receives installation-specific values. Neither local
    # notes nor an extra helper should give one solver a different task.
    public = task.public_dir
    visible = {
        p.relative_to(public) for p in public.rglob("*")
        if p.is_file() and not p.name.endswith("_credential.json")
    }
    if (actual != visible or Path("data_model.yaml") not in visible
            or not (public / "schemas").is_dir() or not (source / "schemas").is_dir()):
        raise ValueError(f"installed file set differs from release: {task.task_id}")
    released = yaml.safe_load((public / "config.yaml").read_bytes())
    if task.destination == "duckdb":
        matched = task_settings(values) == task_settings(released)
    else:
        settings = _cloud_installation().cloud_task_settings
        matched = settings(values, task.destination) == settings(released, task.destination)
    if not matched:
        raise ValueError(f"installed task configuration differs from release: {task.task_id}")
    for relative in visible - {Path("config.yaml")}:
        if not _identical_files(public / relative, source / relative):
            raise ValueError(f"installed public input differs from release: {task.task_id}")


class AgentFault(RuntimeError):
    pass


class SubmissionViolation(ValueError):
    pass


def installed_snapshot(root: Path, destination: str) -> dict[str, str]:
    """Protect what the worker installs, including the normalized cloud guide."""
    snapshot = public_snapshot(root, protect_provider=destination == "duckdb")
    if destination != "duckdb":
        for name, body in _cloud_installation().cloud_workspace_updates(root).items():
            snapshot[name] = hashlib.sha256(body).hexdigest()
    return snapshot


def public_snapshot(root: Path, *, protect_provider=False) -> dict[str, str]:
    """Hash public inputs without traversing ignored solver and tool directories."""
    snapshot = {}
    if protect_provider:
        provider = root / "elt/main.tf"
        if (root / "elt").is_symlink() or provider.is_symlink():
            raise SubmissionViolation("public symlink")
        if provider.is_file():
            # The declaration is supplied. An agent may append its own resources.
            declaration = provider.read_text(encoding="utf-8").strip().encode()
            if not declaration:
                raise ValueError("empty Terraform provider declaration")
            snapshot["elt/main.tf"] = f"{len(declaration)}:{hashlib.sha256(declaration).hexdigest()}"
    ignored = {"elt", "codex", "claude", "openhands", "spider", ".git"}
    pending = [(os.fspath(root), "")]
    while pending:
        directory, prefix = pending.pop()
        with os.scandir(directory) as entries:
            for entry in entries:
                if not prefix and entry.name in ignored:
                    continue
                relative = prefix + entry.name
                if entry.is_dir(follow_symlinks=False):
                    pending.append((entry.path, relative + os.sep))
                elif entry.name.endswith("_credential.json"):
                    continue
                elif entry.is_symlink():
                    raise SubmissionViolation("public symlink")
                elif entry.is_file(follow_symlinks=False):
                    digest = hashlib.sha256()
                    with open(entry.path, "rb", buffering=0) as source:
                        while block := source.read(128 * 1024):
                            digest.update(block)
                    snapshot[relative] = digest.hexdigest()
    return snapshot


def _read_project_file(path: Path, info: os.stat_result, image: str | None) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except PermissionError:
        # An in-place editor can replace a host-owned file with a root-owned
        # inode and preserve only root's ACL. The solver has already stopped.
        if (not image or info.st_uid != 0 or info.st_nlink != 1
                or not stat.S_ISREG(info.st_mode) or not info.st_mode & stat.S_IRUSR
                or info.st_size > MAX_PROJECT_BYTES or path.resolve(strict=True) != path.absolute()
                or any(c in os.fspath(path) for c in ',"\n\r')):
            raise
    # Bind only the validated file. Never change its owner, mode or content,
    # expose the parent directory, or execute anything from the submission.
    command = [
        "docker", "run", "--rm", "--pull=never", "--network=none", "--read-only",
        "--user=0:0", "--cap-drop=ALL", "--security-opt=no-new-privileges",
        "--pids-limit=8", "--memory=64m",
        "--mount", f"type=bind,src={path.absolute()},dst=/artifact,readonly",
        "--entrypoint", "/bin/cat", image, "/artifact",
    ]
    try:
        result = subprocess.run(command, check=True, capture_output=True, timeout=30)
    except (OSError, subprocess.SubprocessError) as exc:
        raise AgentFault("artifact_read_failed") from exc
    current = path.lstat()
    if (len(result.stdout) != info.st_size or not os.path.samestat(info, current)
            or current.st_ctime_ns != info.st_ctime_ns):
        raise AgentFault("artifact_changed_during_read")
    return result.stdout.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")


def collect_artifact(
    workspace: Path, dbt_project: Path | None = None, *, reader_image: str | None = None,
) -> dict[str, str]:
    """Collect declarative source, excluding runtime caches and warehouse profiles.

    The existing private taskgen grader owns the allowed artifact surface and
    validates every submitted path. Extra Terraform/dbt source is retained so
    an unsupported submission is rejected rather than silently graded partly.
    """
    if workspace.is_symlink() or (workspace / "elt").is_symlink():
        raise SubmissionViolation("artifact root symlink")
    files = {}
    total = 0
    roots = [(workspace / "elt", Path("elt"))]
    if dbt_project is not None:
        roots.append((dbt_project, Path("elt") / dbt_project.name))
    for root, destination in roots:
        suffixes = DBT_SUFFIXES if root == dbt_project else PROJECT_SUFFIXES
        for parent, directories, names in os.walk(root, followlinks=False):
            base = Path(parent)
            for name in list(directories):
                child = base / name
                if child.is_symlink():
                    raise SubmissionViolation("artifact directory symlink")
                if name in {".terraform", "target", "logs", "dbt_packages", "__pycache__"}:
                    directories.remove(name)
            for name in names:
                path = base / name
                info = path.lstat()
                if not stat.S_ISREG(info.st_mode):
                    raise SubmissionViolation("artifact must contain regular files")
                if name == "profiles.yml" or path.suffix not in suffixes:
                    continue
                relative = str(destination / path.relative_to(root))
                if relative in files:
                    raise SubmissionViolation("artifact path collision")
                total += info.st_size
                if total > MAX_PROJECT_BYTES or len(files) >= MAX_PROJECT_FILES:
                    raise SubmissionViolation("artifact size limit")
                try:
                    files[relative] = _read_project_file(path, info, reader_image)
                except UnicodeError as error:
                    raise SubmissionViolation("artifact is not UTF-8") from error
    return files


def is_dbt_scaffold(root: Path, files: set[str]) -> bool:
    examples = {
        "models/example/my_first_dbt_model.sql": (
            "{{ config(materialized='table') }} with source_data as ( select 1 as id "
            "union all select null as id ) select * from source_data"
        ),
        "models/example/my_second_dbt_model.sql": "select * from {{ ref('my_first_dbt_model') }} where id = 1",
    }
    scaffold_files = {
        ".gitignore", "README.md", "dbt_project.yml", "analyses/.gitkeep", "macros/.gitkeep",
        "models/example/schema.yml", "seeds/.gitkeep", "snapshots/.gitkeep", "tests/.gitkeep",
        *examples,
    }
    if not files <= scaffold_files or not examples.keys() <= files:
        return False
    for path, expected in examples.items():
        content = (root / path).read_bytes()
        sql = re.sub(rb"/\*.*?\*/|--[^\n]*", b"", content, flags=re.DOTALL)
        if b" ".join(sql.split()) != expected.encode():
            return False
    return True


def submission_artifact(
    workspace: Path, baseline: dict, *, swe: bool, duckdb: bool, sdk_agent=False,
    reader_image: str | None = None,
):
    snapshot = public_snapshot(workspace)
    if "elt/main.tf" in baseline:
        # Check against the captured artifact below. Avoid a second read of a
        # solver-controlled path and keep normal size and symlink checks.
        snapshot["elt/main.tf"] = baseline["elt/main.tf"]
    added = snapshot.keys() - baseline.keys()
    allowed = set()
    project = None
    if swe or (duckdb and sdk_agent):
        allowed.update(
            path for path in added
            if path == ".user.yml" or (swe and path == "model.patch") or re.fullmatch(r"logs/dbt\.log(?:\.\d+)?", path)
        )
    if duckdb:
        protected_roots = {Path(path).parts[0] for path in baseline} | {
            "elt", "schemas", "documentation", "logs",
        }
        # Only new, uncollected diagnostics may be ignored. Baseline files,
        # including any supplied CSVs or scripts, still require an exact match.
        scratch_suffixes = {".sql", ".log", ".py", ".sh", ".csv", ".txt"} if swe or sdk_agent else {".sql"}
        allowed.update(
            path for path in added
            if len(Path(path).parts) == 1 and (
                Path(path).suffix in scratch_suffixes or ((swe or sdk_agent) and path == ".terraform.lock.hcl")
            )
        )
        if swe or sdk_agent:
            allowed.update(
                path for path in added
                if Path(path).parts[0] not in protected_roots
                and re.fullmatch(r"(?:(?:work|scripts)/[^/]+\.(?:sh|py)|__pycache__/[^/]+\.pyc)", path)
            )
        projects = [
            Path(path).parent for path in sorted(added)
            if len(Path(path).parts) == 2 and Path(path).name == "dbt_project.yml"
            and Path(path).parts[0] not in protected_roots
        ]
        scaffolds = set()
        if len(projects) > 1:
            for candidate in projects:
                files = {Path(path).relative_to(candidate).as_posix() for path in added
                         if Path(path).parts[0] == candidate.name}
                if is_dbt_scaffold(workspace / candidate, files):
                    scaffolds.add(candidate)
        candidates = set(projects) - scaffolds
        if len(candidates) == 1:
            candidate = candidates.pop()
            project = workspace / candidate
            allowed.update(path for path in added if Path(path).parts[0] in
                           {root.name for root in scaffolds | {candidate}})
    if {path: digest for path, digest in snapshot.items() if path not in allowed} != baseline:
        raise SubmissionViolation("public input changed")
    files = collect_artifact(workspace, project, reader_image=reader_image if duckdb else None)
    if "elt/main.tf" in baseline:
        length, expected = baseline["elt/main.tf"].split(":")
        current = files.get("elt/main.tf", "").lstrip().encode()[:int(length)]
        if hashlib.sha256(current).hexdigest() != expected:
            raise SubmissionViolation("supplied Terraform provider declaration changed")
    return files


class AgentSession:
    def __init__(self, task, renderer, config: AgentConfig):
        # Workspace validation and CLI preflight do not need a model runtime.
        from elt_environment.bridge import Bridge

        self.task, self.config = task, config
        self.bridge = Bridge(
            renderer, bind_host=(os.getenv("ELT_PILOT_BRIDGE", config.bridge_bind_host)
                                 if config.agent in DUCKDB_RELAY_AGENTS else config.bridge_bind_host),
            max_input_tokens=config.context_length - config.max_tokens,
            explicit_agent=config.agent if explicit_finish.enabled() else None,
        )
        self.process = None
        self.done = None
        self.lock = None
        self.log = None
        self.root = None
        self.container_name = None
        self.model_relay_name = None
        self.duckdb_storage = None
        self.started = 0.0
        self.stopped = False

    async def start(self):
        self.config.validate()
        validate_input(self.config, self.task)
        attempts = Path(self.config.attempts_root).resolve()
        attempts.mkdir(parents=True, exist_ok=True, mode=0o700)
        lock_path = Path(self.config.inputs_root).resolve() / ".tinker-runtime.lock"
        self.lock = lock_path.open("a")
        while True:
            try:
                fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                await asyncio.sleep(0.1)
        self.started = time.monotonic()
        self.root = Path(tempfile.mkdtemp(prefix="agent-", dir=attempts))
        self.workspace = self.root / "workspace"
        inputs = Path(self.config.inputs_root).resolve()
        if self.task.destination == "duckdb":
            self.duckdb_storage = Path(
                tempfile.mkdtemp(prefix="elt-duckdb-", dir=duckdb_storage_root(self.config))
            )
            self.duckdb_storage.chmod(0o733)
            staged = self.root / "inputs"
            stage_duckdb_input(
                inputs / self.task.task_id, staged / self.task.task_id, self.duckdb_storage,
                agent_feedback=self.config.agent_feedback,
            )
            inputs = staged
        self.snapshot = installed_snapshot(inputs / self.task.task_id, self.task.destination)
        await self.bridge.start()
        attempt_id = "tinker-" + uuid.uuid4().hex[:16]
        self.container_name = attempt_id + "-" + self.task.task_id
        if self.config.agent in DUCKDB_RELAY_AGENTS and self.task.destination == "duckdb":
            self.model_relay_name = attempt_id + "-model"
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            openhands_port = sock.getsockname()[1]
        spec = {
            **self.config.__dict__,
            "task_id": self.task.task_id,
            "destination": self.task.destination,
            "attempt_id": attempt_id,
            "attempt_root": str(self.root),
            "container_name": self.container_name,
            "model_relay_name": self.model_relay_name,
            "model_bridge_port": self.bridge.port,
            "workspace": str(self.workspace),
            "result_file": str(self.root / "result.json"),
            "openhands_port": openhands_port,
            "host_url": f"http://127.0.0.1:{self.bridge.port}/v1",
            "container_url": f"http://{self.config.bridge_container_host}:{self.bridge.port}/v1",
            "token": self.bridge.token,
            "image": agent_image(self.config, self.task.destination),
            "inputs_root": str(inputs),
            "duckdb_storage": str(self.duckdb_storage) if self.duckdb_storage else None,
            "agents_root": str(Path(self.config.agents_root).resolve()),
        }
        if trace.enabled():
            trace.secrets.add(self.bridge.token)
            if self.task.destination=="duckdb":
                import yaml
                task_config=yaml.safe_load((inputs/self.task.task_id/"config.yaml").read_text())
                trace.secrets.add(task_config["Airbyte"]["config"]["password"])
            trace.emit("trajectory",stage="created",container=self.container_name,model_relay=self.model_relay_name)
        spec_file = self.root / "worker.json"
        spec_file.write_text(json.dumps(spec))
        spec_file.chmod(0o600)
        self.log = (self.root / "worker.log").open("wb")
        self.process = await asyncio.create_subprocess_exec(
            self.config.python,
            str(Path(__file__).with_name("agent_worker.py")),
            str(spec_file),
            cwd=self.root,
            env=worker_environment(),
            stdout=self.log,
            stderr=self.log,
            start_new_session=True,
        )
        self.done = asyncio.create_task(self.process.wait())

    def remaining_seconds(self) -> float:
        return self.config.timeout_s - (time.monotonic() - self.started)

    async def next_request(self):
        remaining = self.remaining_seconds()
        if remaining <= 0:
            raise AgentFault("agent_wall_timeout")
        pending = asyncio.create_task(self.bridge.pending.get())
        try:
            completed, _ = await asyncio.wait(
                [pending, self.done, self.bridge.failure],
                timeout=remaining,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if not completed:
                raise AgentFault("agent_wall_timeout")
            if self.bridge.failure in completed:
                raise AgentFault(self.bridge.failure.result())
            if self.done in completed:
                reason = self._swe_status("runtime_failure")
                if reason in SWE_RUNTIME_FAILURES:
                    raise AgentFault(reason)
                if self.done.result() != 0:
                    logger.warning("Agent worker for %s exited with status %s. Private log at %s",
                                   self.task.task_id, self.done.result(), self.root / "worker.log")
                    reason = self._swe_status("startup_failure")
                    raise AgentFault(reason if reason in SWE_STARTUP_FAILURES else "agent_worker_failed")
                return None
            return pending.result()
        finally:
            if not pending.done():
                pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)

    def _worker_result(self) -> dict:
        if self.root is None:
            return {}
        try:
            data = json.loads((self.root / "result.json").read_text())
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def _worker_status(self, field: str) -> str | None:
        value = self._worker_result().get(field)
        return value if isinstance(value, str) else None

    def _swe_status(self, field: str) -> str | None:
        return self._worker_status(field) if self.config.agent == "swe" else None

    def swe_exit_status(self) -> str | None:
        status = self._swe_status("exit_status")
        if status and re.fullmatch(r"[a-z_]{1,40}|submitted \([a-z_]{1,40}\)", status):
            return status
        return None

    def native_submitted(self) -> bool:
        """Use the worker receipt, never assistant prose, to confirm native completion."""
        result = self._worker_result()
        agent = self.config.agent
        if agent == "spider":
            return result.get("finished") is True
        if agent == "swe":
            return self.swe_exit_status() == "submitted"
        if agent == "mini-swe":
            return result.get("finished") is True and result.get("exit_status") == "Submitted"
        return (agent in {"codex", "codex-cli", "openhands"} and result.get("finished") is True
                and result.get("exit_status") == "submitted")

    def solver_metrics(self) -> dict[str, float]:
        if self.config.agent == "swe":
            status = self.swe_exit_status()
            return {f"solver_exit_status/{status}": 1.0} if status else {}
        explicit = self.config.agent in {"openhands", "codex", "codex-cli"}
        if not explicit and self.config.agent not in SHORTLIST_AGENTS:
            return {}
        result = self._worker_result()
        if explicit:
            # At a hard budget stop there may be no final worker receipt.
            submitted = result.get("finished") is True and result.get("exit_status") == "submitted"
            status = "submitted" if submitted else "incomplete"
            metrics = {f"solver_exit_status/{status}": 1.0}
            count = result.get("continuations")
            if type(count) is int and 0 <= count <= self.config.max_turns:
                metrics["submission_continuations"] = float(count)
            return metrics
        status = result.get("exit_status")
        if isinstance(status, str) and re.fullmatch(r"[A-Za-z_]{1,40}", status):
            return {f"solver_exit_status/{status}": 1.0}
        return {}

    def artifact(self):
        return submission_artifact(
            self.workspace, self.snapshot,
            swe=self.config.agent == "swe", duckdb=self.task.destination == "duckdb",
            sdk_agent=self.config.agent in DUCKDB_ARTIFACT_AGENTS,
            reader_image=agent_image(self.config, "duckdb") if self.task.destination == "duckdb" else None,
        )

    def duckdb_replay_receipt(self) -> dict:
        from elt_taskgen.runtime.process_compliance import find_terraform_state
        from elt_environment.terraform_evidence import active_connections

        root = self.workspace / "elt"
        state = find_terraform_state(root)
        evidence = active_connections(state)
        receipt = {"connection_ids": sorted(evidence), "storage": str(self.duckdb_storage),
                   "terraform_connections": evidence}
        if state is not None and state.parent != root:
            folder = state.parent
            if folder.parent.name == "terraform.tfstate.d":
                folder = folder.parent.parent
            receipt["terraform_root"] = folder.relative_to(self.workspace).as_posix()
        return receipt

    async def stop_worker(self):
        if self.stopped:
            return
        if self.process is not None and self.process.returncode is None:
            try:
                os.killpg(self.process.pid, signal.SIGTERM)
                await asyncio.wait_for(asyncio.shield(self.done), timeout=5)
            except TimeoutError:
                os.killpg(self.process.pid, signal.SIGKILL)
                await self.done
            except ProcessLookupError:
                pass
        # A slow solver removal must not strand the paired model relay.
        async def remove_container(container_name):
            process = await asyncio.create_subprocess_exec(
                "docker",
                "rm",
                "-f",
                container_name,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            try:
                await asyncio.wait_for(process.wait(), timeout=180)
            except TimeoutError:
                if process.returncode is None:
                    process.kill()
                await process.wait()
            if process.returncode != 0:
                check = await asyncio.create_subprocess_exec(
                    "docker",
                    "ps",
                    "-aq",
                    "--filter",
                    f"name=^{container_name}$",
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.DEVNULL,
                )
                try:
                    output, _ = await asyncio.wait_for(check.communicate(), timeout=60)
                except TimeoutError:
                    check.kill()
                    await check.wait()
                    raise AgentFault("container_cleanup_failed") from None
                if check.returncode or output.strip():
                    raise AgentFault("container_cleanup_failed")
        names = filter(None, (self.container_name, self.model_relay_name))
        outcomes = await asyncio.gather(*(remove_container(n) for n in names), return_exceptions=True)
        if any(isinstance(outcome, BaseException) for outcome in outcomes):
            raise AgentFault("container_cleanup_failed")
        self.stopped = True

    async def close(self):
        try:
            try:
                await self.stop_worker()
            finally:
                await self.bridge.close()
        finally:
            try:
                if self.log:
                    self.log.close()
                    if trace.enabled() and self.root:
                        path=self.root/"worker.log"
                        if path.is_file():
                            with path.open(errors="replace") as source:
                                for line in source:
                                    trace.emit("worker",line=line.rstrip("\n"))
                    self.log = None
                if self.root:
                    (self.root / "worker.json").unlink(missing_ok=True)
                if self.duckdb_storage and self.stopped:
                    cleanup_duckdb_storage(self.duckdb_storage)
                    self.duckdb_storage = None
            finally:
                if self.lock:
                    self.lock.close()
                    self.lock = None
