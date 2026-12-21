"""Keep cloud task selection, workspace copies and completion checks consistent."""

import json
from pathlib import Path
import shutil
from uuid import uuid4

from .warehouse import cloud_workspace_updates


def select_tasks(release: Path, only: str | None, limit: int) -> list[str]:
    """Check the complete requested roster before applying the display-order limit."""
    if limit < 0:
        raise ValueError("Use a positive task limit or 0 for all selected tasks")
    tasks = sorted(p.name for p in release.iterdir() if p.is_dir() and not p.name.startswith("."))
    if not tasks:
        raise ValueError("No tasks found in the release")
    if only is not None:
        requested = {item.strip() for item in only.split(",")}
        if "" in requested:
            raise ValueError("Empty task name in --only")
        missing = sorted(requested.difference(tasks))
        if missing:
            raise ValueError("Unknown task names in --only: " + ", ".join(missing))
        tasks = [name for name in tasks if name in requested]
    return tasks[:limit] if limit else tasks


def copy_solver_input(source: Path, workspace: Path) -> None:
    """Mount only the validated task. Never merge an earlier attempt into this one."""
    if workspace.is_symlink() or (workspace.exists() and any(workspace.iterdir())):
        raise ValueError("Expected an empty solver workspace")
    shutil.copytree(
        source, workspace, dirs_exist_ok=True, ignore=shutil.ignore_patterns("*_credential.json")
    )
    for name, contents in cloud_workspace_updates(workspace).items():
        (workspace / name).write_bytes(contents)


def require_finished_session(path: Path) -> None:
    """A result file can also record a provider failure or a failed sandbox audit."""
    record = json.loads(path.read_bytes())
    if (
        not isinstance(record, dict)
        or record.get("finished") is not True
        or record.get("sandbox_clean", True) is not True
    ):
        raise RuntimeError(f"Incomplete or invalid session in {path}. Keep it in the run report.")


def archive_attempt(path: Path) -> Path | None:
    """Keep past attempts outside both the new mount and the experiment's task list."""
    if path.is_symlink() or path.parent.is_symlink():
        raise ValueError("Unexpected link in task output")
    if not path.exists():
        return None
    archive = path.parent.parent / ".previous"
    if not path.is_dir() or archive.is_symlink():
        raise ValueError("Unexpected output or archive path")
    archive.mkdir(mode=0o700, exist_ok=True)
    saved = archive / f"{path.parent.name}-{path.name}-{uuid4().hex}"
    return path.rename(saved)
