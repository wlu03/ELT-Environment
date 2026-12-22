"""Write complete, independent JSON snapshots after every SWE-agent step."""

import json
import os
import stat
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path

from pydantic_core import to_json


def save_agent(agent) -> None:
    """Persist attempt zero without retaining or editing live model statistics."""
    assert agent._env is not None
    assert agent.traj_path is not None
    config = agent.replay_config
    data = {
        "trajectory": agent._trajectory_by_attempt[0],
        "history": agent._history_by_attempt[0],
        "info": agent._info_by_attempt[0],
        "replay_config": config.model_dump_json() if config is not None else None,
        "environment": agent._env.name,
    }
    publish(agent.traj_path, data)


def _clone(path: Path, target: Path) -> bool:
    """Use an independent copy-on-write file if the previous snapshot is large."""
    try:
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_size < 256 * 1024:
            return False
        if sys.platform == "darwin":
            import ctypes

            clonefile = getattr(ctypes.CDLL(None), "clonefile", None)
            if clonefile is not None:
                # CLONE_NOFOLLOW | CLONE_NOOWNERCOPY
                return clonefile(os.fsencode(path), os.fsencode(target), 3) == 0
        elif sys.platform.startswith("linux"):
            import fcntl

            if hasattr(fcntl, "FICLONE"):
                with path.open("rb") as src, target.open("xb") as dst:
                    fcntl.ioctl(dst.fileno(), fcntl.FICLONE, src.fileno())
                return True
    except OSError:
        pass
    return False


def _encode(data) -> bytes:
    try:
        return to_json(data, inf_nan_mode="constants")
    except (TypeError, ValueError, UnicodeError):
        # A terminal transcript may contain a lone surrogate.
        return json.dumps(data, separators=(",", ":")).encode()


def _chunks(data: dict) -> Iterator[bytes]:
    """Yield one complete step at a time, sharing encodings within this save.

    Every step contains a processed view of the history. Unmodified messages
    are shared with earlier views, while omitted outputs have their own dicts.
    The full input stays alive throughout serialization, so ids cannot be
    reused. No cached data survives a call or hides a later hook's edits.
    """
    yield b'{"trajectory":['
    messages: dict[int, bytes] = {}
    for number, step in enumerate(data["trajectory"]):
        if number:
            yield b","
        if (
            not isinstance(step, dict)
            or not isinstance(step.get("messages"), list)
            or next(reversed(step)) != "messages"
        ):
            yield _encode(step)
            continue
        metadata = step.copy()
        items = metadata.pop("messages")
        encoded = []
        for item in items:
            key = id(item)
            if key not in messages:
                messages[key] = _encode(item)
            encoded.append(messages[key])
        prefix = _encode(metadata)[:-1] + (b"," if metadata else b"")
        yield prefix + b'"messages":[' + b",".join(encoded) + b"]}"
    fields = {k: v for k, v in data.items() if k != "trajectory"}
    yield b"]," + _encode(fields)[1:] if fields else b"]}"


def publish(path: Path, data: dict) -> int:
    """Atomically publish a full JSON snapshot. Return the bytes written."""
    written = 0
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        target = Path(directory) / "checkpoint"
        reuse = _clone(path, target) and stat.S_ISREG(target.lstat().st_mode)
        if not reuse:
            # Failed Linux reflinks can leave an empty destination.
            target.unlink(missing_ok=True)
        with target.open("r+b" if reuse else "xb", buffering=128 * 1024) as handle:
            for chunk in _chunks(data):
                if reuse:
                    # Compare actual bytes. A history processor can change
                    # earlier steps, or a previous run can own the old file.
                    block = handle.read(len(chunk))
                    if block == chunk:
                        continue
                    handle.seek(-len(block), os.SEEK_CUR)
                    reuse = False
                written += handle.write(chunk)
            handle.truncate()
        target.replace(path)
    return written
