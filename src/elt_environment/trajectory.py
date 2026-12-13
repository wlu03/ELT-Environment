"""Publish probe trajectories without buffering a complete rollout."""

import gzip
import json
import tempfile
from collections.abc import Iterable
from contextlib import nullcontext
from pathlib import Path

from pydantic_core import to_json


def read_trajectory(path: Path) -> list[dict]:
    """Read either probe output format from a trusted local run."""
    with (gzip.open(path, "rb") if path.suffix == ".gz" else path.open("rb")) as stream:
        return json.load(stream)


def write_trajectory(path: Path, turns: Iterable[dict]) -> None:
    """Write a JSON array atomically, with optional gzip determined by the suffix."""
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        pending = Path(temp) / "trajectory"
        with pending.open("wb") as file:
            stream = (
                gzip.GzipFile(filename="", fileobj=file, mode="wb", compresslevel=1, mtime=0)
                if path.suffix == ".gz"
                else nullcontext(file)
            )
            with stream as output:
                output.write(b"[")
                for index, turn in enumerate(turns):
                    if index:
                        output.write(b",")
                    try:
                        # Preserve non-finite token logprobs as in json.dumps.
                        data = to_json(turn, inf_nan_mode="constants")
                    except (UnicodeError, ValueError):
                        # Preserve even lone surrogates in provider messages.
                        data = json.dumps(turn, separators=(",", ":")).encode()
                    output.write(data)
                output.write(b"]")
        pending.replace(path)
