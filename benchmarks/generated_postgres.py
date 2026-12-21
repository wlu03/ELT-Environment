"""Compare generated PostgreSQL scripts through stdin and a read-only mount."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
import time
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

from elt_taskgen.runtime.source_environment import SourceEnvironment
from generated_services import DEFAULT, POPULATIONS, generated_fixtures
from seed_services import service
from elt_environment.source_services import GeneratedSources, POSTGRES_IMPORT


class Commands:
    def __init__(self, execute, database):
        self.execute = execute
        self.database = database
        self.count = 0
        self.scripts = []

    def run(self, argv, *, stdin_path=None):
        args = argv[argv.index("elt-postgres") + 1 :]
        if stdin_path:
            self.scripts.append(f"/bench-input/{stdin_path.name}")
        elif args[0] == "sh":
            if args[:6] != ("sh", "-eu", "-c", POSTGRES_IMPORT, "sh", self.database):
                raise ValueError("unexpected PostgreSQL batch")
            self.scripts.extend(args[6:])
        if self.execute:
            with stdin_path.open("rb") if stdin_path else nullcontext() as data:
                self.execute(*args, stdin=data)
        self.count += 1


def load(args, database, counts, expected, execute):
    order = [("before", SourceEnvironment), ("after", GeneratedSources)]
    if counts["populations"] % 2 == 0:
        order.reverse()
    digests = []
    for label, source in order:
        runner = Commands(execute, database)
        start = time.monotonic()
        source(*args).seed(runner)
        seconds = time.monotonic() - start
        counts[label + "_commands"] += runner.count
        if runner.scripts != expected or (label == "after" and runner.count != 1):
            raise ValueError("database, scripts, order or command count changed")
        if execute:
            counts[label + "_s"] += seconds
            # Only the checksum leaves the container. A fixed psql restrict
            # key makes this read-only comparison reproducible. No dump is restored.
            digests.append(
                execute(
                    "bash",
                    "-eo",
                    "pipefail",
                    "-c",
                    'pg_dump -U postgres --restrict-key=fixturecheck "$1" | sha256sum',
                    "bash",
                    database,
                )
            )
    if execute and digests[0] != digests[1]:
        raise ValueError("database dumps differ")
    return digests[0] if execute else b""


def trial(suite, live):
    inputs, outputs = hashlib.sha256(), hashlib.sha256()
    counts = Counter()
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        folder = root / "postgres"
        folder.mkdir()
        path = root / "fixture.json"
        with service("postgres", folder) if live else nullcontext() as execute:
            for name, populations, manifest in generated_fixtures(suite):
                tables = {k: v for k, v in manifest["tables"].items() if v["backend"] == "postgres"}
                if not tables:
                    continue
                counts["tasks"] += 1
                manifest["tables"] = tables
                path.write_text(json.dumps(manifest))
                for pop in POPULATIONS:
                    counts["populations"] += 1
                    source = populations / pop / "rendered" / "postgres"
                    if source.is_symlink() or not source.resolve().is_relative_to(populations):
                        raise ValueError("redirected source")
                    expected = []
                    for table, entry in sorted(tables.items()):
                        script = source / Path(entry["rendered_file"]).name
                        if script.is_symlink() or not script.is_file():
                            raise ValueError("expected a regular SQL script")
                        target = folder / script.name
                        shutil.copyfile(script, target)
                        counts["bytes"] += script.stat().st_size
                        counts["scripts"] += 1
                        expected.append(f"/bench-input/{script.name}")
                        with target.open("rb") as f:
                            digest = hashlib.file_digest(f, "sha256").hexdigest()
                        inputs.update(json.dumps([name, pop, table, script.name, digest]).encode())
                    args = (
                        root,
                        name,
                        pop,
                        root,
                        root,
                        path,
                        root / "compose.yaml",
                        "bench",
                        "bench",
                    )
                    result = load(args, manifest["database"], counts, expected, execute)
                    if live:
                        outputs.update(json.dumps([name, pop, result.decode()]).encode())
                    for script in folder.iterdir():
                        script.unlink()
                if live and counts["tasks"] % 5 == 0:
                    print(counts["tasks"], "tasks verified", file=sys.stderr, flush=True)
    if not counts["scripts"]:
        raise ValueError("empty PostgreSQL replay")
    return dict(
        benchmark="generated_postgres",
        docker=live,
        input_sha256=inputs.hexdigest(),
        output_sha256=outputs.hexdigest() if live else None,
        **counts,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, default=DEFAULT)
    parser.add_argument("--docker", action="store_true", help="also compare full database dumps")
    args = parser.parse_args()
    print(json.dumps(trial(args.suite.resolve(), args.docker), indent=2))
