"""Validate every generated S3 upload, including multi-part and file compatibility keys."""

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
from seed_services import CHECK_S3, ROOT, service
from elt_environment.source_services import GeneratedSources, configure_generated

DEFAULT = ROOT / "ELT-taskgen/runs/new50_population_ablation_20261119/elt_bench_gpt4o"


def digest(parts):
    value = hashlib.sha256()
    for part in parts:
        with part.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                value.update(chunk)
    return value.hexdigest()


class Uploads:
    """Read exactly the files the seeder hands to Docker, with optional loopback execution."""

    def __init__(self, root, execute):
        self.root = root
        self.execute = execute
        self.objects = []
        self.entries = []
        self.commands = 0
        self.seconds = 0

    def run(self, argv, *, stdin_path=None):
        args = argv[argv.index("elt-localstack") + 1 :]
        if stdin_path is not None:
            self.objects.append((args[-1], digest([stdin_path])))
        elif args[0] == "python":
            self.entries = json.loads(args[-1])
            for b, k, paths in self.entries:
                parts = paths if isinstance(paths, list) else [paths]
                self.objects.append((f"s3://{b}/{k}", digest([self.root / p for p in parts])))
        self.commands += 1
        if self.execute:
            with stdin_path.open("rb") if stdin_path else nullcontext() as data:
                start = time.monotonic()
                self.execute(*args, stdin=data)
                self.seconds += time.monotonic() - start


POPULATIONS = ("development", "primary", "resampled", "counterfactual", "stress")


def generated_fixtures(suite):
    records = json.loads((suite / "readiness.json").read_bytes())["records"]
    workspaces = (suite.parent / "workspaces").resolve(strict=True)
    for name, record in sorted(records.items()):
        inputs = Path(record["private"]).resolve(strict=True)
        populations = Path(record["frozen_populations"]).resolve(strict=True)
        if inputs.parent != suite / "private" or not populations.is_relative_to(workspaces):
            raise ValueError("generated inputs outside the supplied workspace")
        path = (inputs / "answer_key/sources_serving.json").resolve(strict=True)
        if not path.is_relative_to(inputs):
            raise ValueError("redirected source manifest")
        yield name, populations, json.loads(path.read_bytes())


def trial(suite, live):
    fingerprint = hashlib.sha256()
    counts = Counter()
    with tempfile.TemporaryDirectory() as directory:
        temp = Path(directory).resolve()
        mounted = temp / "inputs"
        mounted.mkdir()
        with service("s3", mounted) if live else nullcontext() as execute:
            for name, populations, manifest in generated_fixtures(suite):
                backends = {v["backend"] for v in manifest["tables"].values()}
                all_services = (
                    "elt-postgres",
                    "elt-mongodb",
                    "elt-localstack",
                    "elt-files",
                    "elt-api",
                )
                compose = dict(services={s: {} for s in all_services}, networks={"agent": {}})
                configure_generated(compose, manifest, populations / "development/rendered")
                counts["tasks"] += 1
                counts["services_before"] += len(all_services)
                counts["services_after"] += len(compose["services"])
                if "s3" not in backends:
                    continue
                manifest["tables"] = {
                    k: v for k, v in manifest["tables"].items() if v["backend"] in ("s3", "files")
                }
                path = temp / "manifest.json"
                path.write_text(json.dumps(manifest))
                for population in POPULATIONS:
                    counts["populations"] += 1
                    for kind in ("s3", "files"):
                        if kind not in backends:
                            continue
                        source = populations / population / "rendered" / kind
                        if (
                            source.is_symlink()
                            or not source.resolve().is_relative_to(populations)
                            or any(p.is_symlink() for p in source.rglob("*"))
                        ):
                            raise ValueError("redirected fixture")
                        shutil.copytree(source, mounted / kind)
                    args = (
                        temp,
                        name,
                        population,
                        temp,
                        mounted,
                        path,
                        temp / "compose.yaml",
                        "bench",
                        "bench",
                    )
                    old, new = Uploads(mounted, execute), Uploads(mounted, execute)
                    # Read-back checks and data preparation are outside the command timers.
                    SourceEnvironment(*args).seed(old)
                    # Plan the new paths before checking the legacy bucket contents.
                    planned = Uploads(mounted, None)
                    GeneratedSources(*args).seed(planned)
                    if execute:
                        before = execute("python", "-c", CHECK_S3, json.dumps(planned.entries))
                    GeneratedSources(*args).seed(new)
                    if not old.objects or old.objects != new.objects or new.commands != 1:
                        raise ValueError("S3 bucket, key, payload or invocation count differs")
                    if execute:
                        # Check actual LocalStack bytes and metadata on both paths.
                        after = execute("python", "-c", CHECK_S3, json.dumps(new.entries))
                        if before != after:
                            raise ValueError("LocalStack metadata differs")
                    counts["uploads"] += len(new.objects)
                    counts["multipart"] += sum(isinstance(item[-1], list) for item in new.entries)
                    counts["compatibility_files"] += sum(
                        str(item[-1]).startswith("files/") for item in new.entries
                    )
                    fingerprint.update(json.dumps([name, population, new.objects]).encode())
                    for label, batch in (("before", old), ("after", new)):
                        counts[label + "_commands"] += batch.commands
                        if execute:
                            counts[label + "_s"] += batch.seconds
                    for folder in mounted.iterdir():
                        shutil.rmtree(folder)
                if execute:
                    print(counts["tasks"], "tasks checked", file=sys.stderr, flush=True)
    if not counts["uploads"] or not counts["multipart"]:
        raise ValueError("expected generated uploads with at least one split object")
    return dict(
        benchmark="generated_services", docker=live, sha256=fingerprint.hexdigest(), **counts
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, default=DEFAULT)
    parser.add_argument(
        "--docker",
        action="store_true",
        help="also seed a disposable networkless LocalStack service",
    )
    args = parser.parse_args()
    print(json.dumps(trial(args.suite.resolve(), args.docker), indent=2))
