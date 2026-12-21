"""Compare packed and unpacked provider mirrors in an offline DuckDB solver image.

Run inside a disposable container with a writable /bench, as documented in
benchmarks/README.md. No apply, provider credentials or external requests.
"""

import hashlib
import json
import os
import resource
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

CONFIG = """terraform {
  required_providers {
    airbyte = { source = "airbytehq/airbyte", version = "0.6.5" }
  }
}
"""


def terraform(root, *args):
    return subprocess.run(
        ["terraform", *args], cwd=root, capture_output=True, timeout=90, check=True
    ).stdout


def cpu():
    r = resource.getrusage(resource.RUSAGE_CHILDREN)
    return r.ru_utime + r.ru_stime


def init(root):
    root.mkdir()
    (root / "main.tf").write_text(CONFIG)
    wall, child = time.monotonic(), cpu()
    terraform(root, "init", "-backend=false", "-input=false", "-no-color")
    return time.monotonic() - wall, cpu() - child


def main():
    with tempfile.TemporaryDirectory() as seed, tempfile.TemporaryDirectory(dir="/bench") as work:
        # Install once from the image itself, providing a known unpacked
        # mirror for comparison without consulting a registry.
        seed = Path(seed)
        init(seed / "seed")
        provider = next((seed / "seed/.terraform/providers").rglob("0.6.5"))
        if any(p.is_symlink() for p in provider.iterdir()):
            raise RuntimeError("Run this comparison with the original packed image")
        mirror = seed / "seed/.terraform/providers"
        config = seed / "terraform.rc"
        config.write_text(
            f'provider_installation {{\n filesystem_mirror {{ path = "{mirror}" }}\n}}\n'
        )
        configs = {"packed": os.environ["TF_CLI_CONFIG_FILE"], "unpacked": str(config)}
        results = {mode: [] for mode in configs}
        locks, schemas = set(), set()
        for i in range(5):
            for mode in configs:
                os.environ["TF_CLI_CONFIG_FILE"] = configs[mode]
                base = Path(work) / f"{mode}-{i}"
                wall, used = init(base)
                locks.add(hashlib.sha256((base / ".terraform.lock.hcl").read_bytes()).digest())
                installed = base / ".terraform/providers"
                size = sum(
                    p.lstat().st_size for p in installed.rglob("*") if p.is_symlink() or p.is_file()
                )
                terraform(base, "validate", "-no-color")
                if i == 0:
                    schemas.add(
                        hashlib.sha256(terraform(base, "providers", "schema", "-json")).digest()
                    )
                results[mode].append((wall, used, size))
        if len(schemas) != 1 or len(locks) != 1:
            raise RuntimeError("The provider schemas or dependency lock files differ")
        for mode, samples in results.items():
            wall, used, size = map(statistics.median, zip(*samples))
            print(
                json.dumps(
                    dict(mode=mode, wall_s=wall, cpu_s=used, provider_bytes=size, runs=len(samples))
                )
            )


if __name__ == "__main__":
    main()
