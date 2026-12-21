"""Import the private, one-file-per-table layout produced by stage_sources."""

from __future__ import annotations

import json
from pathlib import Path

from elt_taskgen.runtime.source_environment import (
    _SAFE_BUCKET,
    _SAFE_DATABASE,
    _SAFE_IDENTIFIER,
    _SAFE_S3_KEY,
    SourceEnvironmentError,
)

from elt_environment.source_services import S3_IMPORT, mount_input


def add_import_mounts(services: dict, rendered: Path) -> None:
    """Expose each service's own input directory, read-only, for the lifetime of the seed."""
    for name, directory in (("elt-mongodb", "mongodb"), ("elt-localstack", "s3")):
        if name in services:
            folder = rendered / directory
            if rendered.is_symlink():
                raise SourceEnvironmentError("invalid source root")
            mount_input(services[name], folder, "/bench-input")


def _file(root: Path, relative: str) -> Path:
    path = root / relative
    if root.is_symlink() or path.resolve() != root.resolve() / relative or not path.is_file():
        raise SourceEnvironmentError("missing or redirected fixture input")
    return path


def import_commands(rendered: Path, manifest: dict) -> list[tuple[str, ...]]:
    """Validate every input before resetting any database or bucket."""
    database = manifest["database"]
    if rendered.is_symlink() or not _SAFE_DATABASE.fullmatch(database):
        raise SourceEnvironmentError("invalid fixture root or database")
    mongo = []
    objects = []
    for table, entry in sorted(manifest["tables"].items()):
        backend = entry["backend"]
        if backend not in ("mongodb", "s3"):
            continue
        if not _SAFE_IDENTIFIER.fullmatch(table):
            raise SourceEnvironmentError("invalid fixture table")
        if backend == "mongodb":
            binary = entry["rendered_file"] == f"mongodb/{table}.bson.gz"
            filename = f"{table}.bson.gz" if binary else f"{table}.jsonl"
            if (
                entry.get("collection", table) != table
                or entry["rendered_file"] != f"mongodb/{filename}"
            ):
                raise SourceEnvironmentError("unexpected collection or MongoDB input")
            path = _file(rendered / "mongodb", filename)
            if binary:
                if not path.stat().st_size:
                    raise SourceEnvironmentError("empty binary MongoDB import")
                mongo.append(
                    (
                        "elt-mongodb",
                        "mongorestore",
                        "--uri",
                        "mongodb://localhost:27017/?directConnection=true",
                        "--db",
                        database,
                        "--collection",
                        table,
                        "--gzip",
                        "--stopOnError",
                        "--noOptionsRestore",
                        "--noIndexRestore",
                        f"/bench-input/{filename}",
                    )
                )
            elif path.stat().st_size:
                mongo.append(
                    (
                        "elt-mongodb",
                        "mongoimport",
                        "--uri",
                        "mongodb://localhost:27017/?directConnection=true",
                        "--db",
                        database,
                        "--collection",
                        table,
                        "--file",
                        f"/bench-input/{filename}",
                    )
                )
            else:
                mongo.append(
                    (
                        "elt-mongodb",
                        "mongosh",
                        "--quiet",
                        "--eval",
                        f'db.getSiblingDB("{database}").createCollection("{table}")',
                    )
                )
        else:
            bucket, key = entry["bucket"], entry["object_key"]
            filename = entry["rendered_parts_glob"]
            if (
                not _SAFE_BUCKET.fullmatch(bucket)
                or not _SAFE_S3_KEY.fullmatch(key)
                or any(part in ("", ".", "..") for part in key.split("/"))
                or entry["rendered_dir"] != f"s3/{table}"
                or not _SAFE_S3_KEY.fullmatch(filename)
                or "/" in filename
            ):
                raise SourceEnvironmentError("unexpected bucket, object key or S3 input")
            relative = f"{table}/{filename}"
            _file(rendered / "s3", relative)
            objects.append((bucket, key, relative))

    commands = []
    if mongo:
        commands.append(
            (
                "elt-mongodb",
                "mongosh",
                "--quiet",
                "--eval",
                f'db.getSiblingDB("{database}").dropDatabase()',
            )
        )
        commands.extend(mongo)
    if objects:
        commands.append(("elt-localstack", "python", "-c", S3_IMPORT, json.dumps(objects)))
    return commands
