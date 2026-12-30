"""Prepare the filesystem-backed development target for a DuckDB task."""

import logging
import re
import shutil
import tempfile
from pathlib import Path
from urllib.parse import urlsplit
from uuid import UUID

import yaml

from elt_environment.development_preflight import source_streams
from elt_environment.duckdb_guide import SOURCES, write_duckdb_guide


DBT_PROFILE = "elt_environment"


def cleanup_duckdb_storage(path: Path) -> None:
    """Dispose of a stopped worker's warehouse or a retired replay directory."""
    try:
        shutil.rmtree(path)
    except PermissionError:
        # Airbyte may create nested directories owned by a different UID.
        # Only defer cleanup if the entire leftover tree can be isolated.
        if path.is_symlink() or not path.is_dir():
            raise
        private = Path(tempfile.mkdtemp(dir=path.parent, prefix=".cleanup-pending-"))
        try:
            path.rename(private / "storage")
        except OSError:
            private.rmdir()
            raise
        logging.getLogger(__name__).warning(
            "DuckDB cleanup pending at %s after permission denied removing %s", private, path
        )


def duckdb_config(document: dict) -> dict:
    section = document.get("duckdb")
    config = section.get("config") if isinstance(section, dict) else None
    if not isinstance(config, dict):
        raise ValueError("duckdb.config must be a YAML mapping")
    try:
        connector = UUID(str(config["definition_id"]))
        if not connector.int:
            raise ValueError
        definition = str(connector)
    except (KeyError, ValueError) as exc:
        raise ValueError("duckdb.config.definition_id must be the Airbyte connector UUID") from exc
    schema = config.get("schema", "main")
    if not isinstance(schema, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", schema):
        raise ValueError("duckdb.config.schema must be a simple identifier")
    if schema.casefold() == "elt_models":
        raise ValueError("duckdb.config.schema must differ from the dbt schema elt_models")
    return {"definition_id": definition, "schema": schema}


def validate_duckdb_workspace(document: dict, installed: Path | None = None) -> None:
    duckdb_config(document)
    try:
        config = document["Airbyte"]["config"]
        workspace = UUID(str(config["workspace_id"]))
        server = urlsplit(str(config["server_url"]))
        # Accessing .port rejects a malformed or out-of-range port.
        _ = server.port
        ready = workspace.int != 0 and all(
            isinstance(config[field], str) and config[field].strip()
            for field in ("server_url", "username", "password")
        ) and server.scheme in {"http", "https"} and server.hostname and not (
            server.username is not None or server.query or server.fragment
        )
    except (KeyError, TypeError, ValueError):
        ready = False
    if not ready:
        raise ValueError("install a scoped Airbyte development workspace for this DuckDB task")
    if config.get("namespace_definition", "destination") != "destination":
        raise ValueError("DuckDB connections require the destination namespace")
    names = set()
    for section, (field, _) in SOURCES.items():
        if not document.get(section):
            continue
        try:
            if not UUID(str(config[field])).int:
                raise ValueError
        except (KeyError, ValueError):
            raise ValueError(f"install the assigned Airbyte.config.{field} for {section}") from None
        try:
            streams = source_streams(document, section)
        except (KeyError, TypeError, AttributeError):
            raise ValueError(f"invalid {section} stream configuration") from None
        if not isinstance(streams, list) or not streams or not all(
            isinstance(name, str) and name.strip() for name in streams
        ):
            raise ValueError(f"expected the configured stream names for {section}")
        for name in streams:
            if name.casefold() in names:
                raise ValueError("ambiguous stream names in the shared DuckDB raw schema")
            names.add(name.casefold())
    if installed is not None and names:
        if not (installed / "elt/main.tf").is_file():
            raise ValueError("install the pinned Terraform provider file elt/main.tf")
        schemas = {p.stem.casefold() for p in (installed / "schemas").glob("*")
                   if p.is_file() and p.stat().st_size}
        if not names <= schemas:
            raise ValueError(f"missing or empty schema files for {len(names - schemas)} configured stream(s)")


def duckdb_destination_path(storage: Path, directory: str = "/local") -> str:
    if not isinstance(directory, str) or not re.fullmatch(r"/local(?:/[a-zA-Z0-9_-]+)*", directory):
        raise ValueError("DuckDB Airbyte storage must be in /local")
    return f"{directory}/{storage.name}/warehouse.duckdb"


def task_settings(document: dict) -> dict:
    """Compare the task itself while allowing the runtime to scope a new attempt."""
    values = dict(document)
    for section, dynamic in (
        ("Airbyte", {
            "username", "password", "server_url", "workspace_id", "custom_api_definition_id",
            "files_definition_id", "snowflake_definition_id",
        }),
        ("duckdb", {"definition_id", "airbyte_directory"}),
    ):
        settings = dict(values[section])
        settings["config"] = {
            key: value for key, value in settings["config"].items() if key not in dynamic
        }
        values[section] = settings
    return values


def stage_duckdb_input(source: Path, target: Path, storage: Path, *, agent_feedback=False) -> None:
    """Give Airbyte and dbt two container paths to the same attempt file."""
    for relative in ("documentation/duckdb_start.md", "wait_for_job.py", "check_streams.py"):
        if (source / relative).exists() or (source / relative).is_symlink():
            raise ValueError(f"installed inputs conflict with runner-provided {relative}")
    document = yaml.safe_load((source / "config.yaml").read_text())
    connector = duckdb_config(document)
    connector["destination_path"] = duckdb_destination_path(
        storage, document["duckdb"]["config"].get("airbyte_directory", "/local"),
    )
    document["duckdb"]["config"] = connector
    postgres = document.get("postgres", {}).get("config")
    if isinstance(postgres, dict):
        postgres.setdefault("ssl_mode", {"disable": {}})
        postgres.setdefault("tunnel_method", {"no_tunnel": {}})
        postgres.setdefault("replication_method", {"detect_changes_with_xmin_system_column": {}})
    shutil.copytree(source, target, ignore=shutil.ignore_patterns("*_credential.json"))
    (target / "config.yaml").write_text(yaml.safe_dump(document, sort_keys=False))
    (target / "profiles.yml").write_text(yaml.safe_dump(duckdb_profile()))
    shutil.copyfile(Path(__file__).with_name("wait_for_job.py"), target / "wait_for_job.py")
    if agent_feedback:
        shutil.copyfile(Path(__file__).with_name("development_preflight.py"), target / "check_streams.py")
    write_duckdb_guide(target)


def duckdb_profile() -> dict:
    return {DBT_PROFILE: {"target": "development", "outputs": {"development": {
        "type": "duckdb", "path": "/duckdb/warehouse.duckdb", "schema": "elt_models", "threads": 1,
    }}}}
