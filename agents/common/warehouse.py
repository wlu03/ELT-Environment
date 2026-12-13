"""Destination-specific behavior shared by every ELT-Bench agent.

The task's generated ``config.yaml`` is the source of truth for database and
schema names.  Credentials are loaded from a host-side JSON file when present,
then overlaid on the destination config.  Agent runners should call
``prepare_destination`` before copying task files into their workspace.
"""

from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import urlsplit
from uuid import UUID

import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class DestinationSpec:
    name: str
    display_name: str
    inputs_dir: str
    benchmark_dir: str
    sync_delay_seconds: int


DESTINATIONS: dict[str, DestinationSpec] = {
    "snowflake": DestinationSpec(
        name="snowflake",
        display_name="Snowflake",
        inputs_dir="inputs",
        benchmark_dir="elt-bench/snowflake",
        sync_delay_seconds=0,
    ),
    "databricks": DestinationSpec(
        name="databricks",
        display_name="Databricks",
        inputs_dir="inputs_databricks",
        benchmark_dir="elt-bench/databricks",
        sync_delay_seconds=60,
    ),
    "redshift": DestinationSpec(
        name="redshift",
        display_name="Redshift",
        inputs_dir="inputs_redshift",
        benchmark_dir="elt-bench/redshift",
        sync_delay_seconds=20,
    ),
}


class DestinationPreparationError(RuntimeError):
    """A task namespace could not be reset; the attempt must not proceed."""


def destination_choices() -> tuple[str, ...]:
    return tuple(DESTINATIONS)


def get_destination(name: str) -> DestinationSpec:
    try:
        return DESTINATIONS[name]
    except KeyError as exc:
        choices = ", ".join(destination_choices())
        raise ValueError(f"Unsupported destination {name!r}; choose one of: {choices}") from exc


def resolve_inputs_path(destination: str, path: str | Path | None = None) -> Path:
    spec = get_destination(destination)
    return Path(path).expanduser().resolve() if path else REPO_ROOT / spec.inputs_dir


def resolve_benchmark_path(destination: str, path: str | Path | None = None) -> Path:
    spec = get_destination(destination)
    return Path(path).expanduser().resolve() if path else REPO_ROOT / spec.benchmark_dir


# Keep the standalone SWE and Spider templates aligned via test_agent_prompts.py.
CLOUD_TASK = """Build and run an Airbyte to Snowflake pipeline with Terraform and dbt.
Work in /workspace/elt. Preserve the supplied files, including elt/main.tf.
Use only the sources, workspace, definition IDs and namespace assigned in
/workspace/config.yaml. Keep credentials out of code and messages.
Read /workspace/documentation/README.md, /workspace/data_model.yaml and
/workspace/schemas/ for the requirements.
The field references in /workspace/documentation/ use illustrative values.

Configure the provider in a new .tf file. Read Airbyte.config from the
supplied config. See documentation/airbyte_Provider.md and
documentation/connection.md under /workspace. Include each assigned stream
in configurations.streams with its configured name and sync_mode.
Initialize, validate, plan and apply Terraform. Keep the resources and
elt/terraform.tfstate in place.

Use the Airbyte API to trigger a sync for each applied connection_id.
See /workspace/documentation/trigger_job.md. From /workspace run
python check_job_status.py --help, then use the checker with --timeout 90.
Use config.yaml for any required Airbyte settings. Check again if pending.
Diagnose failures before retrying. Confirm each sync succeeded before dbt.

Use one dbt project under /workspace/elt. Derive the requested tables from
the synced data. Use the configured target, run dbt run from your project
and verify the final tables in Snowflake. Leave your working files in place."""


def adapt_prompt(text: str, destination: str) -> str:
    """Adapt a Snowflake/Databricks/Redshift benchmark prompt."""
    if destination == "duckdb":
        return re.sub(r"\b(?:Snowflake|Databricks|Redshift)\b", "DuckDB", text)
    spec = get_destination(destination)
    text = re.sub(r"\b(?:Snowflake|Databricks|Redshift)\b", spec.display_name, text)

    if spec.sync_delay_seconds:
        text = text.replace(
            "trigger a sync for each applied connection_id.",
            "trigger a sync for each applied connection_id.\n"
            f"Leave at least {spec.sync_delay_seconds} seconds between triggers.",
        )
    if destination == "databricks":
        text = text.replace(
            "Use one dbt project under /workspace/elt.",
            "Use one dbt project under /workspace/elt. "
            "Use OAuth machine-to-machine (M2M)\n"
            "authentication as described in /workspace/documentation/databricks_authentication.md.",
        )
    return text


def _read_yaml(path: Path) -> dict[str, Any]:
    try:
        value = yaml.load(path.read_bytes(), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
    except yaml.YAMLError:
        # Parser diagnostics can include credentials from the offending line.
        raise ValueError(f"Invalid YAML in {path.name}") from None
    if not isinstance(value, dict):
        raise ValueError(f"Expected a mapping in {path}")
    return value


def _read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


_SOURCES = {
    "postgres": ("postgres_definition_id", "source_postgres.md"),
    "mongodb": ("mongodb_definition_id", "source_mongodb_v2.md"),
    "custom_api": ("custom_api_definition_id", "source_custom_api.md"),
    "aws_s3": ("s3_definition_id", "source_s3.md"),
    "flat_files": ("files_definition_id", "source_file.md"),
}

_SHARED_REFERENCES = (
    "airbyte_Provider.md",
    "connection.md",
    "trigger_job.md",
    *(name for _, name in _SOURCES.values()),
)


def solver_references(root: Path, destination: str) -> dict[str, Path]:
    """Use one index for all tasks and just the assigned warehouse's reference."""
    get_destination(destination)
    docs = root / "documentation"
    names = [*_SHARED_REFERENCES, f"destination_{destination}.md"]
    if destination == "databricks":
        names.append("databricks_authentication.md")
    return {"README.md": root / "setup/agent_workspace.md", **{name: docs / name for name in names}}


_LEGACY_INDEX = """# Generated runtime references

The files in this directory are Terraform and Airbyte field references copied
into solver input bundles. Example values, connector definition IDs, and
credential shapes are illustrative. The task's installed `config.yaml` and
the benchmark harness are the runtime sources of truth.

Presence of a destination reference does not establish that a connector
version or warehouse has passed real-runtime certification. In the maintainer
checkout, current status, known limitations, and required evidence are recorded
in `docs/RUNTIME_STATUS.md`.
"""
_LEGACY_OUTPUT = """Create every mart in the same database and schema the raw source
tables are loaded into: the destination namespace named in
`config.yaml`. A mart built in any other schema is not found and does
not count, so do not route marts to a separate schema."""
_SOURCE_SIZE = re.compile(r"^(Source table \w+ of the \w+ database) \(\d+ real rows\)\.$", re.M)


def cloud_workspace_updates(directory: Path) -> dict[str, bytes]:
    """Describe the exact solver-visible changes to a validated cloud installation."""
    raw = (directory / "config.yaml").read_bytes()
    config = yaml.load(raw, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
    if not isinstance(config, dict) or "duckdb" in config:
        return {}
    # Drop host comments and overwritten duplicate fields invisible to comparison
    # of parsed assignments. Preserve actual field values, including literal '#'.
    clean = yaml.dump(config, sort_keys=False, Dumper=getattr(yaml, "CSafeDumper", yaml.SafeDumper))
    changes = {"config.yaml": clean.encode()} if raw != clean.encode() else {}
    file = directory / "documentation/README.md"
    if file.is_file():
        original = file.read_text(encoding="utf-8")
        text = original
        if text.startswith(_LEGACY_INDEX):
            text = (
                "The connector examples are illustrative. Use the assigned settings in "
                "`/workspace/config.yaml`.\n" + text.removeprefix(_LEGACY_INDEX)
            )
        if _LEGACY_OUTPUT in text:
            text = text.replace(
                _LEGACY_OUTPUT,
                "Create the requested models in the destination namespace assigned in `config.yaml`.",
            )
            # Catalog counts from a previous installation are not task requirements.
            contract, heading, tables = text.partition("## Source tables\n")
            text = contract + heading + _SOURCE_SIZE.sub(r"\1.", tables)
        if text != original:
            changes["documentation/README.md"] = text.encode()
    return changes


def cloud_task_settings(record: dict, destination: str) -> dict:
    """Allow installation-specific settings without silently changing the task."""
    runtime = {
        "Airbyte": {
            "username",
            "password",
            "client_id",
            "client_secret",
            "server_url",
            "workspace_id",
            f"{destination}_definition_id",
            *(key for key, _ in _SOURCES.values()),
        },
        "snowflake": {"account", "username", "user", "password", "host", "role", "warehouse"},
        "databricks": {"database", "hostname", "client_id", "secret", "http_path"},
        "redshift": {
            "host",
            "port",
            "database",
            "username",
            "password",
            "s3_bucket_name",
            "s3_bucket_region",
            "access_key_id",
            "secret_access_key",
        },
    }
    result = dict(record)
    for section in ("Airbyte", destination):
        if section not in record:
            continue
        values = dict(record[section])
        values["config"] = {
            key: value for key, value in values["config"].items() if key not in runtime[section]
        }
        result[section] = values
    return result


def _check_job_helper(path: Path) -> None:
    """Check the flag named in the common prompt without running a task script."""
    try:
        script = ast.parse(path.read_bytes())
    except (SyntaxError, ValueError):
        raise ValueError("Invalid published check_job_status.py") from None
    for node in ast.walk(script):
        if not isinstance(node, ast.Call):
            continue
        option = getattr(node.func, "attr", None) or getattr(node.func, "id", None)
        if option in {"add_argument", "option"} and any(
            isinstance(arg, ast.Constant) and arg.value == "--timeout" for arg in node.args
        ):
            return
    raise ValueError("The published check_job_status.py must support --timeout")


def preflight_solver_roster(
    destination: str,
    inputs: Path,
    release: Path,
    tasks: list[str],
) -> None:
    """Check the selected tasks against the checkout before touching any warehouse."""
    root = release.parent.parent
    shared = solver_references(root, destination)
    checked_shared = False
    for task in tasks:
        directory = inputs / task
        source = release / task
        if directory.is_symlink() or source.is_symlink():
            raise ValueError(f"Unexpected task directory link for {task}")
        self_contained = (source / "documentation").is_dir()
        if not self_contained and not checked_shared:
            if not shared["README.md"].is_file():
                raise ValueError(
                    "Cloud release lacks setup/agent_workspace.md. "
                    "Supply a compatible release and matching installed inputs."
                )
            helper = root / "setup/check_job_status.py"
            if not helper.is_file():
                raise ValueError("Cloud release lacks setup/check_job_status.py")
            _check_job_helper(helper)
            checked_shared = True
        config = _read_yaml(directory / "config.yaml")
        installed = validate_solver_input(destination, directory, config)
        published = _read_yaml(source / "config.yaml")
        if cloud_task_settings(config, destination) != cloud_task_settings(published, destination):
            raise ValueError(f"Task assignments differ from the release for {task}")
        # A self-contained release carries its own references and schemas.
        if self_contained:
            expected = {
                str(p.relative_to(source)): p
                for p in source.rglob("*")
                if p.is_file() and p.name not in {"config.yaml", f"{destination}_credential.json"}
            }
        else:
            schemas = release.parent / "schemas" / task
            expected = {
                "data_model.yaml": source / "data_model.yaml",
                "elt/main.tf": root / "setup/main.tf",
                "check_job_status.py": root / "setup/check_job_status.py",
                **{f"documentation/{name}": path for name, path in shared.items()},
                **{f"schemas/{p.name}": p for p in schemas.glob("*.csv")},
            }
        if installed != set(expected):
            raise ValueError(f"Installed file set differs from the release for {task}")
        for name, original in expected.items():
            if (
                original.is_symlink()
                or not original.is_file()
                or original.read_bytes() != (directory / name).read_bytes()
            ):
                raise ValueError(f"Installed {name} differs from the release for {task}")
        if self_contained:
            _check_job_helper(expected["check_job_status.py"])


def validate_solver_input(destination: str, directory: Path, document: dict) -> set[str]:
    """Validate a full task and return the names of its static public files."""
    get_destination(destination)
    try:
        airbyte = document["Airbyte"]["config"]
        server = urlsplit(airbyte["server_url"])
        _ = server.port
        if (
            server.scheme not in {"http", "https"}
            or not server.hostname
            or server.username is not None
            or server.query
            or server.fragment
            or airbyte.get("namespace_definition") != "destination"
        ):
            raise ValueError
        auth = (("username", "password"), ("client_id", "client_secret"))
        if not any(
            all(
                isinstance(airbyte.get(k), str)
                and airbyte[k].strip()
                and not airbyte[k].strip().startswith("<")
                for k in pair
            )
            for pair in auth
        ):
            raise ValueError
        fields = ["workspace_id", f"{destination}_definition_id"]
        fields.extend(key for source, (key, _) in _SOURCES.items() if document.get(source))
        if any(not UUID(str(airbyte[key])).int for key in fields):
            raise ValueError
    except (KeyError, TypeError, AttributeError, ValueError):
        raise ValueError(
            "Install the Airbyte endpoint, credentials, namespace and assigned IDs"
        ) from None

    # The host can reset a schema using a separate administrative login.
    # Check the actual solver settings before that login can mask missing fields.
    required_fields = {
        "snowflake": ("account", "database", "schema", "warehouse", "password"),
        "databricks": ("hostname", "http_path", "client_id", "secret", "database", "schema"),
        "redshift": (
            "host", "port", "database", "schema", "username", "password",
            "s3_bucket_name", "s3_bucket_region", "access_key_id", "secret_access_key",
        ),
    }[destination]
    try:
        settings = document[destination]["config"]
        for field in required_fields:
            value = settings[field]
            if field == "port":
                if not str(value).isdecimal() or not 0 < int(value) <= 65535:
                    raise ValueError
            elif not isinstance(value, str) or not value.strip() or value.strip().startswith("<"):
                raise ValueError
        if destination == "snowflake":
            user = settings.get("username") or settings.get("user")
            if not isinstance(user, str) or not user.strip() or user.strip().startswith("<"):
                raise ValueError
    except (KeyError, TypeError, AttributeError, ValueError):
        raise ValueError(f"Install the solver's {destination} settings before preparing a task") from None

    references = [
        "airbyte_Provider.md",
        "connection.md",
        "trigger_job.md",
        f"destination_{destination}.md",
    ]
    if destination == "databricks":
        references.append("databricks_authentication.md")
    names = []
    for source, (_, reference) in _SOURCES.items():
        if not document.get(source):
            continue
        references.append(reference)
        try:
            rows = document[source]
            if source == "aws_s3":
                rows = rows["data"]
            if source in {"flat_files", "aws_s3"}:
                tables = [row["table"] for row in rows if row["sync_mode"]]
                if len(tables) != len(rows):
                    raise ValueError
            else:
                tables = rows["config"]["tables"] if rows["config"]["sync_mode"] else []
            if (
                not isinstance(tables, list)
                or not tables
                or any(not isinstance(name, str) or not name.strip() for name in tables)
            ):
                raise ValueError
            names.extend(name.casefold() for name in tables)
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"Invalid {source} stream names or sync modes") from None
    schemas = {
        p.stem.casefold()
        for p in (directory / "schemas").glob("*.csv")
        if p.is_file() and p.stat().st_size
    }
    if not names or len(set(names)) != len(names) or set(names) != schemas:
        raise ValueError("Check the assigned stream names and schema files")
    required = [
        "documentation/README.md",
        "elt/main.tf",
        "data_model.yaml",
        "check_job_status.py",
        *("documentation/" + name for name in references),
    ]
    for name in required:
        path = directory / name
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Missing or empty task input {name}")
    allowed = {
        "config.yaml",
        f"{destination}_credential.json",
        "data_model.yaml",
        "check_job_status.py",
        "elt/main.tf",
        *("documentation/" + name for name in solver_references(REPO_ROOT, destination)),
    }
    installed = set()
    for path in directory.rglob("*"):
        name = str(path.relative_to(directory))
        if not path.is_symlink():
            if path.is_dir() and name in {"elt", "schemas", "documentation"}:
                continue
            if path.is_file() and (
                name in allowed
                or (
                    path.parent == directory / "schemas"
                    and path.suffix == ".csv"
                    and path.stem.casefold() in schemas
                )
            ):
                installed.add(name)
                continue
        raise ValueError("Unexpected link, private data or prior attempt in task inputs")
    return installed - {"config.yaml", f"{destination}_credential.json"}


def _load_destination_config(
    destination: str,
    task_input_dir: Path,
    credential_path: str | Path | None,
) -> dict[str, Any]:
    config_path = task_input_dir / "config.yaml"
    config = _read_yaml(config_path)
    try:
        destination_config = config[destination]["config"]
    except (KeyError, TypeError) as exc:
        raise ValueError(
            f"{config_path} does not contain {destination}.config"
        ) from exc
    if not isinstance(destination_config, dict):
        raise ValueError(f"{destination}.config in {config_path} must be a mapping")

    # Direct namespace administration may supply only a destination section.
    # Every full solver bundle must be complete before dropping a schema.
    if "Airbyte" in config or (task_input_dir / "data_model.yaml").exists():
        validate_solver_input(destination, task_input_dir, config)
    result = dict(destination_config)
    credentials: dict[str, Any] = {}
    if credential_path:
        credentials = _read_json(Path(credential_path).expanduser().resolve())
    else:
        generated_credential = task_input_dir / f"{destination}_credential.json"
        if generated_credential.is_file():
            credentials = _read_json(generated_credential)

    if destination == "snowflake":
        if credentials.get("role"):
            result["_connection_role"] = credentials["role"]
        if credentials.get("warehouse"):
            result["_connection_warehouse"] = credentials["warehouse"]
        credentials = {
            key: value
            for key, value in credentials.items()
            if key not in {"role", "warehouse", "database", "schema"}
        }
    result.update(credentials)
    return result


def _require(config: Mapping[str, Any], *keys: str) -> None:
    missing = [
        key
        for key in keys
        if config.get(key) in (None, "") or str(config.get(key)).startswith("<")
    ]
    if missing:
        raise ValueError(f"Missing destination configuration: {', '.join(missing)}")


def _ansi_identifier(value: Any) -> str:
    return '"' + str(value).replace('"', '""') + '"'


def _backtick_identifier(value: Any) -> str:
    return "`" + str(value).replace("`", "``") + "`"


_SNOWFLAKE_UNQUOTED = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")


def snowflake_identifier(value: Any) -> str:
    """Render an identifier the way Snowflake resolves unquoted references.

    Airbyte's destination connector and evaluation/db_connectors.py address
    the configured names without quotes, which Snowflake folds to upper case.
    Reset must target the same objects, so the name is emitted unquoted and
    upper-cased.  Names that cannot be written unquoted are rejected instead
    of quoted: quoting would create an object the loader and evaluator cannot
    see.
    """
    text = str(value)
    if not _SNOWFLAKE_UNQUOTED.match(text):
        raise ValueError(
            f"Snowflake identifier {text!r} cannot be addressed without "
            "quotes; use letters, digits, and underscores starting with a "
            "letter or underscore"
        )
    return text.upper()


def prepare_destination(
    destination: str,
    task_input_dir: str | Path,
    credential_path: str | Path | None = None,
) -> str:
    """Drop and recreate the task namespace, returning its qualified name."""
    get_destination(destination)
    task_input_dir = Path(task_input_dir).expanduser().resolve()
    try:
        config = _load_destination_config(destination, task_input_dir, credential_path)
        if destination == "snowflake":
            return _prepare_snowflake(config)
        if destination == "databricks":
            return _prepare_databricks(config)
        return _prepare_redshift(config)
    except Exception as exc:
        raise DestinationPreparationError(
            f"Could not reset the {destination} namespace for "
            f"{task_input_dir.name}: {exc}"
        ) from exc


def _prepare_snowflake(config: Mapping[str, Any]) -> str:
    _require(config, "account", "password", "database", "schema")
    user = config.get("user") or config.get("username")
    if not user:
        raise ValueError("Missing destination configuration: user/username")

    import snowflake.connector

    database = snowflake_identifier(config["database"])
    schema = snowflake_identifier(config["schema"])
    role = config.get("role")
    connection_args = {
        "account": config["account"],
        "user": user,
        "password": config["password"],
    }
    connection_warehouse = config.get("_connection_warehouse") or config.get("warehouse")
    connection_role = config.get("_connection_role")
    if connection_warehouse:
        connection_args["warehouse"] = connection_warehouse
    if connection_role:
        connection_args["role"] = connection_role

    with snowflake.connector.connect(**connection_args) as connection:
        with connection.cursor() as cursor:
            cursor.execute(f"CREATE DATABASE IF NOT EXISTS {database}")
            cursor.execute(f"DROP SCHEMA IF EXISTS {database}.{schema} CASCADE")
            cursor.execute(f"CREATE SCHEMA {database}.{schema}")
            if role:
                role_identifier = snowflake_identifier(role)
                cursor.execute(
                    f"GRANT OWNERSHIP ON SCHEMA {database}.{schema} "
                    f"TO ROLE {role_identifier}"
                )
    return f"{database}.{schema}"


def _prepare_databricks(config: Mapping[str, Any]) -> str:
    _require(
        config,
        "hostname",
        "http_path",
        "client_id",
        "secret",
        "database",
        "schema",
    )

    from databricks import sql
    from databricks.sdk.core import Config, oauth_service_principal

    hostname = str(config["hostname"]).removeprefix("https://")
    oauth_config = Config(
        host=f"https://{hostname}",
        client_id=config["client_id"],
        client_secret=config["secret"],
    )

    def credential_provider():
        return oauth_service_principal(oauth_config)

    catalog = _backtick_identifier(config["database"])
    schema = _backtick_identifier(config["schema"])
    with sql.connect(
        server_hostname=hostname,
        http_path=config["http_path"],
        credentials_provider=credential_provider,
    ) as connection:
        with connection.cursor() as cursor:
            cursor.execute(f"DROP SCHEMA IF EXISTS {catalog}.{schema} CASCADE")
            cursor.execute(f"CREATE SCHEMA {catalog}.{schema}")
    return f"{config['database']}.{config['schema']}"


def _prepare_redshift(config: Mapping[str, Any]) -> str:
    _require(config, "host", "port", "database", "password", "schema")
    user = config.get("user") or config.get("username")
    if not user:
        raise ValueError("Missing destination configuration: user/username")

    import redshift_connector

    schema = _ansi_identifier(str(config["schema"]).lower())
    with redshift_connector.connect(
        host=config["host"],
        port=int(config["port"]),
        database=config["database"],
        user=user,
        password=config["password"],
    ) as connection:
        connection.autocommit = True
        with connection.cursor() as cursor:
            cursor.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")
            cursor.execute(f"CREATE SCHEMA {schema}")
    return f"{config['database']}.{str(config['schema']).lower()}"
