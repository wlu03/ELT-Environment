"""Install the fixed DuckDB guide and adapt legacy public reference text."""

import re
import shutil
from pathlib import Path

GUIDE = Path(__file__).with_name("duckdb_start.md")

SOURCES = {
    "postgres": ("postgres_definition_id", "source_postgres.md"),
    "mongodb": ("mongodb_definition_id", "source_mongodb_v2.md"),
    "custom_api": ("custom_api_definition_id", "source_custom_api.md"),
    "aws_s3": ("s3_definition_id", "source_s3.md"),
    "flat_files": ("files_definition_id", "source_file.md"),
}

DESTINATION = """# DuckDB destination

The resource type is `airbyte_destination_custom`. The workspace ID comes
from `Airbyte.config.workspace_id`. Use the assigned `duckdb.config.definition_id`.
The JSON configuration fields are `destination_path` and `schema` from
`duckdb.config`. Keep the supplied Airbyte path under `/local/`. The same
file is visible to the solver at `/duckdb/warehouse.duckdb`.
"""

INDEX = "Read [the DuckDB workspace reference](duckdb_start.md) and `../data_model.yaml`.\n"

# The published cloud index points outside the solver mount. Some generated
# DuckDB bundles append the public task specification to that same index.
_CLOUD_INDEX = """# Generated runtime references

The files in this directory are Terraform and Airbyte field references copied
into solver input bundles. Example values, connector definition IDs, and
credential shapes are illustrative. The task's installed `config.yaml` and
the benchmark harness are the runtime sources of truth.

Presence of a destination reference does not establish that a connector
version or warehouse has passed real-runtime certification. In the maintainer
checkout, current status, known limitations, and required evidence are recorded
in `docs/RUNTIME_STATUS.md`.
"""
_CLOUD_OUTPUT = """Create every mart in the same database and schema the raw source
tables are loaded into: the destination namespace named in
`config.yaml`. A mart built in any other schema is not found and does
not count, so do not route marts to a separate schema."""
_DUCKDB_OUTPUT = "Use the supplied dbt profile to create the requested models in `elt_models`."
_OLD_DESTINATION = (
    "# DuckDB destination\n\n"
    "Read the DuckDB definition ID, destination path, and schema from config.yaml. "
    "For the Airbyte destination connector use destination_path and schema in its configuration. "
    "Set each connection to use the destination namespace and preserve stream names. "
    "Wait for each sync to finish before triggering another sync or running dbt.\n\n"
    "Read source rows from main._airbyte_raw_<stream> and extract the source columns from "
    "_airbyte_data. Use profile elt_environment and dbt run --profiles-dir /workspace to "
    "write models in elt_models.\n"
)
# A few generated source descriptions quote the size of the author's original
# dataset. It is not a requirement and need not match the installed rows.
_ORIGIN_SIZE = re.compile(r"^(Source table \w+ of the \w+ database) \(\d+ real rows\)\.$", re.M)


def stage_published_references(source: Path, docs: Path) -> None:
    """Use only connector files from the published shared directory, never local notes."""
    docs.mkdir()
    (docs / "README.md").write_text(INDEX, encoding="utf-8")
    for name in (
        "airbyte_Provider.md",
        "connection.md",
        "trigger_job.md",
        *(file for _, file in SOURCES.values()),
    ):
        shutil.copyfile(source / name, docs / name)


def _workspace_notes(text: str) -> str:
    if text.startswith(_CLOUD_INDEX):
        text = INDEX + text.removeprefix(_CLOUD_INDEX)
    if _CLOUD_OUTPUT in text:
        text = text.replace(_CLOUD_OUTPUT, _DUCKDB_OUTPUT)
        specification, heading, sources = text.partition("## Source tables\n")
        text = specification + heading + _ORIGIN_SIZE.sub(r"\1.", sources)
    if "same database and schema the raw source" in " ".join(text.lower().split()):
        raise ValueError("conflicting warehouse instructions in documentation/README.md")
    return text


def write_duckdb_guide(root: Path) -> None:
    docs = root / "documentation"
    docs.mkdir(exist_ok=True)
    notes = docs / "README.md"
    original = notes.read_text(encoding="utf-8") if notes.exists() else None
    updated = _workspace_notes(original) if original is not None else INDEX
    if original != updated:
        notes.write_text(updated, encoding="utf-8")
    destination = docs / "destination_duckdb.md"
    if not destination.exists() or destination.read_text(encoding="utf-8") == _OLD_DESTINATION:
        destination.write_text(DESTINATION, encoding="utf-8")
    with (docs / "duckdb_start.md").open("xb") as guide:
        guide.write(GUIDE.read_bytes())
