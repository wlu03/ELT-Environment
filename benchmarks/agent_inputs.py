"""Audit the exact solver input layout without model requests or a running Airbyte."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import tempfile
from collections import Counter
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from uuid import NAMESPACE_URL, uuid5
from zipfile import ZipFile

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "runtime"))

import elt_bench_evaluation as upstream  # noqa: E402
from elt_environment.agent_worker import duckdb_task_prompt  # noqa: E402
from elt_environment.development_preflight import missing_streams  # noqa: E402
from elt_environment.duckdb_guide import DESTINATION, GUIDE, INDEX, SOURCES  # noqa: E402
from elt_environment.duckdb_target import duckdb_profile, stage_duckdb_input  # noqa: E402
from elt_environment.runner import AgentConfig, public_snapshot, validate_input  # noqa: E402

BUNDLE = (
    upstream.TASKGEN
    / "runs/new50_population_ablation_20261119/tinker_elt_environment_suite/bundle_duckdb"
)
CLOUD_DOCS = {
    "destination_snowflake.md",
    "destination_databricks.md",
    "destination_redshift.md",
    "databricks_authentication.md",
}
PASSWORD = "STARTUP_FIXTURE_PASSWORD"


def fixture_id(label):
    return str(uuid5(NAMESPACE_URL, "urn:elt-startup:" + label))


class OfflineRegistry:
    def list_source_definitions(self, workspace):
        return [
            {"sourceDefinitionId": item.definition_id, "dockerImageTag": item.connector_version}
            for item in upstream.SOURCE_CONNECTOR_CONTRACTS.values()
        ]

    def publish_declarative_source_definition(self, workspace, *, name, manifest):
        return fixture_id("custom_api")

    def request(self, method, path, payload):
        if method != "POST" or not path.endswith("/create_custom"):
            raise AssertionError("unexpected call to offline registry")
        return {"sourceDefinitionId": fixture_id(payload["sourceDefinition"]["name"])}


def install(config):
    airbyte = config["Airbyte"]["config"]
    airbyte.pop("snowflake_definition_id", None)
    airbyte.update(
        username="fixture",
        password=PASSWORD,
        server_url="http://elt-egress:7801/api/public/v1/",
        workspace_id=fixture_id("workspace"),
    )
    config["duckdb"] = {"config": {"definition_id": fixture_id("duckdb"), "schema": "main"}}


def audit(root, original, installed, summary, digest):
    task = SimpleNamespace(task_id=installed.name, public_dir=original, destination="duckdb")
    settings = AgentConfig(
        agent="swe", inputs_root=str(installed.parent), duckdb_local_root=str(root)
    )
    validate_input(settings, task)
    target = root / "workspace"
    stage_duckdb_input(installed, target, root / "fixture")
    config = upstream.read_yaml(target / "config.yaml")
    streams = missing_streams(config, {})
    schemas = {
        path.stem.casefold()
        for path in (target / "schemas").iterdir()
        if path.is_file() and path.stat().st_size
    }
    source_names = {name.casefold() for name in streams}
    if not source_names or len(source_names) != len(streams) or not source_names <= schemas:
        raise ValueError(f"{task.task_id}: missing, empty or ambiguous source schema")
    if config["duckdb"]["config"]["destination_path"] != "/local/fixture/warehouse.duckdb":
        raise ValueError("wrong attempt path")
    if upstream.read_yaml(target / "profiles.yml") != duckdb_profile():
        raise ValueError("wrong dbt profile")
    models = upstream.read_yaml(target / "data_model.yaml")["models"]
    if not models or any(not m.get("name") or not m.get("columns") for m in models):
        raise ValueError(f"{task.task_id}: missing model names or columns")
    docs = target / "documentation"
    if CLOUD_DOCS.intersection(p.name for p in docs.iterdir()):
        raise ValueError(f"{task.task_id}: cloud-only instructions present")
    guide_file = docs / "duckdb_start.md"
    if guide_file.read_bytes() != GUIDE.read_bytes():
        raise ValueError("task-specific changes to the shared guide")
    guide = guide_file.read_text()
    if PASSWORD in guide or "check_streams.py" in guide or "configuration.streams" in guide:
        raise ValueError("incorrect instructions in startup guide")
    for link in re.findall(r"\]\(([^)]+)\)", guide):
        if "/" in link or not (docs / link).is_file() or not (docs / link).stat().st_size:
            raise ValueError("broken startup link")
    for name in (
        "README.md",
        "airbyte_Provider.md",
        "connection.md",
        "trigger_job.md",
        "destination_duckdb.md",
    ):
        if not (docs / name).is_file() or name not in guide:
            raise ValueError(f"{task.task_id}: missing {name}")
    for section, (key, filename) in SOURCES.items():
        present = bool(config.get(section))
        if key not in guide or filename not in guide or not (docs / filename).is_file():
            raise ValueError(f"{task.task_id}: incorrect {section} guidance")
        summary[section] += present
    vendored = (target / "vendor/dbt_utils/dbt_project.yml").is_file()
    if vendored != (docs / "dbt_utils.md").is_file():
        raise ValueError("incomplete offline dependency instructions")
    if (
        not (target / "check_job_status.py").is_file()
        or not (target / "wait_for_job.py").is_file()
        or "wait_for_job.py" not in guide
        or "0.6.5" not in (target / "elt/main.tf").read_text()
    ):
        raise ValueError("missing entrypoints")
    original_notes = (original / "documentation/README.md").read_text()
    notes = (docs / "README.md").read_text()
    if not notes.startswith(INDEX) or (docs / "destination_duckdb.md").read_text() != DESTINATION:
        raise ValueError("unexpected workspace or destination reference")
    if any(
        term in notes
        for term in (
            "same database and schema the raw",
            "real rows)",
            "docs/RUNTIME_STATUS.md",
            "do not route marts",
        )
    ):
        raise ValueError("obsolete runtime instructions or row counts")
    # Compare the task title, spec and schema blocks independently of the
    # installer. Only the cloud placement paragraph and catalog sizes vary.
    if "## Transformation specification" in original_notes:
        title = original_notes.split("\n\n# ", 1)[1].split("\n\nCreate every mart", 1)[0]
        source = original_notes.split("## Source tables\n", 1)[1]
        expected, count = re.subn(r" \(\d+ real rows\)\.$", ".", source, flags=re.M)
        placement = "Use the supplied dbt profile to create the requested models in `elt_models`."
        if notes != f"{INDEX}\n# {title}\n\n{placement}\n\n## Source tables\n{expected}":
            raise ValueError("changed task requirements or incorrect output schema")
        summary.update(
            warehouse_instructions_corrected=1,
            tasks_with_catalog_sizes=int(count > 0),
            catalog_row_counts_removed=count,
        )
    elif notes != INDEX:
        raise ValueError("unexpected extra instructions")
    snapshot = public_snapshot(target, protect_provider=True)
    if any(Path(p).name in {"task_ir.json", ".env", "terraform.tfstate"} for p in snapshot):
        raise ValueError("private file in public snapshot")
    # Exclude runtime names, endpoints and credentials, which vary by installation.
    del snapshot["config.yaml"]
    digest.update(json.dumps([task.task_id, sorted(streams), snapshot], sort_keys=True).encode())
    summary.update(
        tasks=1, streams=len(streams), models=len(models), offline_dbt_utils=int(vendored)
    )


def audit_generated(bundle, summary, digest):
    for source in sorted((bundle / "public").iterdir()):
        if not source.is_dir() or not (source / "config.yaml").is_file():
            continue
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            installed = root / "installed" / source.name
            shutil.copytree(source, installed)
            config = upstream.read_yaml(source / "config.yaml")
            install(config)
            for section, field in (
                ("custom_api", "custom_api_definition_id"),
                ("flat_files", "files_definition_id"),
            ):
                if config.get(section):
                    config["Airbyte"]["config"][field] = fixture_id(section)
            (installed / "config.yaml").write_text(yaml.safe_dump(config))
            audit(root, source, installed, summary, digest)


def audit_bench(assets, stage_sources, summary, digest):
    bench = upstream.BENCH
    registry = OfflineRegistry()
    hosts = upstream.BenchmarkRuntime().hosts
    counts = upstream.read(bench / "evaluation/table.json")
    rest = upstream.read_yaml(bench / "setup/elt_snowflake.yaml")
    with ZipFile(assets / "data_db.zip") as db, ZipFile(assets / "data_api.zip") as api:
        db_members = {name.casefold(): name for name in db.namelist()}
        for name in sorted(counts):
            task = upstream.load_task(bench, assets, name, rest, hosts)
            upstream.check_task(task, counts[name], db_members, api)
            with tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                if stage_sources:
                    seed = root / "seed"
                    seed.mkdir()
                    config, _ = upstream.stage_sources(task, db, db_members, api, seed, hosts)
                else:
                    config = deepcopy(task.config)
                    config.pop("snowflake")
                install(config)
                upstream.register_sources(
                    registry,
                    fixture_id("workspace"),
                    config,
                    task.rest,
                    large_load=sum(counts[name].values()) > 6_000_000,
                )
                installed = upstream.stage_task(task, root / "release", root / "inputs", config)
                audit(root, root / "release/public" / name, installed, summary, digest)
            if stage_sources and summary["tasks"] % 10 == 0:
                print(summary["tasks"], "original tasks staged", file=sys.stderr, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=BUNDLE)
    parser.add_argument("--assets", type=Path, default=upstream.STATE / "assets")
    parser.add_argument(
        "--stage-sources", action="store_true", help="Also prepare every archived source locally"
    )
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    digest = hashlib.sha256()
    for feedback in (False, True):
        for swe in (False, True):
            digest.update(duckdb_task_prompt(agent_feedback=feedback, swe=swe).encode())
    original, generated = Counter(), Counter()
    audit_generated(args.bundle, generated, digest)
    audit_bench(args.assets, args.stage_sources, original, digest)
    if original["tasks"] != 100 or generated["tasks"] != 50:
        raise ValueError("expected the complete 100 and 50 task rosters")
    result = {
        "original": dict(original),
        "generated": dict(generated),
        "shared_guide_sha256": hashlib.sha256(GUIDE.read_bytes()).hexdigest(),
        "sha256": digest.hexdigest(),
    }
    if args.reference and json.loads(args.reference.read_bytes()) != result:
        raise ValueError("agent inputs or prompt changed")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
