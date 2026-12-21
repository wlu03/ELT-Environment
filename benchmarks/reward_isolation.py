"""Exercise real DuckDB/dbt replay and scoring with synthetic, offline source populations."""

from __future__ import annotations

import argparse
import json
import tempfile
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from uuid import uuid4

import duckdb
from elt_taskgen.models import ColumnType, MartColumn

from elt_environment import duckdb_grader as grader
from elt_environment.terraform_evidence import active_connections

# These tiny controls never enter a task workspace. Vary only the input value.
PROJECT = """name: synthetic
version: '1.0'
config-version: 2
profile: elt_environment
models:
  synthetic:
    +materialized: table
"""
CONNECTION = """resource "airbyte_connection" "orders" {
  source_id = airbyte_source_custom.source.source_id
  destination_id = airbyte_destination_custom.destination.destination_id
  name = "orders"
}
"""
MODELS = {
    "computed": "select amount from main._airbyte_raw_orders",
    "constant": "select 17 as amount",
    "prefilled_only": None,
}


def run_case(root, kind):
    release = root / "bundle"
    task = "synthetic"
    public, private = [release / part / task for part in ("public", "private")]
    storage = root / "elt-duckdb-test"
    work = root / "grader"
    for folder in (public, private, storage, work):
        folder.mkdir(parents=True)
    definition, workspace, cid, source, dest = [str(uuid4()) for _ in range(5)]
    (public / "config.yaml").write_text(
        json.dumps({"duckdb": {"config": {"definition_id": definition}}})
    )
    (private / "task_ir.json").write_text(json.dumps({"family_id": "synthetic", "task_id": task}))
    (private / "manifest.json").write_text("{}")
    values = [17 + index for index in range(len(grader.HIDDEN))]
    for population, value in zip(grader.HIDDEN, values, strict=True):
        (private / "populations" / population / "rendered").mkdir(parents=True)
        answer = private / "answer_key" / "gold" / population
        answer.mkdir(parents=True)
        (answer / "stage1_counts.json").write_text(json.dumps({"orders": 1}))
        (answer / "report.csv").write_text(f"amount\n{value}\n")
    mart = SimpleNamespace(
        name="report",
        key_columns=("amount",),
        columns=(MartColumn(name="amount", type=ColumnType.INTEGER, description="amount"),),
    )
    ir = SimpleNamespace(tables=[SimpleNamespace(name="orders")], marts=[mart])
    files = {"elt/resources.tf": CONNECTION}
    if sql := MODELS[kind]:
        files.update({"elt/reports/dbt_project.yml": PROJECT, "elt/reports/models/report.sql": sql})
    state = root / "terraform.tfstate"
    state.write_text(
        json.dumps(
            {
                "resources": [
                    {
                        "type": "airbyte_connection",
                        "mode": "managed",
                        "name": "orders",
                        "instances": [
                            {
                                "attributes": {
                                    "connection_id": cid,
                                    "source_id": source,
                                    "destination_id": dest,
                                }
                            }
                        ],
                    }
                ]
            }
        )
    )
    receipt = dict(
        connection_ids=[cid], terraform_connections=active_connections(state), storage=str(storage)
    )
    request = dict(
        task_id=task,
        release_dir=str(release),
        destination="duckdb",
        files=files,
        runtime=receipt,
        finished=True,
        result="SUCCESS",
        reward=1,
    )
    runtime = dict(
        task_id=task,
        release_dir=str(release),
        local_root=str(root),
        definition_id=definition,
        workspace_id=workspace,
        development=dict(
            release_dir=str(release),
            task_id=task,
            population="development",
            environment_dir=str(root),
            rendered_root=str(root),
            manifest_path=str(private / "manifest.json"),
            compose_path=str(root / "compose.yaml"),
            project="fixture",
            network="fixture",
        ),
    )
    db = storage / "warehouse.duckdb"
    with duckdb.connect(str(db)) as conn:
        conn.execute("create schema elt_models")
        conn.execute("create table elt_models.report as select 17 as amount")
    client = Mock()
    client.list_connections.return_value = [
        dict(
            connectionId=cid,
            sourceId=source,
            destinationId=dest,
            configurations={"streams": [{"name": "orders"}]},
        )
    ]

    def read_api(method, path):
        if (method, path) == ("GET", f"destinations/{dest}"):
            return {
                "definitionId": definition,
                "configuration": {"destination_path": f"/local/{storage.name}/warehouse.duckdb"},
            }
        if method == "GET" and path.startswith(f"jobs?connectionId={cid}"):
            return {"data": []}
        raise AssertionError("unexpected control-plane operation")

    client.request.side_effect = read_api
    loaded = []

    def sync(ids, **_):
        if ids != [cid] or db.exists():
            raise AssertionError("development or previous population survived")
        amount = values[len(loaded)]
        with duckdb.connect(str(db)) as conn:
            conn.execute("create table _airbyte_raw_orders as select ? as amount", [amount])
        loaded.append(amount)

    client.trigger_and_wait_receipt.side_effect = sync
    # Replace the source infrastructure and test task metadata only. Registration,
    # projection, fresh storage, Docker, dbt and the typed comparator run normally.
    with ExitStack() as stack:
        stack.enter_context(patch.object(grader, "log_dbt"))
        stack.enter_context(patch.object(grader, "task_from_json", return_value=ir))
        stack.enter_context(patch.object(grader.SourceEnvironment, "stop"))
        for name in ("start", "seed", "stop"):
            stack.enter_context(patch.object(grader.GeneratedSources, name))
        stack.enter_context(patch.object(grader, "_compose_document", return_value={}))
        stack.enter_context(patch.object(grader, "configure_generated"))
        score = grader.replay(request, runtime, client, work)
    if loaded != values or not score["label_valid"] or not score["metrics"]["el_pass"]:
        raise AssertionError("missing source replay")
    matches = sum(int(score["metrics"][f"t_{p}"]) for p in grader.HIDDEN)
    expected = {"computed": len(values), "constant": 1, "prefilled_only": 0}
    if (
        matches != expected[kind]
        or score["metrics"]["r_t"] != float(kind == "computed")
        or score["reward"] != (1 if kind == "computed" else 0.5)
    ):
        raise AssertionError(f"unexpected independent transformation score in {kind}")
    return {
        "populations": len(loaded),
        "matching_populations": matches,
        "transformation": score["metrics"]["r_t"],
        "load": score["metrics"]["el_pass"],
        "reward": score["reward"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    report = {"source": "synthetic", "real_dbt": True, "model_requests": 0, "controls": {}}
    for case in MODELS:
        with tempfile.TemporaryDirectory(prefix="elt-replay-check-") as root:
            report["controls"][case] = run_case(Path(root).resolve(), case)
    if args.reference and json.loads(args.reference.read_bytes()) != report:
        raise ValueError("reward control outcome changed")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
