"""Private replay requires agreement between source, state and the scoped service."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock
from uuid import uuid4

from elt_environment.duckdb_grader import registered_submission
from elt_environment.terraform_evidence import (
    active_connections,
    connection_labels,
    replayable_connections,
)

GOOD = """resource "airbyte_connection" "sales" {
  for_each = local.inputs
  name = each.key
  source_id = each.value.source_id
  destination_id = airbyte_destination_custom.shared.destination_id
}
"""


class TerraformEvidenceTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name).resolve()
        self.state = self.root / "terraform.tfstate"
        self.destination = str(uuid4())
        self.instances = [
            {
                "index_key": idx,
                "attributes": {
                    "connection_id": str(uuid4()),
                    "source_id": str(uuid4()),
                    "destination_id": self.destination,
                    "irrelevant": "do-not-copy",
                },
            }
            for idx in (0, 1)
        ]
        self.resource = {
            "mode": "managed",
            "type": "airbyte_connection",
            "name": "sales",
            "instances": self.instances,
        }
        self.files = {"elt/main.tf": "terraform {}\n", "elt/connections.tf": GOOD}
        self.registered = {
            row["attributes"]["connection_id"]: {
                "sourceId": row["attributes"]["source_id"],
                "destinationId": self.destination,
                "connectionId": row["attributes"]["connection_id"],
            }
            for row in self.instances
        }

    def receipt(self):
        self.state.write_text(json.dumps({"resources": [self.resource]}))
        evidence = active_connections(self.state)
        self.assertNotIn("do-not-copy", json.dumps(evidence))
        return {"connection_ids": sorted(evidence), "terraform_connections": evidence}

    def test_indexed_connections_require_both_assigned_endpoints(self):
        receipt = self.receipt()
        self.assertEqual(
            replayable_connections(self.files, receipt, self.registered), sorted(self.registered)
        )
        first, second = sorted(self.registered)
        self.registered[first]["sourceId"] = str(uuid4())
        self.assertEqual(replayable_connections(self.files, receipt, self.registered), [second])
        self.registered[second]["destinationId"] = str(uuid4())
        self.assertEqual(replayable_connections(self.files, receipt, self.registered), [])

    def test_no_active_state_evidence_from_stale_or_incomplete_rows(self):
        for change in ({"mode": "data"}, {"name": ""}, {"instances": [None]}):
            original = self.resource.copy()
            self.resource.update(change)
            self.assertFalse(self.receipt()["connection_ids"])
            self.resource = original
        self.instances[0]["deposed"] = "old"
        del self.instances[1]["attributes"]["source_id"]
        self.assertFalse(self.receipt()["connection_ids"])
        self.state.write_text("{")
        self.assertFalse(active_connections(self.state))
        link = self.root / "link"
        link.symlink_to(self.state)
        self.assertFalse(active_connections(link))

    def test_require_actual_resource_and_fields_not_comments_literals_or_sql(self):
        for text in (
            "terraform {}",
            "/*\n" + GOOD + "*/\n",
            "locals { docs = <<DOC\n" + GOOD + "DOC\n}\n",
            GOOD.replace("resource", "data"),
            GOOD.replace("destination_id =", "other ="),
            GOOD.replace("airbyte_connection", "different_resource"),
            'resource "airbyte_connection" "sales" {',
        ):
            with self.subTest(text=text):
                self.assertEqual(
                    connection_labels({"elt/main.tf": text, "elt/sample.sql": GOOD}), set()
                )
        nested = {"elt/nested/mod.tf": GOOD}
        self.assertEqual(connection_labels(nested, root="elt/nested"), {"sales"})
        self.assertEqual(connection_labels(nested), set())

    def test_match_the_root_of_the_applied_state(self):
        receipt = self.receipt()
        for path in ("elt/docs/example.tf", "elt/.ignored.tf", "elt/lib/not-loaded.tf"):
            files = {"elt/main.tf": "terraform {}", path: GOOD}
            self.assertFalse(replayable_connections(files, receipt, self.registered))
        receipt["terraform_root"] = "elt/nested"
        self.assertFalse(replayable_connections(self.files, receipt, self.registered))
        self.assertEqual(
            replayable_connections({"elt/nested/mod.tf": GOOD}, receipt, self.registered),
            sorted(self.registered),
        )

    def test_nested_indexed_modules_must_be_called_by_their_actual_names(self):
        self.resource["module"] = 'module.inputs["redacted.test"].module.links[0]'
        receipt = self.receipt()
        self.assertNotIn("redacted", json.dumps(receipt))
        files = {
            "elt/main.tf": 'module "inputs" { source = "./modules/sources" }',
            "elt/modules/sources/main.tf": 'module "links" { source = "../shared" }',
            "elt/modules/shared/connections.tf": GOOD,
        }
        self.assertEqual(
            replayable_connections(files, receipt, self.registered), sorted(self.registered)
        )
        for replacement in (
            'module "other" { source = "./modules/sources" }',
            'module "inputs" { source = "./" }',
            'module "inputs" { source = "../outside" }',
            '# module "inputs" { source = "./modules/sources" }',
            GOOD,
        ):
            files["elt/main.tf"] = replacement
            self.assertFalse(replayable_connections(files, receipt, self.registered))

    def test_wrong_label_and_starter_only_do_not_open_an_airbyte_destination(self):
        storage = self.root / "elt-duckdb-work"
        storage.mkdir()
        runtime = {"local_root": str(self.root), "workspace_id": str(uuid4())}
        receipt = dict(self.receipt(), storage=str(storage))
        client = Mock()
        client.list_connections.return_value = list(self.registered.values())
        for files in (
            {"elt/main.tf": "terraform {}"},
            {"elt/other.tf": GOOD.replace("sales", "x")},
        ):
            request = {"files": files, "runtime": receipt}
            _, _, matched = registered_submission(request, runtime, client, "main")
            self.assertFalse(matched)
        self.assertFalse(replayable_connections(self.files, receipt, {}))
        self.assertFalse(
            replayable_connections(
                self.files, {"connection_ids": list(self.registered)}, self.registered
            )
        )
        client.request.assert_not_called()
