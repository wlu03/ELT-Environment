"""Blank optional MongoDB login fields must not create Airbyte secret references."""

import base64
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

runtime = Path(__file__).resolve().parents[1] / "runtime"
# Taskgen and the agent tests use different modules named common. Leave
# other imports cached so native extensions are only initialized once.
agent_common = sys.modules.pop("common", None)
try:
    with patch.object(sys, "path", [str(runtime), *sys.path]):
        from duckdb_evaluation import (
            BasicCredential, DuckDBGateway, ForwardResult, GatewayBridge, PREFIX, mongo_target,
        )
finally:
    if agent_common is None:
        sys.modules.pop("common", None)
    else:
        sys.modules["common"] = agent_common


class MongoGatewayTest(unittest.TestCase):
    def setUp(self):
        self.definition = "mongodb"
        self.endpoint = {"connection_string": "mongodb://test-replica:27017", "database": "example"}
        self.task = {"Airbyte": {"config": {"mongodb_definition_id": self.definition}},
                     "mongodb": {"config": dict(self.endpoint)}}
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.gateway = DuckDBGateway(
            BasicCredential("client", "local-test"), {"username": "gateway", "password": "local-test"},
            "workspace", {"sources": {"mongodb", "other"}, "destinations": set()},
            {"test-replica", "second-replica"}, "main", local_root=Path(root.name),
            mongo_target=mongo_target(self.task),
        )
        self.headers = {"Authorization": "Basic " + base64.b64encode(b"client:local-test").decode()}
        upstream = patch.object(GatewayBridge, "_send", return_value=ForwardResult(200, "OK", (), b"{}"))
        self.send = upstream.start()
        self.addCleanup(upstream.stop)
        self.replica = dict(self.endpoint, username="", password="", schema_enforced=False)
        self.payload = {"workspaceId": "workspace", "definitionId": "mongodb", "name": "source",
                        "configuration": {"database_config": self.replica}}

    def forward(self, method="POST", path="sources"):
        self.send.reset_mock()
        raw = json.dumps(self.payload, indent=2).encode()
        result = self.gateway.forward(method, PREFIX + path, self.headers, raw)
        self.assertEqual(result.status, 200)
        self.send.assert_called_once()
        return raw, self.send.call_args.args[3]

    def test_create_omits_only_the_two_empty_fields(self):
        raw, sent = self.forward()
        expected = json.loads(raw)
        replica = expected["configuration"]["database_config"]
        del replica["username"], replica["password"]
        self.assertEqual(json.loads(sent), expected)
        self.assertEqual(self.gateway.diagnostics["mongodb_empty_login_omitted"], 1)

    def test_update_uses_the_registered_definition(self):
        self.gateway.owned["sources"].add("owned")
        self.gateway.source_definitions["owned"] = self.definition
        del self.payload["definitionId"]
        _, sent = self.forward("PUT", "sources/owned")
        self.assertEqual(json.loads(sent)["configuration"]["database_config"],
                         dict(self.endpoint, schema_enforced=False))
        self.gateway.source_definitions["owned"] = "other"
        self.assertEqual(*self.forward("PUT", "sources/owned"))

    def test_preserves_nonempty_partial_and_mismatched_fields(self):
        for change in ({"username": "user"}, {"password": "value"}, {"username": " "},
                       {"password": None}, {"database": "another"},
                       {"connection_string": "mongodb://second-replica:27017"}):
            with self.subTest(change=change):
                self.payload["configuration"]["database_config"] = dict(self.replica, **change)
                self.assertEqual(*self.forward())
        del self.replica["username"]
        self.payload["configuration"]["database_config"] = self.replica
        self.assertEqual(*self.forward())
        self.assertFalse(self.gateway.diagnostics)

    def test_other_connectors_and_unconfigured_gateways_pass_through(self):
        self.payload["definitionId"] = "other"
        self.assertEqual(*self.forward())
        self.payload["definitionId"] = self.definition
        self.gateway.mongo_target = None
        self.assertEqual(*self.forward())

    def test_out_of_scope_requests_never_reach_the_upstream(self):
        self.replica["connection_string"] = "mongodb://unknown:27017"
        reply = self.gateway.forward("POST", PREFIX + "sources", self.headers, json.dumps(self.payload).encode())
        self.assertEqual(reply.status, 403)
        self.send.assert_not_called()

    def test_only_login_free_fixtures_opt_in(self):
        self.assertIsNone(mongo_target({}))
        for change in ({"username": "user"}, {"password": "value"},
                       {"connection_string": "mongodb://user@test-replica:27017"}):
            self.task["mongodb"]["config"] = dict(self.endpoint, **change)
            self.assertIsNone(mongo_target(self.task))
