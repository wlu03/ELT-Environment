"""The bounded destination specializes only a strict subset of protocol records."""

import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

with patch.object(
    sys, "path", [str(Path(__file__).resolve().parents[1] / "runtime/airbyte-duckdb"), *sys.path]
):
    from local_input import LocalInput


class DestinationInputTests(unittest.TestCase):
    def setUp(self):
        self.row = {
            "stream": "orders",
            "emitted_at": 1300,
            "data": {"id": 2**56 + 3, "values": [None, "雪", {"nested": True}]},
        }
        self.record = {"type": "RECORD", "record": self.row}

    @staticmethod
    def parse(lines):
        for line in lines:
            yield ("cdk", line)

    def test_ordinary_iteration_keeps_the_complete_cdk_parser(self):
        lines = [json.dumps(self.record), '{"type":"STATE"}']
        self.assertEqual(list(LocalInput(lines, self.parse)), list(self.parse(lines)))

    def test_local_projection_preserves_values_and_state_order(self):
        lines = [
            json.dumps(self.record, ensure_ascii=False),
            '{"type":"STATE"}',
            json.dumps({**self.record, "record": {**self.row, "namespace": "public"}}),
        ]
        start, state, end = LocalInput(lines, self.parse).for_write("RECORD")
        self.assertEqual(vars(start.record), self.row)
        self.assertEqual(start.type, "RECORD")
        self.assertEqual(state, ("cdk", lines[1]))
        self.assertEqual(end.record.data, self.row["data"])
        self.assertEqual(end.record.namespace, "public")

    def test_all_other_inputs_are_delegated_verbatim(self):
        odd = [
            None,
            12,
            "RECORD",
            {},
            [],
            {"type": "RECORD", "record": None},
            {**self.record, "log": {}},
            {**self.record, "type": "LOG"},
        ]
        for key, value in (
            ("stream", 2),
            ("namespace", 1),
            ("data", []),
            ("emitted_at", True),
            ("emitted_at", "1300"),
            ("meta", {"changes": []}),
        ):
            odd.append({**self.record, "record": {**self.row, key: value}})
        for key in self.row:
            odd.append({**self.record, "record": {k: v for k, v in self.row.items() if k != key}})
        lines = ["{broken", ""] + [json.dumps(item) for item in odd]
        self.assertEqual(
            list(LocalInput(lines, self.parse).for_write("RECORD")), list(self.parse(lines))
        )

    def test_does_not_read_ahead_of_a_checkpoint(self):
        def input_lines():
            yield '{"type": "STATE"}'
            raise InterruptedError

        messages = LocalInput(input_lines(), self.parse).for_write("RECORD")
        self.assertEqual(next(messages), ("cdk", '{"type": "STATE"}'))
        with self.assertRaises(InterruptedError):
            next(messages)
