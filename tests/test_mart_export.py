"""Exercise the standalone DuckDB sandbox script on throwaway local databases."""

import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import duckdb
from elt_environment.elt_bench_grader import EXPORT_MARTS


class MartExportTests(unittest.TestCase):
    def export(self, queries):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        database = root / "warehouse.duckdb"
        with duckdb.connect(str(database)):
            pass
        script = EXPORT_MARTS.replace("'/duckdb/warehouse.duckdb'", repr(str(database)))
        script = script.replace("'/results/.spill'", repr(str(root / ".spill")))
        script = script.replace("'/results'", repr(str(root)))
        errors = StringIO()
        with patch.object(sys, "argv", ["-c", json.dumps(queries)]), redirect_stderr(errors):
            exec(script, {})
        self.assertEqual(list(root.glob("*.pending")), [])
        return root, errors.getvalue()

    def test_exact_whole_frame_bytes_including_headers_nulls_and_dates(self):
        queries = [
            "SELECT 1::BIGINT AS id WHERE false",
            """SELECT '🧭, "quoted"' || chr(10) || i::VARCHAR AS s,
                i=1 AS special, 18446744073709551615::UBIGINT AS n,
                CASE WHEN i != 32768 THEN i + 9007199254740993 END AS nullable,
                CASE WHEN i=1 THEN '-0.0'::DOUBLE WHEN i=2 THEN 'NaN'::DOUBLE
                  WHEN i=4 THEN 'inf'::DOUBLE ELSE i::DOUBLE * 0.3 END AS magnitude
                FROM range(65539) AS t(i)""",
            "SELECT 1 AS a, 2 AS a, 3 AS a_1",
            """SELECT TIMESTAMP '2026-02-01' + i * INTERVAL '1 day'
                  + (i = 33000)::INT * INTERVAL '1 second' AS later
                FROM range(33001) AS t(i)""",
            "SELECT NULL::DECIMAL(38, 9), 'x'::BLOB, 1.2::FLOAT, [1,2] AS nested",
        ]
        root, errors = self.export(queries)
        self.assertEqual(errors, "")
        with duckdb.connect(config={"threads": "1"}) as db:
            for i, query in enumerate(queries):
                with self.subTest(case=i):
                    expected = db.execute(query).fetchdf().to_csv(index=False).encode()
                    self.assertEqual((root / f"{i}.csv").read_bytes(), expected)

    def test_late_failure_does_not_publish_a_partial_mart_or_abort_the_next(self):
        queries = [
            "SELECT * FROM missing",
            "SELECT missing_column FROM range(5)",
            "SELECT (CASE WHEN i=66302 THEN 'bad' ELSE '7' END)::BIGINT AS n "
            "FROM range(100000) t(i)",
            "SELECT 9 AS id",
        ]
        root, errors = self.export(queries)
        self.assertEqual(
            errors.splitlines(),
            [
                "Mart 0 could not be read: CatalogException",
                "Mart 1 could not be read: BinderException",
                "Mart 2 could not be read: ConversionException",
            ],
        )
        self.assertEqual([path.name for path in root.glob("*.csv")], ["3.csv"])
        self.assertEqual((root / "3.csv").read_bytes(), b"id\n9\n")
