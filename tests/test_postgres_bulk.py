"""Large PostgreSQL fixture loading, including the native command on request."""

import gzip
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
with patch.object(sys, "path", [str(ROOT / "runtime"), *sys.path]):
    import elt_bench_postgres as loads

SCRIPT = r"""DB_PASSWORD=testelt
DB_USER=postgres
DB_NAME="postgres"
HOST=localhost
DB_PORT=5432
TABLE_NAME="items"
PGPASSWORD=$DB_PASSWORD psql -h $HOST -U $DB_USER -p $DB_PORT -d $DB_NAME -c "
CREATE TABLE $TABLE_NAME (i integer PRIMARY KEY, label text);
"
PGPASSWORD=$DB_PASSWORD psql -h $HOST -U $DB_USER -p $DB_PORT -d $DB_NAME -c "\COPY $TABLE_NAME FROM '$1/data/$DB_NAME/$TABLE_NAME.csv' DELIMITER ',' CSV HEADER;"
"""
MEMBER = "data/task/items.csv"
ROWS = 'i,label\r\n1,"a\nb"\r\n2,α\r\n'.encode()


@unittest.skipUnless(hasattr(os, "pread"), "uses positioned reads")
class BulkTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.seed = self.root / "seed"
        self.seed.mkdir()
        self.path = self.seed / "data/postgres/items.csv.gz"

    def prepare(
        self,
        script=SCRIPT,
        *,
        rows=ROWS,
        minimum=0,
        database="postgres",
        compression=ZIP_DEFLATED,
        memory=False,
    ):
        target = io.BytesIO() if memory else self.root / "data.zip"
        with ZipFile(target, "w", compression=compression) as archive:
            archive.writestr("first", "unrelated")
            with archive.open(MEMBER, "w", force_zip64=True) as record:
                record.write(rows)
            archive.writestr("last", "also unrelated")
        with ZipFile(target) as archive, patch.object(loads, "_MIN_BYTES", minimum):
            result = loads.prepare_postgres(script, database, archive, [MEMBER], self.seed)
            self.assertEqual(archive.read("last"), b"also unrelated")
            self.assertEqual(archive.read(MEMBER), rows)
            return result

    def test_payload_is_exact_and_key_is_recreated_from_postgres_metadata(self):
        rows = os.urandom(2 * 1024 * 1024)
        script, members = self.prepare(rows=rows)
        self.assertEqual(members, {MEMBER})
        self.assertEqual(gzip.decompress(self.path.read_bytes()), rows)
        self.assertIn("gzip -dc /original/data/postgres/items.csv.gz", script)
        self.assertIn("-1 -v ON_ERROR_STOP=1", script)
        self.assertIn("pg_get_constraintdef", script)
        self.assertLess(script.index("DROP CONSTRAINT"), script.index("FROM PROGRAM"))
        self.assertLess(script.index("FROM PROGRAM"), script.index("ADD CONSTRAINT"))

    def test_plain_fallback(self):
        for kwargs in (
            dict(memory=True),
            dict(compression=ZIP_STORED),
            dict(minimum=len(ROWS) + 1),
            dict(database="a-b"),
            dict(database="db/../other"),
        ):
            with self.subTest(options=kwargs):
                self.assertEqual(self.prepare(**kwargs), (SCRIPT, set()))
        self.assertFalse(self.path.exists())

    def test_do_not_rewrite_unknown_commands_or_ambiguous_names(self):
        for code in (
            SCRIPT.replace("CSV HEADER", "CSV"),
            SCRIPT.replace('"items"', '"items;echo"'),
            SCRIPT.replace("$TABLE_NAME.csv", "other.csv"),
            SCRIPT + 'cat "$1/data/$DB_NAME/items.csv"\n',
            SCRIPT + 'TABLE_NAME="items"\n',
        ):
            self.assertEqual(self.prepare(code), (code, set()))
        self.assertFalse(self.path.exists())

    def test_leave_nonstandard_keys_in_place(self):
        for sql in ("", "CONSTRAINT items_pk PRIMARY KEY", "PRIMARY KEY DEFERRABLE", "UNIQUE"):
            code, members = self.prepare(SCRIPT.replace("PRIMARY KEY", sql))
            self.assertEqual(members, {MEMBER})
            self.assertNotIn("DROP CONSTRAINT", code)
            self.assertEqual(gzip.decompress(self.path.read_bytes()), ROWS)
            self.path.unlink()

    @unittest.skipUnless(os.getenv("ELT_TEST_POSTGRES_BULK") == "1", "requires local Docker image")
    def test_complete_copy_and_rollback_on_corruption_or_duplicate_key(self):
        with patch.object(sys, "path", [str(ROOT / "benchmarks"), *sys.path]):
            from seed_services import service
        with service("postgres", self.seed, original_mount=True) as execute:
            for keyed, bad in [
                (True, None),
                (True, "duplicate"),
                (True, "crc"),
                (False, None),
                (False, "crc"),
            ]:
                with self.subTest(keyed=keyed, bad=bad):
                    script = SCRIPT if keyed else SCRIPT.replace("PRIMARY KEY", "")
                    rows = ROWS.replace(b"2,", b"1,") if bad == "duplicate" else ROWS
                    code, _ = self.prepare(script, rows=rows)
                    (self.seed / "postgres.sh").write_text(code)
                    if bad == "crc":
                        data = bytearray(self.path.read_bytes())
                        data[-8] ^= 1
                        self.path.write_bytes(data)
                    command = ("bash", "-e", "/original/postgres.sh", "/original")
                    if bad:
                        with self.assertRaises(RuntimeError):
                            execute(*command)
                    else:
                        execute(*command)
                    psql = ("psql", "-U", "postgres", "-At", "-c")
                    state = execute(
                        *psql,
                        "select count(*),(select count(*) from pg_constraint "
                        "where conrelid='items'::regclass and contype='p') from items;",
                    )
                    self.assertEqual(state.strip(), f"{0 if bad else 2}|{int(keyed)}".encode())
                    execute(*psql, "DROP TABLE items")
                    self.path.unlink()
