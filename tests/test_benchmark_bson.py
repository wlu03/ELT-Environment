"""Regression checks for compressed flat-document imports."""

import gzip
import struct
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from elt_taskgen.runtime.source_environment import SourceEnvironmentError

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "runtime"), *sys.path]):
    from elt_bench_bson import UseJSON, encode_documents
    from elt_bench_imports import import_commands
    from elt_bench_sources import BenchmarkTask, stage_mongo, stage_mongo_member, stage_sources


def document(body):
    return struct.pack("<i", len(body) + 5) + body + b"\0"


class BsonTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name).resolve() / "mongodb"

    def test_int32_boundaries_signed_zero_and_missing_fields(self):
        values = [
            (-(1 << 63), b"\x12", "<q"),
            (-(1 << 31) - 1, b"\x12", "<q"),
            (-(1 << 31), b"\x10", "<i"),
            ((1 << 31) - 1, b"\x10", "<i"),
            (1 << 31, b"\x12", "<q"),
            ((1 << 63) - 1, b"\x12", "<q"),
            (-0.0, b"\x01", "<d"),
            (True, b"\x08", "<?"),
            (False, b"\x08", "<?"),
        ]
        for value, tag, fmt in values:
            with self.subTest(value=value):
                actual = next(encode_documents(("n", "skip"), [(value, None)]))
                self.assertEqual(actual, document(tag + b"n\0" + struct.pack(fmt, value)))
        self.assertEqual(next(encode_documents(("n",), [(None,)])), document(b""))

    def test_utf8_lengths_include_the_terminator_and_embedded_nul(self):
        text = "∑\0😊"
        data = text.encode()
        expected = document(b"\x02" + "é".encode() + b"\0" + struct.pack("<i", 9) + data + b"\0")
        self.assertEqual(next(encode_documents(("é",), [(text,)])), expected)

    def test_irregular_inputs_require_legacy_inference(self):
        for key in ("_id", "name.with.dot", "$date", "", "bad\0key"):
            with self.subTest(key=key), self.assertRaises(UseJSON):
                next(encode_documents((key,), [(0,)]))
        for value in (2**63, -(2**63) - 1, float("inf"), float("nan"), {}, b"raw"):
            with self.subTest(value=value), self.assertRaises(UseJSON):
                next(encode_documents(("n",), [(value,)]))

    def test_loyalty_and_compressed_output_are_deterministic(self):
        data = b"other,loyalty\n1,2\n2,\n"
        path = stage_mongo(BytesIO(data), self.folder, "cards", stringify_loyalty=True)
        self.assertEqual(path.name, "cards.bson.gz")
        expected = document(
            b"\x02loyalty\0\x04\0\0\0" + b"2.0\0" + b"\x10other\0\x01\0\0\0"
        ) + document(b"\x10other\0\x02\0\0\0")
        packed = path.read_bytes()
        self.assertEqual(gzip.decompress(packed), expected)
        stage_mongo(BytesIO(data), self.folder, "cards", stringify_loyalty=True)
        self.assertEqual(path.read_bytes(), packed)

    def cached(self, table, data=b"loyalty\n1\n2\n", **options):
        raw = BytesIO()
        with ZipFile(raw, "w") as archive:
            archive.writestr("table.csv", data)
        with ZipFile(raw) as archive:
            return stage_mongo_member(
                archive,
                "table.csv",
                self.folder,
                table,
                cache=self.folder.parent / "cache",
                **options,
            )

    def test_cache_keys_on_csv_and_conversion_and_bypasses_json(self):
        first = self.cached("first").read_bytes()
        with patch("elt_bench_sources.stage_mongo", side_effect=AssertionError("reparsed CSV")):
            self.assertEqual(self.cached("second").read_bytes(), first)
        self.assertNotEqual(self.cached("third", stringify_loyalty=True).read_bytes(), first)
        self.assertNotEqual(self.cached("fourth", b"loyalty\n2\n1\n").read_bytes(), first)
        self.assertEqual(self.cached("legacy", binary=False).suffix, ".jsonl")
        self.assertEqual(self.cached("irregular", b"_id\n1\n").suffix, ".jsonl")
        self.assertEqual(len(list((self.folder.parent / "cache").iterdir())), 3)
        with self.assertRaises(ValueError):
            self.cached("../outside")

    def test_launcher_defaults_to_binary_with_per_collection_fallback(self):
        root = self.folder.parent
        cfg = dict(
            snowflake={},
            Airbyte={"config": {}},
            mongodb={
                "config": dict(
                    tables=["valid", "empty"], database="bench", connection_string="elt-mongodb"
                )
            },
        )
        task = BenchmarkTask("fixture", root, root, cfg, None)
        raw = BytesIO()
        with ZipFile(raw, "w") as archive:
            archive.writestr("data/fixture/valid.csv", b"n\n1\n")
            archive.writestr("data/fixture/empty.csv", b"n\n")
        with ZipFile(raw) as archive:
            files = {name: name for name in archive.namelist()}
            for mode, options, importer in (
                ("default", {}, "mongorestore"),
                ("cached", {"mongo_cache": root / "cache"}, "mongorestore"),
                ("legacy", {"binary_mongo": False}, "mongoimport"),
            ):
                with self.subTest(mode=mode):
                    seed = root / mode
                    seed.mkdir()
                    _, manifest = stage_sources(
                        task, archive, files, archive, seed, {"elt-mongodb": "db"}, **options
                    )
                    reset, empty, valid = import_commands(seed / "rendered", manifest)
                    self.assertIn("dropDatabase", reset[-1])
                    self.assertIn("createCollection", empty[-1])
                    self.assertEqual(valid[1], importer)

    def test_cache_repairs_damage_even_if_zip_crc_is_valid(self):
        original = self.cached("first").read_bytes()
        (path,) = (self.folder.parent / "cache").iterdir()
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        with ZipFile(path) as archive:
            comment = archive.comment
        path.write_bytes(b"incomplete")
        self.assertEqual(self.cached("second").read_bytes(), original)
        with ZipFile(path, "w") as archive:
            archive.comment = comment
            archive.writestr("collection.bson.gz", b"changed")
        self.assertEqual(self.cached("third").read_bytes(), original)
        with patch("elt_bench_sources.stage_mongo", side_effect=AssertionError("reparsed CSV")):
            self.assertEqual(self.cached("fourth").read_bytes(), original)

    def test_concurrent_writers_publish_one_complete_copy(self):
        with ThreadPoolExecutor(4) as workers:
            paths = list(workers.map(self.cached, ("a", "b", "c", "d")))
        payloads = {path.read_bytes() for path in paths}
        self.assertEqual(len(payloads), 1)
        self.assertIn(self.cached("e").read_bytes(), payloads)
        self.assertEqual(len(list((self.folder.parent / "cache").iterdir())), 1)

    def test_fallback_cleans_up_partial_output_and_rewinds(self):
        for data in (b"a\n", b"_id,a\n5,2\n", b"a\n1\n9223372036854775808\n", b"a\n-inf\n"):
            with self.subTest(csv=data):
                path = stage_mongo(BytesIO(data), self.folder, "demo")
                self.assertEqual(path.name, "demo.jsonl")
                self.assertFalse((self.folder / "demo.bson.gz").exists())
                plain = stage_mongo(BytesIO(data), self.folder, "expected", binary=False)
                self.assertEqual(path.read_bytes(), plain.read_bytes())
        data = BytesIO(b"value\n1\n")
        with patch.object(data, "seekable", return_value=False):
            path = stage_mongo(data, self.folder, "stream")
        self.assertEqual(path.read_bytes(), b'{"value":1}\n')

    def test_restore_is_only_for_a_validated_collection_and_regular_file(self):
        item = stage_mongo(BytesIO(b"n\n12\n"), self.folder, "demo")
        entry = dict(backend="mongodb", rendered_file="mongodb/demo.bson.gz")
        manifest = dict(database="bench", tables={"demo": entry})
        _, command = import_commands(self.folder.parent, manifest)
        self.assertEqual(command[1], "mongorestore")
        self.assertIn("--gzip", command)
        self.assertIn("--stopOnError", command)
        self.assertEqual(command[-1], "/bench-input/demo.bson.gz")
        for bad in ("../demo.bson.gz", "mongodb/other.bson.gz", "mongodb/demo.gz"):
            with self.subTest(path=bad), self.assertRaises(SourceEnvironmentError):
                import_commands(
                    self.folder.parent,
                    dict(database="bench", tables={"demo": {**entry, "rendered_file": bad}}),
                )
        item.write_bytes(b"")
        with self.assertRaises(SourceEnvironmentError):
            import_commands(self.folder.parent, manifest)
        hidden = item.rename(self.folder / "other")
        item.symlink_to(hidden)
        with self.assertRaises(SourceEnvironmentError):
            import_commands(self.folder.parent, manifest)
        with self.assertRaises(ValueError):
            stage_mongo(BytesIO(b"a\n1\n"), self.folder, "../outside")
