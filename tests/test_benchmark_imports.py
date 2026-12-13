"""Import planning for ELT-Bench's disposable source containers."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from elt_taskgen.runtime.source_environment import SourceEnvironmentError

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "runtime"), *sys.path]):
    from elt_bench_imports import S3_IMPORT, add_import_mounts, import_commands
    from elt_bench_sources import discard_imports


class FixtureImportTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.seed = Path(directory.name).resolve()
        self.root = self.seed / "rendered"
        self.tables = {}
        self.manifest = {"database": "db_name", "tables": self.tables}
        for collection in ("items", "empty"):
            source = f"mongodb/{collection}.jsonl"
            path = self.root / source
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b'{"number":1}\n' if collection == "items" else b"")
            self.tables[collection] = dict(
                backend="mongodb", collection=collection, rendered_file=source
            )
        for table in ("order", "part"):
            source = f"s3/{table}"
            file = f"{table}.csv"
            (self.root / source).mkdir(parents=True)
            (self.root / source / file).write_bytes(b"a,b\n1,2\n")
            self.tables[table] = dict(
                backend="s3",
                rendered_dir=source,
                rendered_parts_glob=file,
                bucket="test-bucket",
                object_key=f"data/{file}",
            )
        self.tables["live"] = {"backend": "rest"}

    def test_batch_s3_and_keep_empty_mongo_collection(self):
        commands = import_commands(self.root, self.manifest)
        self.assertEqual(len(commands), 4)
        drop, empty, collection, objects = commands
        self.assertEqual(drop[-1], 'db.getSiblingDB("db_name").dropDatabase()')
        self.assertEqual(empty[-1], 'db.getSiblingDB("db_name").createCollection("empty")')
        self.assertEqual(
            collection[-4:], ("--collection", "items", "--file", "/bench-input/items.jsonl")
        )
        self.assertEqual(objects[:-1], ("elt-localstack", "python", "-c", S3_IMPORT))
        self.assertEqual(
            json.loads(objects[-1]),
            [
                ["test-bucket", "data/order.csv", "order/order.csv"],
                ["test-bucket", "data/part.csv", "part/part.csv"],
            ],
        )
        self.assertNotIn(str(self.root), str(commands))

    def test_mounts_are_separate_read_only_and_remain_after_release(self):
        services = {"elt-mongodb": {}, "elt-localstack": {}, "elt-files": {}}
        add_import_mounts(services, self.root)
        discard_imports(self.seed)
        for service, folder in [("elt-mongodb", "mongodb"), ("elt-localstack", "s3")]:
            (mount,) = services[service]["volumes"]
            self.assertEqual(mount["target"], "/bench-input")
            self.assertTrue(mount["read_only"])
            self.assertFalse(mount["bind"]["create_host_path"])
            self.assertEqual(Path(mount["source"]), self.root / folder)
            self.assertEqual(list((self.root / folder).iterdir()), [])
        self.assertEqual(services["elt-files"], {})
        with self.assertRaises(SourceEnvironmentError):
            import_commands(self.root, self.manifest)

    def test_reject_unsafe_keys_and_mismatched_inputs_before_seeding(self):
        for table, field, value in (
            ("items", "collection", "different"),
            ("items", "rendered_file", "mongodb/../../outside"),
            ("part", "rendered_dir", "s3/order"),
            ("part", "object_key", "a/../b"),
            ("order", "bucket", "bucket/u"),
            ("order", "rendered_parts_glob", "../../outside"),
            ("order", "rendered_parts_glob", "*.csv"),
        ):
            with (
                self.subTest(field=field, value=value),
                patch.dict(self.tables[table], {field: value}),
            ):
                with self.assertRaises(SourceEnvironmentError):
                    import_commands(self.root, self.manifest)
        with patch.dict(self.manifest, {"database": 'bad();"'}):
            with self.assertRaises(SourceEnvironmentError):
                import_commands(self.root, self.manifest)

    def test_skip_other_services_and_reject_redirected_paths(self):
        self.assertEqual(
            import_commands(self.root, {"database": "db", "tables": {"x": {"backend": "files"}}}),
            [],
        )
        retained = self.root / "rest"
        retained.mkdir()
        (retained / "items.jsonl").write_text("protected")
        (self.root / "mongodb").rename(self.root / "original")
        (self.root / "mongodb").symlink_to(retained, target_is_directory=True)
        with self.assertRaises(SourceEnvironmentError):
            import_commands(self.root, self.manifest)
        with self.assertRaises(SourceEnvironmentError):
            add_import_mounts({"elt-mongodb": {}}, self.root)
        with self.assertRaises(ValueError):
            discard_imports(self.seed)
        self.assertEqual((retained / "items.jsonl").read_text(), "protected")

    def test_reject_symlink_to_another_fixture(self):
        source = self.root / "s3/order/order.csv"
        source.unlink()
        source.symlink_to(self.root / "s3/part/part.csv")
        with self.assertRaises(SourceEnvironmentError):
            import_commands(self.root, self.manifest)
