"""Archive-to-HTTP and archive-to-import regression tests without model or service access."""

import json
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import pandas as pd
from elt_taskgen.runtime import source_server
from elt_taskgen.runtime.source_environment import mongo_import_documents

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "runtime"), *sys.path]):
    from elt_bench_sources import discard_imports, stage_rest, write_records


def original_import_bytes(data):
    rows = pd.read_csv(BytesIO(data)).replace({np.nan: None}).to_dict("records")
    return "".join(
        json.dumps(
            {key: value for key, value in row.items() if value is not None},
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        + "\n"
        for row in rows
    ).encode()


class BenchmarkFixtureTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.cache = self.root / "cache"

    def test_only_single_use_benchmark_inputs_are_released(self):
        seed = self.root / "seed"
        disposable = [
            "postgres.sh",
            "data/pg/rows.csv",
            "rendered/mongodb/data.jsonl",
            "rendered/s3/x/part-1",
        ]
        retained = ["rendered/rest/t/index.json", "rendered/files/z.parquet", "other.txt"]
        for name in disposable + retained:
            path = seed / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"unchanged")
        discard_imports(seed)
        discard_imports(seed)
        for name in disposable:
            self.assertFalse((seed / name).exists())
        for name in retained:
            self.assertEqual((seed / name).read_bytes(), b"unchanged")

    def test_do_not_follow_a_replaced_rendered_directory(self):
        seed = self.root / "seed"
        seed.mkdir()
        (self.root / "s3").mkdir()
        (seed / "rendered").symlink_to(self.root, target_is_directory=True)
        with self.assertRaises(ValueError):
            discard_imports(seed)
        self.assertTrue((self.root / "s3").is_dir())

    def test_record_bytes_match_whole_file_inference(self):
        for data in (
            b"z,identifier\n1,9007199254740993\n-1,2\n0,3\n-5,4\n",
            b"z,identifier,optional\n1.01,9007199254740993,2\n5.5,2,4\n1,3,\n",
            'col name,slash,label\n"tab, comma",/,é猫\n"line\nbreak",NA,false\n'.encode(),
            b"id,price\n",
        ):
            with self.subTest(csv=data):
                write_records(BytesIO(data), self.root / "page.json", page_size=2)
                frame = pd.read_csv(BytesIO(data)).replace({np.nan: None})
                rows = frame.to_dict("records")
                pages = source_server._index(self.root)
                for offset in range(0, len(rows) + 1, 2):
                    expected = (
                        json.dumps(
                            rows[offset : offset + 2],
                            separators=(",", ":"),
                            sort_keys=True,
                            default=str,
                        )
                        + "\n"
                    ).encode()
                    _, _, payload = source_server._rest_response(pages, offset, 2, gzip_ok=False)
                    self.assertEqual(b"".join(payload), expected)
        for size in (0, -1, 0.5, True):
            with self.assertRaises(ValueError):
                write_records(BytesIO(b"n\n1\n"), self.root / "page.json", page_size=size)

    def test_rest_pages_are_independent_of_reader_boundaries_and_late_type_changes(self):
        for data in (
            b"id,value\n1,-0\n2,\n3,1.5\n4,2\n",
            b"id,value\n1,-9223372036854775808\n2,\n3,1.5\n4,2\n",
            b"id,value\n1,9223372036854775807\n2,\n3,1.5\n4,2\n",
            b"id,value\n1,001\n2,002\n3,003\n4,004\n5,text\n6,006\n7,007\n",
            b"id,value\n1,1\n2,2\n3,3\n4,4\n5,\n6,6\n7,7\n",
            b"id,v\n1,1.0\n2,-0.0\n3,1e-05\n4,1.001\n5,5e-324\n6,1e19\n7,\n",
            b"id,count\n-9223372036854775808,999999999\n9223372036854775807,\n",
            (
                'id,value,flag\n1,"\\/,/é😀",true\n2,"tab\t""\\\x7f",false\n'
                '3,"embedded\nnewline",true\n4,NA,true\n5,雪,false\n6,//,true\n'
            ).encode(),
            ("id,label\n" + "".join(f"{i},word_{i}\n" for i in range(19))).encode(),
        ):
            rows = pd.read_csv(BytesIO(data)).replace({np.nan: None}).to_dict("records")
            for chunk, size in ((2, 3), (3, 2), (2, 7), (2, 2), (4, 1)):
                with self.subTest(data=data, chunk=chunk, size=size):
                    with patch("elt_bench_sources._READ_ROWS", chunk):
                        write_records(BytesIO(data), self.root / "page.json", page_size=size)
                    pages = source_server._index(self.root)
                    self.assertEqual([p.start for p in pages], list(range(0, len(rows), size)))
                    for page in pages:
                        expected = json.dumps(
                            rows[page.start : page.start + size],
                            sort_keys=True,
                            separators=(",", ":"),
                        )
                        self.assertEqual(page.body(), (expected + "\n").encode())

    def test_mongo_import_receives_original_staged_bytes(self):
        file = self.root / "records.jsonl"
        data = "z,loyalty,a,missing\né,12,3,\nfoo,,2,\n".encode()
        write_records(BytesIO(data), file, for_mongo=True, stringify_loyalty=True, page_size=1)
        expected = '{"a":3,"loyalty":"12.0","z":"é"}\n{"a":2,"z":"foo"}\n'
        self.assertEqual(file.read_bytes(), expected.encode())
        self.assertEqual(mongo_import_documents(file.read_text()), expected)

    def test_mongo_restarts_when_a_later_chunk_changes_type(self):
        for data in (
            b"id,measure\n1,2\n2,3\n3,\n4,5\n",
            b"id,code\n1,0001\n2,0002\n3,text\n4,004\n",
            b"id,code\n1,AA\n2,BB\n3,001\n4,002\n",
            b"id,code\n1,\n2,\n3,AA\n4,BB\n",
            b"id,measure\n1,2\n2,3\n3,4\n4,5\n",
            b"id,measure\n",
        ):
            with self.subTest(data=data):
                file = self.root / "rows.jsonl"
                with patch("elt_bench_sources._READ_ROWS", 2):
                    write_records(BytesIO(data), file, for_mongo=True, page_size=1)
                self.assertEqual(file.read_bytes(), original_import_bytes(data))

    def test_equal_float_dtypes_can_mask_integer_conversion(self):
        # The first two rows promote integers to floats via a missing value.
        # The second pair requires a float parser even without missing data.
        for value in (b"-0", b'"-000"', b"-9223372036854775808", b"9223372036854775807"):
            data = b"id,n\n1," + value + b"\n2,\n3,1.5\n4,2\n"
            with self.subTest(value=value), patch("elt_bench_sources._READ_ROWS", 2):
                target = self.root / "numeric.jsonl"
                write_records(BytesIO(data), target, for_mongo=True)
                self.assertEqual(target.read_bytes(), original_import_bytes(data))

    def test_numeric_token_check_across_reads_and_at_eof(self):
        from elt_bench_sources import _has_sentinel

        class SmallReads(BytesIO):
            def read(self, size=-1):
                return super().read(3)

        for token in (b"-0", b'"-00"', b"-9223372036854775808", b"-0009223372036854775808"):
            self.assertTrue(_has_sentinel(SmallReads(b"id,n\n100," + token)))
        self.assertFalse(_has_sentinel(SmallReads(b"id,date,note,value\n1,2025-01-08,x-0,-0.25")))

    def test_mongo_unseekable_input_keeps_whole_file_inference(self):
        class Pipe(BytesIO):
            def seekable(self):
                return False

            def seek(self, *args):
                raise AssertionError("should not rewind a pipe")

        output = self.root / "rows.jsonl"
        write_records(Pipe(b"id,value\n1,1\n2,\n"), output, for_mongo=True)
        self.assertEqual(output.read_text(), '{"id":1,"value":1.0}\n{"id":2}\n')

    def test_mongo_retries_only_numeric_columns_with_late_nulls(self):
        data = (
            b"zip,reached,label,id\n"
            b"12,1,one,9007199254740993\n13,,two,2\n"
            b"14,2,three,3\n15,3,four,4\n"
            b",4,five,5\n17,-0.0,six,6\n"
        )
        target = self.root / "numeric.jsonl"
        with (
            patch("elt_bench_sources._READ_ROWS", 2),
            patch.object(pd, "read_csv", wraps=pd.read_csv) as parser,
        ):
            write_records(BytesIO(data), target, for_mongo=True)
        calls = [call.kwargs for call in parser.call_args_list]
        self.assertEqual(len(calls), 3)
        self.assertEqual(calls[0], {"chunksize": 2})
        self.assertEqual(calls[1]["usecols"], ["zip", "reached", "id"])
        self.assertGreaterEqual(calls[1]["nrows"], 6)
        self.assertEqual(calls[2], {"chunksize": 2})
        self.assertEqual(target.read_bytes(), original_import_bytes(data))

    def test_mongo_does_not_publish_a_partial_or_invalid_numeric_projection(self):
        target = self.root / "retry.jsonl"
        initial = b"code,label\n001,word\n002,word\n,word\n004,word\n"
        for limit, ending in (
            (4, b"005,word\n006,word\n"),
            (100, b"text,word\n006,word\n"),
            (100, b"005,0007\n006,0008\n"),
        ):
            data = initial + ending
            with (
                self.subTest(limit=limit, ending=ending),
                patch("elt_bench_sources._READ_ROWS", 2),
                patch("elt_bench_sources._PROJECTION_CELLS", limit),
                patch.object(pd, "read_csv", wraps=pd.read_csv) as parser,
            ):
                write_records(BytesIO(data), target, for_mongo=True)
                self.assertEqual(parser.call_args_list[-1].kwargs, {})
                self.assertEqual(target.read_bytes(), original_import_bytes(data))

    def stage(self, target, data=b"id\n2\n3\n", size=1):
        buffer = BytesIO()
        with ZipFile(buffer, "w") as archive:
            archive.writestr("source.csv", data)
        with ZipFile(buffer) as archive:
            stage_rest(archive, "source.csv", self.root / target, size, self.cache)
        return source_server.read_rest_records(self.root / target)

    def test_mongo_preserves_escapes_missing_fields_and_float_spellings(self):
        csv = (
            'id,n,label,note\n9007199254740993,0.00001,雪,"},{""☺"\n'
            "2,0.0,,\n3,-0.0,abc,\n4,1e+19,control\x7f,\n"
        ).encode()
        file = self.root / "rows.jsonl"
        for size in (1, 2, 4):
            write_records(BytesIO(csv), file, for_mongo=True, page_size=size)
            self.assertEqual(file.read_bytes(), original_import_bytes(csv))

    def test_cache_hit_integrity_and_invalidation(self):
        original = self.stage("first")
        self.assertEqual(original, [{"id": 2}, {"id": 3}])
        with patch.object(pd, "read_csv", side_effect=AssertionError("reparsed a cached CSV")):
            self.assertEqual(self.stage("second"), original)
        (archive,) = self.cache.glob("*.zip")
        self.assertEqual(archive.stat().st_mode & 0o777, 0o600)
        archive.write_bytes(b"damaged")
        self.assertEqual(self.stage("repaired"), original)
        self.assertEqual(self.stage("new", b"id\n3\n2\n"), list(reversed(original)))
        self.assertEqual(self.stage("size", size=2), original)
        self.assertEqual(len(source_server._index(self.root / "size")), 1)
        self.assertEqual(len(list(self.cache.glob("*.zip"))), 3)

    def test_cache_publication_is_safe_across_parallel_attempts(self):
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(self.stage, ["a", "b", "c", "d"]))
        self.assertTrue(all(result == results[0] for result in results))
        self.assertEqual(len(list(self.cache.iterdir())), 1)
        self.assertEqual(self.stage("e"), results[0])

    def test_cache_with_valid_zip_crc_but_invalid_metadata_is_rebuilt(self):
        expected = self.stage("first")
        (archive,) = self.cache.glob("*.zip")
        for field, changed in (("row_count", 100), ("format", "unknown"), ("pages", [])):
            with self.subTest(field=field):
                with ZipFile(archive) as stored:
                    members = {name: stored.read(name) for name in stored.namelist()}
                    comment = stored.comment
                index = json.loads(members["index.json"])
                index[field] = changed
                members["index.json"] = json.dumps(index).encode()
                with ZipFile(archive, "w") as corrupt:
                    corrupt.comment = comment
                    for name, body in members.items():
                        corrupt.writestr(name, body)
                self.assertEqual(self.stage(field), expected)
