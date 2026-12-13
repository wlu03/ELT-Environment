"""Parity is a prerequisite for reporting speedups."""

import json
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

with patch.object(
    sys, "path", [str(Path(__file__).resolve().parents[1] / "benchmarks"), *sys.path]
):
    import compare
    import verify as verify_benchmarks


class ServiceGuardTests(unittest.TestCase):
    def test_postgres_guard_covers_restore_cpu_elapsed_and_peak(self):
        saved = dict(
            tables=1,
            compressed=1,
            bulk=dict(
                stage_s=1,
                stage_cpu_s=1,
                wall_s=10,
                container_peak_bytes=100,
                container_cpu_s=9,
                docker_client_cpu_s=1,
            ),
        )
        args = SimpleNamespace(services=True, max_time_ratio=2, max_memory_ratio=1.5)
        for field, value in (
            ("stage_s", -1),
            ("wall_s", 22),
            ("container_cpu_s", 21),
            ("docker_client_cpu_s", 13),
            ("container_peak_bytes", 151),
        ):
            with self.subTest(field=field):
                actual = deepcopy(saved)
                actual["bulk"][field] = value
                with (
                    patch.object(verify_benchmarks, "reference", return_value=saved),
                    patch.object(
                        verify_benchmarks,
                        "run",
                        return_value=SimpleNamespace(stdout=json.dumps(actual)),
                    ) as run,
                    self.assertRaisesRegex(ValueError, "PostgreSQL"),
                ):
                    verify_benchmarks.verify_postgres(args)
                self.assertIn("--docker", run.call_args.args)
                self.assertIn("--reference", run.call_args.args)

    def test_cache_warm_cpu_regression_is_detected_independently_of_elapsed_time(self):
        saved = {name: dict(wall_s=10, cpu_s=8) for name in ("direct", "cold", "warm")}
        actual = deepcopy(saved)
        actual["warm"]["cpu_s"] = 17
        reply = SimpleNamespace(stdout=json.dumps(actual))
        with (
            patch.object(verify_benchmarks, "reference", return_value=saved),
            patch.object(verify_benchmarks, "run", return_value=reply) as run,
            self.assertRaisesRegex(ValueError, "warm cpu_s"),
        ):
            verify_benchmarks.verify_mongo_cache(2)
        self.assertIn("--reference", run.call_args.args)

    def test_binary_stage_and_database_have_separate_time_and_memory_limits(self):
        saved = dict(
            documents=12,
            bson=dict(
                stage_s=1,
                stage_cpu_s=1,
                peak_rss_bytes=100,
                wall_s=5,
                container_cpu_s=8,
                staged_bytes=100,
            ),
        )
        args = SimpleNamespace(services=True, max_time_ratio=2, max_memory_ratio=1.5)
        for field in ("stage_s", "stage_cpu_s", "wall_s", "container_cpu_s", "peak_rss_bytes"):
            with self.subTest(field=field):
                actual = deepcopy(saved)
                actual["bson"][field] *= 1.51 if field == "peak_rss_bytes" else 2.1
                reply = SimpleNamespace(stdout=json.dumps(actual))
                with (
                    patch.object(verify_benchmarks, "reference", return_value=saved),
                    patch.object(verify_benchmarks, "run", return_value=reply) as run,
                    self.assertRaisesRegex(ValueError, "BSON"),
                ):
                    verify_benchmarks.verify_binary(args)
                self.assertIn("--docker", run.call_args.args)
                self.assertIn("--reference", run.call_args.args)

    def test_invalid_or_regressed_measurement_is_rejected(self):
        check = verify_benchmarks.check_measurement
        check("peak", 150, 100, 1.5)
        check("peak", 200, 100, None)
        for value in (0, -1, float("nan"), float("inf"), 151):
            with self.subTest(value=value), self.assertRaises(ValueError):
                check("peak", value, 100, 1.5)

    def test_generated_docker_compares_output_digest_and_command_count(self):
        args = SimpleNamespace(generated_docker=True, max_time_ratio=2, max_memory_ratio=1.5)
        saved = verify_benchmarks.reference("generated-localstack")
        for changed in (
            {"sha256": "0" * 64},
            {"after_commands": saved["after_commands"] + 1},
            {"after_s": saved["after_s"] * 3},
        ):
            reply = SimpleNamespace(stdout=json.dumps({**saved, **changed}))
            with patch.object(verify_benchmarks, "run", return_value=reply) as run:
                with self.assertRaises(ValueError):
                    verify_benchmarks.verify_generated(args)
                run.assert_called_once()
                self.assertIn("--docker", run.call_args.args)

    def test_container_memory_limit_is_independent_of_clock(self):
        reference = dict(
            tasks=1,
            sha256="a" * 64,
            after=dict(wall_s=4, container_cpu_s=3, container_peak_bytes=100),
        )
        actual = deepcopy(reference)
        actual["after"]["container_peak_bytes"] = 151
        with (
            patch.object(verify_benchmarks, "reference", return_value=reference),
            patch.object(
                verify_benchmarks, "run", return_value=SimpleNamespace(stdout=json.dumps(actual))
            ),
            self.assertRaisesRegex(ValueError, "container_peak_bytes"),
        ):
            verify_benchmarks.verify_services(None, 1.5)


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "cases.jsonl"
        self.stage = dict(wall_s=2, cpu_s=1, peak_rss_bytes=20, staged_bytes=1000)
        self.record = dict(
            stream="demo",
            stage=self.stage,
            request={"encoding": "gzip", "close": False, "page_size": 5},
            replay=dict(
                rows=8,
                requests=2,
                decoded_bytes=500,
                sha256="a" * 64,
                response_body_bytes=100,
                http_wall_s=3,
                cpu_s=2,
                connections=1,
                peak_rss_bytes=30,
            ),
        )

    def load(self, *rows):
        self.path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        return compare.load(self.path)

    def test_sum_wall_and_cpu_but_peak_rss_across_steps_and_streams(self):
        other = deepcopy(self.record)
        other["stream"] = "second"
        other["stage"]["peak_rss_bytes"] = 40
        old = self.load(self.record, other)
        other["replay"].update(http_wall_s=1, response_body_bytes=0)
        report = compare.compare(old, self.load(other, self.record), 2)
        self.assertEqual(report["rows"], 16)
        self.assertEqual(report["metrics"]["peak_rss_bytes"]["before"], 40)
        self.assertEqual(report["metrics"]["cpu_s"]["after"], 6)
        self.assertEqual(report["metrics"]["wall_s"]["factor"], 10 / 8)
        compare.check_limits(report, ["response_body_bytes=0.5", "wall_s=0.8"])
        for limit in ("wall_s=0.7", "missing=1", "wall_s=nan"):
            with self.assertRaises(ValueError):
                compare.check_limits(report, [limit])

    def test_shared_replay_checks_payloads_and_bytes_but_never_claims_a_timing_gain(self):
        original = self.load(self.record)
        reference = compare.compare(original, original)
        fast = self.load({**self.record, "scope": "shared"})
        report = compare.compare_reference(reference, fast)
        self.assertEqual(
            set(report["metrics"]), {"connections", "staged_bytes", "response_body_bytes"}
        )
        compare.check_limits(report, ["connections=1", "staged_bytes=1"])
        with self.assertRaises(ValueError):
            compare.check_limits(report, ["wall_s=2"])
        with self.assertRaises(ValueError):
            compare.compare(original, fast)
        with self.assertRaises(ValueError):
            compare.median_report([report, reference])
        next(iter(fast.values()))["replay"]["sha256"] = "b" * 64
        with self.assertRaises(ValueError):
            compare.compare_reference(reference, fast)

    def test_reject_empty_duplicates_missing_invalid_and_changed_outputs(self):
        with self.assertRaises(ValueError):
            self.load()
        with self.assertRaises(ValueError):
            self.load(self.record, self.record)
        old = self.load(self.record)
        with self.assertRaises(ValueError):
            compare.compare(old, old, 2)
        for key, new in (
            ("stream", "another"),
            ("request", {**self.record["request"], "encoding": "identity"}),
        ):
            with self.assertRaises(ValueError):
                compare.compare(old, self.load({**self.record, key: new}))
        for key, new in (
            ("rows", 7),
            ("requests", 1),
            ("decoded_bytes", 499),
            ("sha256", "b" * 64),
            ("http_wall_s", -2),
            ("cpu_s", float("nan")),
        ):
            changed = deepcopy(self.record)
            changed["replay"][key] = new
            with self.assertRaises(ValueError):
                compare.compare(old, self.load(changed))

    def test_reject_incomplete_matched_replays(self):
        for request in (None, {}, {"page_size": 4, "encoding": "identity", "close": True}):
            records = self.load({**self.record, "request": request})
            with self.assertRaises(ValueError):
                compare.compare(records, records)

    def test_mongo_compares_the_import_stream_and_accounts_for_zero_temp_bytes(self):
        seed = dict(
            sha256="1" * 64,
            import_bytes=111,
            temporary_bytes=111,
            wall_s=1,
            cpu_s=1,
            peak_rss_bytes=5,
        )
        record = dict(stream="demo", stage=self.stage, seed=seed)
        old = self.load(record)
        seed["temporary_bytes"] = 0
        report = compare.compare(old, self.load(record))
        compare.check_limits(report, ["temporary_bytes=0"])
        self.assertEqual(report["metrics"]["temporary_bytes"]["reduction_pct"], 100)
        seed["sha256"] = "2" * 64
        with self.assertRaises(ValueError):
            compare.compare(old, self.load(record))

    def test_saved_reference_reuses_the_verified_result_and_after_timing(self):
        old = self.load(self.record)
        self.record["replay"]["http_wall_s"] = 1
        reference = compare.compare(old, self.load(self.record))
        retest = compare.compare_reference(reference, old)
        self.assertEqual(retest["metrics"]["replay_wall_s"]["before"], 1)
        with self.assertRaises(ValueError):
            compare.check_limits(retest, ["replay_wall_s=1.5"])
        self.record["replay"]["sha256"] = "b" * 64
        with self.assertRaisesRegex(ValueError, "verified_sha256"):
            compare.compare_reference(reference, self.load(self.record))

    def test_every_mart_scenario_and_diagnostic_must_match(self):
        one = dict(
            table="mart",
            rows=2,
            wall_s=1,
            cpu_s=0.5,
            peak_rss_bytes=2,
            compare_s=0.1,
            read_s=0.6,
            result={"match": False, "missed": ["b"]},
            scenario="short",
        )
        two = {**one, "scenario": "mutated"}
        old = self.load(one, two)
        self.assertEqual(compare.compare(old, old)["rows"], 2)
        with self.assertRaises(ValueError):
            compare.compare(old, self.load(one))
        two["result"] = {"match": False, "missed": ["c"]}
        with self.assertRaises(ValueError):
            compare.compare(old, self.load(one, two))

    def test_export_inputs_must_match_even_if_both_comparisons_fail(self):
        record = dict(
            table="t",
            rows=7,
            scenario="export",
            result={"match": False},
            wall_s=1,
            cpu_s=1,
            peak_rss_bytes=16,
            read_s=0.4,
            compare_s=0.6,
            gold_sha256="a" * 64,
            candidate_sha256="b" * 64,
        )
        old = self.load(record)
        self.assertEqual(compare.compare(old, old)["matched"], 0)
        for key in ("gold_sha256", "candidate_sha256"):
            with self.assertRaisesRegex(ValueError, "workload or output changed"):
                compare.compare(old, self.load({**record, key: "c" * 64}))

    def test_repeats_must_agree_and_report_median_of_complete_runs(self):
        old = self.load(self.record)
        reports = []
        for duration in (2, 8, 1):
            self.record["replay"]["http_wall_s"] = duration
            reports.append(compare.compare(old, self.load(self.record)))
        median = compare.median_report(reports)
        self.assertEqual(median["runs"], 3)
        self.assertEqual(median["metrics"]["wall_s"]["after"], 4)
        self.record["stream"] = "other"
        different = self.load(self.record)
        with self.assertRaisesRegex(ValueError, "across repeated runs"):
            compare.median_report([*reports, compare.compare(different, different)])

    def test_population_requires_file_source_and_output_parity(self):
        row = dict(
            task="t",
            population="primary",
            tables=3,
            marts=2,
            rows=50,
            output_rows=7,
            staged_bytes=1000,
            peak_rss_bytes=4000,
        )
        for step in ("generate", "render", "load", "query"):
            row[step + "_wall_s"] = 4
            row[step + "_cpu_s"] = 3
        for key in ("fixtures", "inputs", "outputs"):
            row[key + "_sha256"] = "0" * 64
        old = self.load(row)
        row["load_wall_s"] = 1
        report = compare.compare(old, self.load(row))
        self.assertEqual(report["metrics"]["wall_s"]["after"], 13)
        self.assertEqual(report["metrics"]["load_wall_s"]["factor"], 4)
        for key in ("fixtures", "inputs", "outputs"):
            with self.assertRaises(ValueError):
                compare.compare(old, self.load({**row, key + "_sha256": "f" * 64}))
