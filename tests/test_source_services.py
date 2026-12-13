"""Checks for generated service selection, startup probes and upload batching."""

import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from elt_taskgen.runtime.source_environment import SourceEnvironmentError
from elt_taskgen.runtime.source_images import SOURCE_SERVICE_IMAGES

from elt_environment.source_services import (
    GeneratedSources,
    S3_IMPORT,
    configure_generated,
    configure_mongo,
    mongo_environment,
    supports_start_interval,
    tune_healthchecks,
)


class ServiceTests(unittest.TestCase):
    def test_mongo_workaround_is_limited_to_known_images_and_affected_vm_kernels(self):
        image = SOURCE_SERVICE_IMAGES["elt-mongodb"]
        for kernel, expected in (
            ("6.18.1-linuxkit", False),
            ("6.19.0-linuxkit", True),
            ("7.0.12-linuxkit", True),
            ("7.0.13-linuxkit-extra", True),
            ("7.0.14-linuxkit", False),
            ("7.1.0-linuxkit", False),
            ("7.0.12-generic", False),
            ("", False),
            ("unknown", False),
        ):
            with (
                self.subTest(kernel=kernel),
                patch("elt_environment.source_services._docker_kernel", return_value=kernel),
            ):
                self.assertEqual(bool(mongo_environment(image)), expected)
                self.assertEqual(mongo_environment("mongo:8.2"), {})
                self.assertEqual(mongo_environment("mongo:8.2@sha256:other"), {})

    @patch("elt_environment.source_services._docker_kernel", return_value="7.0.12-linuxkit")
    def test_mongo_settings_stay_local_and_respect_explicit_tuning(self, _kernel):
        image = SOURCE_SERVICE_IMAGES["elt-mongodb"]
        services = {"elt-mongodb": {"image": image}, "unrelated": {"image": image}}
        configure_mongo(services)
        self.assertEqual(
            services["elt-mongodb"]["environment"], {"GLIBC_TUNABLES": "glibc.pthread.rseq=1"}
        )
        self.assertNotIn("environment", services["unrelated"])
        for original in ({"GLIBC_TUNABLES": "custom"}, ["GLIBC_TUNABLES=custom"]):
            services["elt-mongodb"]["environment"] = original.copy()
            configure_mongo(services)
            self.assertEqual(services["elt-mongodb"]["environment"], original)

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.dir = Path(temporary.name).resolve()
        self.root = self.dir / "rendered"
        self.root.mkdir()
        self.manifest = {"database": "fixture", "tables": {}}

    def services(self, *backends, agent=True):
        self.manifest["tables"] = {key: {"backend": key} for key in backends}
        config = dict(
            services={key: {} for key in SOURCE_SERVICE_IMAGES},
            networks={"agent": {}} if agent else {},
        )
        with patch("elt_environment.source_services.supports_start_interval", return_value=False):
            configure_generated(config, self.manifest, self.root)
        return config["services"]

    def test_skip_unused_backends_without_dropping_the_solver_network(self):
        self.assertEqual(
            set(self.services("postgres", "mongodb")), {"elt-postgres", "elt-mongodb", "elt-api"}
        )
        self.assertEqual(
            set(self.services("postgres", "mongodb", agent=False)), {"elt-postgres", "elt-mongodb"}
        )
        self.assertEqual(set(self.services("files", "postgres")), {"elt-files", "elt-postgres"})
        self.assertEqual(set(self.services("files", "rest")), {"elt-api", "elt-files"})
        self.assertEqual(set(self.services("unrecognized")), set(SOURCE_SERVICE_IMAGES))

    def test_health_timing_and_images(self):
        for fast in (True, False):
            services = {
                name: {
                    "image": image,
                    "healthcheck": {
                        "test": ["CMD", "original"],
                        "interval": "3s",
                        "timeout": "5s",
                        "retries": 20,
                    },
                }
                for name, image in SOURCE_SERVICE_IMAGES.items()
            }
            services["elt-localstack"]["image"] = "other"
            with patch(
                "elt_environment.source_services.supports_start_interval", return_value=fast
            ):
                tune_healthchecks(services)
            for name, service in services.items():
                check = service["healthcheck"]
                self.assertEqual(
                    (check["interval"], check["timeout"], check["retries"]), ("3s", "5s", 20)
                )
                self.assertEqual("start_interval" in check, fast and name != "elt-localstack")
            self.assertEqual(services["elt-localstack"]["healthcheck"]["test"], ["CMD", "original"])
            mongo = services["elt-mongodb"]["healthcheck"]["test"][1]
            self.assertIn("rs.initiate", mongo)
            self.assertIn("--readPreference=primary", mongo)
            self.assertIn("timeout", mongo)
            tls = services["elt-files"]["healthcheck"]["test"][-1]
            self.assertIn("-verify_hostname localhost", tls)
            self.assertIn("-verify_return_error", tls)
            self.assertIn("-CAfile /tls/ca.crt", tls)

    def test_compose_capability_cached_and_older_versions_fall_back(self):
        self.addCleanup(supports_start_interval.cache_clear)
        supports_start_interval.cache_clear()
        with patch(
            "elt_environment.source_services.subprocess.run",
            side_effect=subprocess.TimeoutExpired("docker", 5),
        ) as run:
            self.assertFalse(supports_start_interval())
            self.assertFalse(supports_start_interval())
            run.assert_called_once()
        for engine, parsed, expected in [
            ("24.0.0", "", False),
            ("25.0", "{}", False),
            ("29.0", '{"services":{"probe":{"healthcheck":{"start_interval":"1s"}}}}', True),
        ]:
            supports_start_interval.cache_clear()
            with patch(
                "elt_environment.source_services.subprocess.run",
                side_effect=[Mock(stdout=engine), Mock(stdout=parsed)],
            ):
                self.assertEqual(supports_start_interval(), expected)

    def fixture(self):
        for path in ("files/sample.csv", "s3/data/part-20.jsonl", "s3/data/part-01.jsonl"):
            item = self.root / path
            item.parent.mkdir(exist_ok=True, parents=True)
            item.write_text("1\n")
        services = self.services("s3", "files")
        self.assertEqual(
            [m["target"] for m in services["elt-localstack"]["volumes"]],
            ["/bench-input/s3", "/bench-input/files"],
        )
        self.manifest["tables"]["s3"].update(
            bucket="test-bucket", rendered_dir="s3/data", object_key="data.jsonl"
        )
        self.manifest["tables"]["files"].update(rendered_file="files/sample.csv")
        manifest = self.dir / "manifest.json"
        manifest.write_text(json.dumps(self.manifest))
        return GeneratedSources(
            self.dir,
            "demo",
            "primary",
            self.dir,
            self.root,
            manifest,
            self.dir / "compose.yaml",
            "fixture",
            "test",
        )

    def postgres_fixture(self, folder="postgres"):
        env = self.fixture()
        services = self.services("postgres")
        self.assertNotIn("volumes", services["elt-postgres"])
        (self.root / folder).mkdir()
        services = self.services("postgres")
        entries = {}
        for name in ("z", "a"):
            relative = f"{folder}/{name} $HOME.sql"
            (self.root / relative).write_text("SELECT 1;")
            entries[name] = {"backend": "postgres", "rendered_file": relative}
        self.manifest["tables"] = entries
        env.manifest_path.write_text(json.dumps(self.manifest))
        return env, services["elt-postgres"]

    def test_postgres_uses_one_ordered_read_only_batch(self):
        env, service = self.postgres_fixture()
        (mount,) = service["volumes"]
        self.assertTrue(mount["read_only"])
        self.assertEqual(mount["source"], str(self.root / "postgres"))
        self.assertEqual(mount["target"], "/bench-input")
        runner = Mock()
        env.seed(runner)
        runner.run.assert_called_once()
        args = runner.run.call_args.args[0]
        self.assertEqual(
            args[-3:], ("fixture", "/bench-input/a $HOME.sql", "/bench-input/z $HOME.sql")
        )
        self.assertNotIn("$HOME", args[-5])
        self.assertIn("ON_ERROR_STOP=1", args[-5])

    def test_postgres_checks_every_script_before_reset(self):
        env, _ = self.postgres_fixture()
        (self.root / "postgres/z $HOME.sql").unlink()
        runner = Mock()
        with self.assertRaises(SourceEnvironmentError):
            env.seed(runner)
        runner.run.assert_not_called()

    def test_postgres_keeps_legacy_stdin_for_other_layouts(self):
        env, service = self.postgres_fixture("legacy")
        self.assertNotIn("volumes", service)
        runner = Mock()
        env.seed(runner)
        self.assertEqual(len(runner.run.call_args_list), 4)
        self.assertEqual(
            [c.kwargs["stdin_path"].name for c in runner.run.call_args_list[-2:]],
            ["a $HOME.sql", "z $HOME.sql"],
        )

    def test_s3_preserves_every_part_and_compatibility_key(self):
        env = self.fixture()
        runner = Mock()
        env.seed(runner)
        runner.run.assert_called_once()
        args = runner.run.call_args.args[0]
        self.assertEqual(args[-4:-1], ("python", "-c", S3_IMPORT))
        self.assertEqual(
            json.loads(args[-1]),
            [
                ["test-bucket", "data.jsonl", ["s3/data/part-01.jsonl", "s3/data/part-20.jsonl"]],
                ["test-bucket", "sample.csv", "files/sample.csv"],
            ],
        )
        self.assertNotIn(str(self.root), args[-1])

    def test_invalid_object_cannot_reset_a_bucket(self):
        env = self.fixture()
        self.manifest["tables"]["s3"]["object_key"] = "bad/../key"
        env.manifest_path.write_text(json.dumps(self.manifest))
        runner = Mock()
        with self.assertRaises(SourceEnvironmentError):
            env.seed(runner)
        runner.run.assert_not_called()

    def test_legacy_layout_uses_stdin(self):
        env = self.fixture()
        (self.root / "s3").rename(self.root / "other")
        self.manifest["tables"]["s3"]["rendered_dir"] = "other/data"
        env.manifest_path.write_text(json.dumps(self.manifest))
        runner = Mock()
        env.seed(runner)
        self.assertEqual(runner.run.call_count, 3)
        self.assertEqual(runner.run.call_args.args[0][-2:], ("-", "s3://test-bucket/sample.csv"))
        self.assertEqual(runner.run.call_args.kwargs["stdin_path"], self.root / "files/sample.csv")
