"""Preserve DuckDB project files after root-owned atomic replacements."""

from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

from elt_environment import runner


class SubmissionReadTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.workspace = Path(scratch.name).resolve()
        self.path = self.workspace / "elt" / "main.tf"
        self.path.parent.mkdir()
        self.path.write_bytes(b"one\r\ntwo\r")
        self.image = "local-solver:tag"

    def collect(self):
        return runner.collect_artifact(self.workspace, reader_image=self.image)

    def denied(self):
        # Simulate a root-owned file without running the test suite as root.
        stat = self.path.lstat()
        current = Mock(wraps=stat)
        for field in ("st_mode", "st_nlink", "st_size", "st_ino", "st_dev", "st_ctime_ns"):
            setattr(current, field, getattr(stat, field))
        current.st_uid = 0
        original = Path.lstat
        denied = patch.object(Path, "read_text", side_effect=PermissionError)
        metadata = patch.object(Path, "lstat", lambda p: current if p == self.path else original(p))
        for p in (denied, metadata):
            p.start()
            self.addCleanup(p.stop)
        return current

    @patch("elt_environment.runner.subprocess.run")
    def test_ordinary_read_never_starts_docker(self, run):
        self.assertEqual(self.collect(), {"elt/main.tf": "one\ntwo\n"})
        run.assert_not_called()

    @patch("elt_environment.runner.subprocess.run")
    def test_only_read_validated_file_with_no_permissions_change(self, run):
        run.return_value.stdout = self.path.read_bytes()
        self.denied()
        self.assertEqual(self.collect(), {"elt/main.tf": "one\ntwo\n"})
        run.assert_called_once()
        args = run.call_args.args[0]
        self.assertEqual(args[-3:], ["/bin/cat", self.image, "/artifact"])
        self.assertEqual(args.count("--mount"), 1)
        self.assertIn(f"type=bind,src={self.path},dst=/artifact,readonly", args)
        for option in ("--read-only", "--network=none", "--cap-drop=ALL", "--pull=never"):
            self.assertIn(option, args)
        self.assertTrue(run.call_args.kwargs["check"])
        self.assertEqual(run.call_args.kwargs["timeout"], 30)

    @patch("elt_environment.runner.subprocess.run")
    def test_untrusted_file_or_absent_image_fails_closed(self, run):
        info = self.denied()
        with self.assertRaises(PermissionError):
            runner.collect_artifact(self.workspace)
        with self.assertRaises(PermissionError):
            runner.submission_artifact(self.workspace, {}, swe=False, duckdb=False, reader_image=self.image)
        info.st_uid = 1000
        with self.assertRaises(PermissionError):
            self.collect()
        info.st_uid = 0
        info.st_nlink = 2
        with self.assertRaises(PermissionError):
            self.collect()
        info.st_nlink = 1
        info.st_size = runner.MAX_PROJECT_BYTES + 1
        with self.assertRaises(runner.SubmissionViolation):
            self.collect()
        run.assert_not_called()

    @patch("elt_environment.runner.subprocess.run")
    def test_excluded_files_are_never_copied(self, run):
        self.path.rename(self.path.with_name("profiles.yml"))
        self.assertEqual(self.collect(), {})
        self.path.symlink_to("profiles.yml")
        with self.assertRaises(runner.SubmissionViolation):
            self.collect()
        run.assert_not_called()

    @patch("elt_environment.runner.subprocess.run")
    def test_failed_or_short_read_cannot_be_scored(self, run):
        self.denied()
        run.return_value.stdout = b"short"
        with self.assertRaisesRegex(runner.AgentFault, "artifact_changed_during_read"):
            self.collect()
        run.side_effect = subprocess.TimeoutExpired("docker", 30)
        with self.assertRaisesRegex(runner.AgentFault, "artifact_read_failed"):
            self.collect()

    @patch("elt_environment.runner.subprocess.run")
    def test_recovered_content_still_checked(self, run):
        baseline = runner.public_snapshot(self.workspace, protect_provider=True)
        self.denied()
        run.return_value.stdout = b"X" * self.path.stat().st_size
        with self.assertRaisesRegex(runner.SubmissionViolation, "declaration changed"):
            runner.submission_artifact(self.workspace, baseline, swe=False, duckdb=True, reader_image=self.image)
        run.return_value.stdout = b"\xff" * self.path.stat().st_size
        with self.assertRaisesRegex(runner.SubmissionViolation, "UTF-8"):
            self.collect()
