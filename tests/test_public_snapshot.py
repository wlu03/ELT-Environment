"""Verify workspace identity without retaining the contents of every local file."""

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from elt_environment.runner import (
    SubmissionViolation,
    _identical_files,
    public_snapshot,
)


class PublicFilesTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_exact_comparison_crosses_blocks_and_detects_same_size_changes(self):
        left, right = self.root / "left", self.root / "right"
        data = bytes(range(256)) * 1024
        left.write_bytes(data)
        self.assertFalse(_identical_files(left, right))
        right.write_bytes(data)
        with patch.object(Path, "read_bytes", side_effect=AssertionError("whole file read")):
            self.assertTrue(_identical_files(left, right))
            for index in (0, 131071, 131072, len(data) - 1):
                right.write_bytes(data[:index] + bytes([data[index] ^ 1]) + data[index + 1 :])
                self.assertFalse(_identical_files(left, right))
        right.write_bytes(data[:-1])
        self.assertFalse(_identical_files(left, right))
        left.write_bytes(b"")
        right.write_bytes(b"")
        self.assertTrue(_identical_files(left, right))

    def test_prune_only_ignored_roots_and_refuse_public_links(self):
        for name in ("elt", "codex", "claude", "openhands", "spider", ".git"):
            folder = self.root / name
            folder.mkdir()
            (folder / "link").symlink_to(self.root)
        (self.root / "aws_credential.json").write_text("not included")
        nested = self.root / "schemas" / "elt"
        nested.mkdir(parents=True)
        data = b"x" * 262147
        public = nested / "public.csv"
        public.write_bytes(data)
        with patch.object(Path, "read_bytes", side_effect=AssertionError("whole file read")):
            self.assertEqual(
                public_snapshot(self.root),
                {str(public.relative_to(self.root)): hashlib.sha256(data).hexdigest()},
            )
        (nested / "bad-link").symlink_to(public)
        with self.assertRaises(SubmissionViolation):
            public_snapshot(self.root)
