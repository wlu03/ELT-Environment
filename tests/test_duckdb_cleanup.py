"""Cleanup failures must never produce a grade or erase an existing result."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock, Mock, patch

from elt_environment.duckdb_grader import fresh_storage
from elt_environment.duckdb_target import cleanup_duckdb_storage
from elt_environment.runner import AgentSession


class StorageCleanup(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.storage = self.root / "elt-duckdb-example"
        self.storage.mkdir()
        (self.storage / "old").write_text("private")
        self.log = "elt_environment.duckdb_target"

    def pending(self):
        (folder,) = self.root.glob(".cleanup-pending-*")
        self.assertEqual(folder.stat().st_mode & 0o777, 0o700)
        return folder / "storage"

    def test_normal_cleanup_removes_only_the_retired_tree(self):
        with fresh_storage(self.storage):
            self.assertEqual(list(self.storage.iterdir()), [])
        self.assertEqual(list(self.root.iterdir()), [self.storage])
        self.storage.rmdir()

    def test_cleanup_never_hides_a_failed_replay(self):
        with patch("shutil.rmtree", side_effect=PermissionError), self.assertLogs(self.log):
            with self.assertRaisesRegex(ValueError, "bad replay"), fresh_storage(self.storage):
                raise ValueError("bad replay")
        self.assertEqual((self.pending() / "previous/old").read_text(), "private")
        self.assertEqual(list(self.storage.iterdir()), [])

    def test_permission_denied_on_isolation_still_fails(self):
        with patch("shutil.rmtree", side_effect=PermissionError), \
                patch.object(Path, "rename", side_effect=PermissionError("blocked")), \
                self.assertRaisesRegex(PermissionError, "blocked"):
            cleanup_duckdb_storage(self.storage)
        self.assertEqual(list(self.root.iterdir()), [self.storage])

    def test_other_io_failures_propagate(self):
        with patch("shutil.rmtree", side_effect=OSError("IO error")), self.assertRaises(OSError):
            cleanup_duckdb_storage(self.storage)

    @unittest.skipIf(os.geteuid() == 0, "root can traverse unreadable test directories")
    def test_real_inaccessible_child_does_not_invalidate_replay(self):
        child = self.storage / "airbyte"
        child.mkdir(mode=0)
        with self.assertLogs(self.log) as logs, fresh_storage(self.storage):
            (self.storage / "new").write_text("replayed")
        held = self.pending()
        (held / "previous/airbyte").chmod(0o700)
        self.assertIn(str(held.parent), logs.output[0])
        self.assertEqual((self.storage / "new").read_text(), "replayed")

    async def test_worker_releases_lock_after_isolating_retired_storage(self):
        session = Mock(stopped=True, root=None, log=None, duckdb_storage=self.storage)
        session.stop_worker = AsyncMock()
        session.bridge.close = AsyncMock()
        lock = session.lock
        with patch("shutil.rmtree", side_effect=PermissionError), self.assertLogs(self.log):
            await AgentSession.close(session)
        self.assertFalse(self.storage.exists())
        self.assertEqual((self.pending() / "old").read_text(), "private")
        self.assertIsNone(session.duckdb_storage)
        lock.close.assert_called_once_with()
