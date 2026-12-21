"""Exercise optional historical provider compaction in disposable attempt trees."""

import ctypes
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "runtime"), *sys.path]):
    import provider_storage as storage


@unittest.skipUnless(sys.platform == "darwin", "APFS clone and allocation APIs")
class ProviderStorageTests(unittest.TestCase):
    def setUp(self):
        tree = tempfile.TemporaryDirectory()
        self.addCleanup(tree.cleanup)
        self.root = Path(tree.name).resolve()
        self.data = b"abcdefg" * 100000
        self.lib = storage._darwin()
        self.one = self.create("one")
        self.two = self.create("two", namespace=1)

    def create(self, name, data=None, namespace=0):
        attempt = self.root / ("agent-" + name)
        path = attempt / storage.PATHS[namespace]
        path.parent.mkdir(parents=True)
        path.write_bytes(self.data if data is None else data)
        path.chmod(0o755)
        log = attempt / "worker.log"
        log.touch()
        then = time.time_ns() - 2 * storage.DAY * 10**9
        for p in (path, path.parent, attempt / "workspace", log, attempt):
            os.utime(p, ns=(then, then))
        return path

    def snapshot(self, path):
        with path.open("rb") as file:
            return (
                storage._metadata(path.stat()),
                storage._birth(self.lib, file.fileno()),
                storage._provenance(self.lib, file.fileno()),
                path.parent.stat().st_mtime_ns,
                file.read(),
            )

    def apply(self):
        # Fake only the open-file and running-container checks on this private fixture.
        with patch.object(storage, "_require_idle") as check:
            report = storage.compact(self.root, apply=True)
            check.assert_called_once_with(self.root)
            return report

    def test_preview_and_independent_clones(self):
        before = self.snapshot(self.two)
        inode = self.two.stat().st_ino
        preview = storage.compact(self.root)
        self.assertEqual(preview["duplicate_files"], 1)
        self.assertGreaterEqual(preview["estimated_reclaimable_bytes"], len(self.data))
        self.assertEqual(self.two.stat().st_ino, inode)
        self.assertEqual(self.apply()["replaced"], 1)
        self.assertEqual(before, self.snapshot(self.two))
        self.assertEqual(self.two.stat().st_nlink, 1)
        self.assertNotEqual(self.one.stat().st_ino, self.two.stat().st_ino)
        after = self.apply()
        self.assertEqual(after["replaced"], 0)
        self.assertEqual(after["private_bytes_before"], 0)
        self.two.write_bytes(b"independent")
        self.assertEqual(self.one.read_bytes(), self.data)

    def test_skip_active_different_linked_and_unusual_files(self):
        active = self.create("active")
        (self.root / "agent-active/worker.log").touch()
        other = self.create("other", b"x" * len(self.data))
        unusual = self.create("mode")
        unusual.chmod(0o700)
        linked = self.create("linked")
        os.link(linked, self.root / "link")
        alias = self.create("symlink")
        alias.unlink()
        alias.symlink_to(self.one)
        choices = [active, other, unusual, linked, alias]
        old = [p.lstat().st_ino for p in choices]
        self.assertEqual(self.apply()["replaced"], 1)
        self.assertEqual(old, [p.lstat().st_ino for p in choices])
        self.assertEqual(storage.compact(self.root)["unique_contents"], 2)

    def test_new_activity_and_changed_target_abort(self):
        with patch.object(
            storage,
            "_require_idle",
            side_effect=lambda root: (root / "agent-one/worker.log").touch(),
        ):
            with self.assertRaisesRegex(RuntimeError, "active"):
                storage.compact(self.root, apply=True)
        self.assertEqual(self.two.read_bytes(), self.data)

    def test_replaced_target_preserved(self):
        with patch.object(
            storage, "_require_idle", side_effect=lambda root: self.two.write_bytes(b"changed")
        ):
            with self.assertRaisesRegex(RuntimeError, "target changed"):
                storage.compact(self.root, apply=True)
        self.assertEqual(self.two.read_bytes(), b"changed")

    def test_wrong_clone_digest_keeps_originals(self):
        before = self.snapshot(self.two)
        with patch.object(storage, "_require_idle", side_effect=lambda root: None):
            # Mutate the source after its file descriptor has been verified.
            clone = self.lib.fclonefileat

            def wrong_content(src, directory, name, flags):
                with self.one.open("r+b") as f:
                    f.write(b"wrong")
                return clone(src, directory, name, flags)

            with (
                patch.object(storage, "_darwin", return_value=self.lib),
                patch.object(self.lib, "fclonefileat", side_effect=wrong_content),
            ):
                with self.assertRaisesRegex(RuntimeError, "content differs"):
                    storage.compact(self.root, apply=True)
        self.assertEqual(before[:3], self.snapshot(self.two)[:3])
        self.assertEqual(self.two.read_bytes(), self.data)
        self.assertEqual(list(self.two.parent.iterdir()), [self.two])

    def test_work_in_progress_aborts_before_changes(self):
        before = self.snapshot(self.two)
        with patch.object(storage, "_require_idle", side_effect=RuntimeError("busy")):
            with self.assertRaisesRegex(RuntimeError, "busy"):
                storage.compact(self.root, apply=True)
        self.assertEqual(before, self.snapshot(self.two))

    def test_rename_failure_removes_only_the_temporary_clone(self):
        inode = self.two.stat().st_ino
        with (
            patch.object(storage, "_darwin", return_value=self.lib),
            patch.object(self.lib, "renameatx_np", return_value=-1),
        ):
            ctypes.set_errno(5)
            with self.assertRaises(OSError):
                self.apply()
        self.assertEqual(list(self.two.parent.iterdir()), [self.two])
        self.assertEqual(self.two.stat().st_ino, inode)
        self.assertEqual(self.two.read_bytes(), self.data)
