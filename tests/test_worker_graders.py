"""CPU-only invariants for parallel grading. Never contact an existing deployment."""

import fcntl
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from elt_environment import airbyte_runtime, grader_worker
from elt_environment.grader_worker import (
    GraderWorker,
    available_worker,
    configured_workers,
    current_worker,
)


class WorkerIsolationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        redirect = patch.object(grader_worker, "POOL", Path(temp.name))
        redirect.start()
        self.addCleanup(redirect.stop)
        self.w1, self.w2 = GraderWorker(1), GraderWorker(2)
        for w in (self.w1, self.w2):
            w.storage.mkdir(parents=True)

    def test_defaults_and_invalid_workers(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(current_worker())
            self.assertEqual(configured_workers(), ())
            for bad in ("0", "-1", "7", "not-a-number"):
                os.environ["ELT_GRADER_WORKER"] = bad
                with self.assertRaises(ValueError):
                    current_worker()

    def test_disjoint_six_slots(self):
        with patch.dict(os.environ, ELT_GRADER_WORKERS="6"):
            workers = configured_workers()
        for key in ("root", "storage", "node", "api", "credentials", "gateway_credentials"):
            self.assertEqual(len({getattr(w, key) for w in workers}), 6)
        ports = {p for w in workers for p in (w.api_port, w.gateway_port)}
        self.assertEqual(len(ports), 12)
        self.assertFalse(ports & {8000, 8006})
        for w in workers:
            with patch.dict(os.environ, w.environment()):
                self.assertEqual(current_worker(), w)

    def test_allocator_reuses_only_free_workers(self):
        slots = (self.w1, self.w2)
        active = {"one": (None, {"grader_worker": 1})}
        self.assertEqual(available_worker(slots, active), self.w2)
        active["two"] = (None, {"grader_worker": 2})
        self.assertIsNone(available_worker(slots, active))
        del active["one"]
        self.assertEqual(available_worker(slots, active), self.w1)

    def test_exclusive_per_worker_lease(self):
        with (
            self.w1.claim(),
            self.w2.claim(),
            self.assertRaisesRegex(RuntimeError, "already in use"),
            self.w1.claim(),
        ):
            self.fail("duplicate admission")
        with self.w1.claim():
            pass

    def test_shared_lock_within_worker_independent_across_workers(self):
        name = "elt-bench-grading.lock"
        with (
            patch.object(airbyte_runtime, "LOCAL_AIRBYTE_ROOT", self.w1.storage),
            airbyte_runtime.airbyte_lease(name, self.w1.storage / "task-a"),
        ):
            with (self.w1.storage / name).open("a") as first, self.assertRaises(BlockingIOError):
                fcntl.flock(first, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with (
                patch.object(airbyte_runtime, "LOCAL_AIRBYTE_ROOT", self.w2.storage),
                airbyte_runtime.airbyte_lease(name, self.w2.storage / "task-b"),
            ):
                self.assertTrue((self.w2.storage / name).is_file())

    def test_fail_closed_on_wrong_mount_or_redirect(self):
        w = self.w1
        meta = {
            "State": {"Running": True},
            "Id": "local",
            "Config": {"Labels": {"io.x-k8s.kind.cluster": w.name}},
            "Mounts": [
                {"Destination": "/var/local-path-provisioner", "Source": str(w.root / "data")}
            ],
            "NetworkSettings": {
                "Ports": {"30081/tcp": [{"HostIp": "127.0.0.1", "HostPort": str(w.api_port)}]}
            },
        }
        with patch.object(
            grader_worker.subprocess, "check_output", side_effect=lambda *a, **k: json.dumps([meta])
        ):
            self.assertEqual(w.check_node(), "local")
            meta["Mounts"][0]["Source"] = str(self.w2.root / "data")
            with self.assertRaises(RuntimeError):
                w.check_node()
            meta["Mounts"][0]["Source"] = str(w.root / "data")
            meta["NetworkSettings"]["Ports"]["30081/tcp"][0]["HostPort"] = "8000"
            with self.assertRaises(RuntimeError):
                w.check_node()

    def test_runtime_routes_the_control_plane_and_storage(self):
        import subprocess

        env = dict(os.environ, **self.w2.environment())
        env["ELT_PILOT_TASKGEN"] = str(Path(".state/study/ELT-taskgen").resolve())
        script = """
import sys
sys.path.insert(0, 'runtime')
import elt_bench_evaluation as r
assert r.AIRBYTE == 'elt-grader-02-control-plane'
assert r.LOCAL_ROOT == r.WORKER.storage
assert r.BenchmarkRuntime().storage.parent == r.LOCAL_ROOT
assert r.WORKER.gateway_port == 18202
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from elt_bench_sources import write_records
from elt_taskgen.runtime import source_server
assert Path(source_server.__file__).resolve().is_relative_to(r.TASKGEN.resolve())
with TemporaryDirectory() as directory:
    root = Path(directory)
    write_records(BytesIO(b"id,label\\n1,one\\n2,two\\n"), root / "page.json", page_size=1)
    assert source_server.read_rest_records(root) == [{"id": 1, "label": "one"}, {"id": 2, "label": "two"}]
"""
        if not Path(env["ELT_PILOT_TASKGEN"]).exists():
            self.skipTest("Requires the reference taskgen checkout")
        subprocess.run([sys.executable, "-c", script], check=True, env=env, timeout=60)

    def load_queue(self):
        import importlib.util

        path = Path(__file__).resolve().parents[1] / "pilot/run.py"
        spec = importlib.util.spec_from_file_location("queue_test", path)
        queue = importlib.util.module_from_spec(spec)
        with patch.dict(os.environ, {"ELT_GRADER_WORKERS": "2"}, clear=True):
            spec.loader.exec_module(queue)
        return queue

    def test_pressure_only_limits_new_worker_admissions(self):
        queue = self.load_queue()
        pressure = self.w1.root / "io"
        self.assertEqual(queue.worker_capacity(6, queue.workers, pressure), 2)
        pressure.write_text("some avg60=20.0\nfull avg10=9.9 avg60=10.0 avg300=8.0 total=12\n")
        self.assertEqual(queue.worker_capacity(6, queue.workers, pressure), 1)
        self.assertEqual(queue.worker_capacity(0, queue.workers, pressure), 0)
        self.assertEqual(queue.worker_capacity(6, (), pressure), 6)
        pressure.write_text("some avg60=80.0\nfull avg60=9.0\n")
        self.assertEqual(queue.worker_capacity(6, queue.workers, pressure), 2)

    def test_queue_passes_one_slot_without_passing_secrets(self):
        queue = self.load_queue()
        with (
            patch.dict(os.environ, {"ELT_GRADER_WORKERS": "2"}, clear=True),
            patch.object(queue.subprocess, "Popen") as run,
        ):
            run.return_value.pid = 10
            d = self.w2.root / "test"
            _, meta = queue.launch(("pi", "work"), d, self.w2)
            env = run.call_args.kwargs["env"]
            self.assertEqual(env["ELT_GRADER_WORKER"], "2")
            self.assertEqual(env["AIRBYTE_HARNESS_URL"], self.w2.api)
            self.assertEqual(env["ELT_PILOT_EXPLICIT_FINISH"], "1")
            self.assertEqual(meta["grader_worker"], 2)
            self.assertEqual(meta["grader_node"], self.w2.node)
            self.assertNotIn("secrets", (d / "metadata.json").read_text())

    def test_protected_check_blocks_unknown_or_missing_pool(self):
        with patch.dict(os.environ, ELT_GRADER_WORKERS="7"), self.assertRaises(ValueError):
            configured_workers()
        with self.assertRaises(FileNotFoundError):
            self.w1.verify()
