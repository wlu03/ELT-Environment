"""Exercise the vendored SWE-agent writer without a model or the runner's environment."""

import importlib.util
import json
import math
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

SOURCE = Path(__file__).resolve().parents[1] / "agents/SWE-agent/sweagent/agent/checkpoint.py"
spec = importlib.util.spec_from_file_location("checkpoint", SOURCE)
checkpoint = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checkpoint)


def independent_copy(source, target):
    shutil.copyfile(source, target)
    return True


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        root = self.enterContext(tempfile.TemporaryDirectory())
        self.path = Path(root) / "current.traj"
        self.entry = {"role": "tool", "content": "🚲" * 72_000}
        self.data = {
            "trajectory": [{"action": "a", "messages": [self.entry]}],
            "history": [self.entry],
            "info": {"model_stats": {"calls": 1}},
            "replay_config": '{"value":1}',
            "environment": "test",
        }

    def save(self):
        before = json.dumps(self.data, indent=2)
        written = checkpoint.publish(self.path, self.data)
        self.assertEqual(json.loads(self.path.read_bytes()), json.loads(before))
        self.assertEqual(json.dumps(self.data, indent=2), before)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])
        return written

    def test_saves_attempt_zero_without_mutating_shared_history_or_stats(self):
        agent = SimpleNamespace(
            _trajectory_by_attempt=[self.data["trajectory"], []],
            _history_by_attempt=[self.data["history"], []],
            _info_by_attempt=[self.data["info"], {}],
            _env=SimpleNamespace(name="test"),
            replay_config=SimpleNamespace(model_dump_json=lambda: self.data["replay_config"]),
            traj_path=self.path,
        )
        original = json.dumps(self.data)
        self.assertIsNone(checkpoint.save_agent(agent))
        self.assertEqual(json.loads(self.path.read_bytes()), self.data)
        self.assertEqual(json.dumps(self.data), original)
        agent.replay_config = None
        agent._info_by_attempt[0]["model_stats"]["calls"] += 1
        checkpoint.save_agent(agent)
        self.assertEqual(json.loads(self.path.read_bytes()), {**self.data, "replay_config": None})

    def test_step_edit_tail_reuse_truncation_and_replacement(self):
        self.save()
        with patch.object(checkpoint, "_clone", independent_copy):
            self.assertEqual(self.save(), 0)
            self.data["trajectory"].append({"action": "new", "messages": [self.entry]})
            self.data["info"]["model_stats"]["calls"] = 2
            with self.path.open("rb") as prior:
                self.assertLess(self.save(), self.path.stat().st_size)
                self.assertEqual(json.load(prior)["info"]["model_stats"]["calls"], 1)
            # A hook may change a shared message without replacing its dict.
            self.entry["content"] = "new"
            self.save()
            self.data["trajectory"].pop()
            self.save()
            self.path.write_bytes(b'{"trajectory":[{"truncated"')
            self.save()

    def test_unavailable_reflink_and_shorter_nonstandard_steps(self):
        def unavailable(source, target):
            target.touch()
            return False

        with patch.object(checkpoint, "_clone", unavailable):
            self.data["trajectory"] = [
                {"messages": []},
                {"messages": [self.entry], "observation": "can come last"},
                {"action": "no messages"},
                {"messages": None},
            ]
            self.assertEqual(self.save(), self.path.stat().st_size)
            self.data["trajectory"] = []
            self.save()

    def test_nonfinite_values_and_surrogate_fallback(self):
        self.entry["content"] = "\udfff"
        self.data["info"]["estimate"] = float("-inf")
        self.save()
        self.assertEqual(json.loads(self.path.read_bytes())["info"]["estimate"], -math.inf)

    def test_failed_save_leaves_the_previous_snapshot_readable(self):
        self.save()
        previous = self.path.read_bytes()
        self.data["info"]["bad"] = object()
        with self.assertRaises(TypeError):
            checkpoint.publish(self.path, self.data)
        self.assertEqual(self.path.read_bytes(), previous)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_symlink_is_never_a_writable_clone_source(self):
        original = self.path.with_name("other")
        original.write_bytes(b"x" * 300000)
        self.path.symlink_to(original)
        checkpoint.publish(self.path, self.data)
        self.assertFalse(self.path.is_symlink())
        self.assertEqual(original.read_bytes(), b"x" * 300000)
        self.assertEqual(json.loads(self.path.read_bytes()), self.data)
