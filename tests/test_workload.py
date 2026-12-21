"""Regression checks for the aggregate-only workload snapshot."""

import csv
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

with patch.object(
    sys, "path", [str(Path(__file__).resolve().parents[1] / "benchmarks"), *sys.path]
):
    from agent_history import summarize as history
    from score_history import audit as score_history
    from workload import summarize, through_time


class WorkloadTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.run = self.root / "private-run"
        self.run.mkdir()
        self.cutoff = through_time("1970-01-01T00:00:30Z")

    def test_score_history_separates_missing_discarded_and_misattributed_records(self):
        from elt_environment.agent_startup import MODELS

        model, renderer = MODELS["inkling"]
        private = "private-task"
        result = dict(
            groups_discarded=0,
            model=model,
            renderer=renderer,
            tasks=1,
            rollouts=1,
            mean_reward=1.0,
            per_task={private: [1.0]},
        )
        for task, payload in (
            (private, result),
            ("moved", result),
            ("recent", result),
            ("old", {"groups_discarded": 0}),
            ("discarded", {"groups_discarded": 1}),
        ):
            path = self.run / "inkling" / task / "summary.json"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(payload))
            if task != "recent":
                os.utime(path, (15, 15))
        (self.root / "alias").symlink_to(self.run, target_is_directory=True)
        totals = score_history(self.root, self.cutoff)
        self.assertEqual(totals["summaries"], 4)
        self.assertEqual(totals["consistent_by_model"], {"inkling": 1})
        for label in ("inconsistent", "consistent", "missing_per_task", "unscored"):
            self.assertEqual(totals[label], 1)
        self.assertNotIn(private, json.dumps(totals))

    def test_history_retains_only_aggregate_counts_and_respects_cutoff(self):
        private = "private-name-never-emit"
        attempt = self.root / f"agent-{private}"
        config = attempt / "inputs" / private / "config.yaml"
        config.parent.mkdir(parents=True)
        config.write_text(private)
        trace = attempt / "swe-results" / private / "first.traj"
        trace.parent.mkdir(parents=True)
        trace.write_text(
            json.dumps(
                {
                    "trajectory": [
                        {
                            "action": "sleep 123 # " + private,
                            "observation": private
                            + " was cancelled because it took more than 30 seconds",
                            "execution_time": 30.1,
                        },
                        {"action": "terraform apply", "observation": private},
                    ]
                }
            )
        )
        trace.with_name("too-new.traj").write_bytes(trace.read_bytes())
        trace.with_name("linked.traj").symlink_to(trace)
        for path in (config, trace):
            os.utime(path, (25, 25))
        result = history(self.root, self.cutoff)
        self.assertEqual((result["turns"], result["workspaces"], result["tasks"]), (2, 1, 1))
        self.assertEqual(result["by_action"]["sleep"]["timeout"], 1)
        self.assertEqual(result["by_action"]["apply"]["timeout"], 0)
        self.assertNotIn(private, json.dumps(result))

    def record(self, attempt, *, scored=True, seconds=2, inputs="", path=None):
        folder = self.run / str(attempt)
        folder.mkdir(exist_ok=True)
        timing = {"time_started": 10, "wall_seconds": seconds, "scored": scored}
        (folder / "receipt.json").write_text(json.dumps(timing))
        row = {
            "harness": "private-agent",
            "task": "private-task",
            "dispatch": "private-dispatch",
            "attempt": str(attempt),
            "status": "scored" if scored else "unscored",
            "elapsed_seconds": seconds,
            "model_calls": 3,
            "input_tokens": inputs,
            "output_tokens": 100,
            "artifact_directory": path or str(folder),
        }
        with (self.run / "attempts.csv").open("a", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            if not stream.tell():
                writer.writeheader()
            writer.writerow(row)
        return folder

    def test_completed_coverage_cutoff_and_privacy(self):
        old = self.record(1)
        (old / "gateway_requests.json").write_text('{"GET jobs 200": 3, "private-api": 1}')
        self.record(2, scored=False)
        self.record(3, seconds=20, inputs=0)
        self.record(4, seconds=21)
        result = summarize(self.root, self.cutoff)
        self.assertEqual((result["scored"], result["other_attempts"]), (2, 1))
        self.assertEqual(result["elapsed_seconds"]["median"], 11)
        self.assertEqual(result["input_tokens"]["observed"], 1)
        self.assertEqual(result["input_tokens"]["total"], 0)
        self.assertEqual(result["gateway"]["requests"], 4)
        self.assertEqual(result["gateway"]["observed"], 1)
        self.assertNotIn("private", json.dumps(result))

    def test_missing_is_unknown_and_duplicates_fail(self):
        self.record(1)
        self.assertIsNone(summarize(self.root, self.cutoff)["input_tokens"]["total"])
        self.record(1)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            summarize(self.root, self.cutoff)

    def test_reject_paths_outside_the_run(self):
        self.record(1, path="../unrelated")
        with self.assertRaisesRegex(ValueError, "outside"):
            summarize(self.root, self.cutoff)

    def test_cutoff_requires_a_timezone(self):
        with self.assertRaises(ValueError):
            through_time("2026-01-01T06:00:00")
