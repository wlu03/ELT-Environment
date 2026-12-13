from __future__ import annotations

import gzip
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import tinker

from elt_environment.env import GroupRetryExhausted
from elt_environment.probe import ProbeConfig, choose_tasks, probe
from elt_environment.tasks import TaskRef
from elt_environment.trajectory import read_trajectory, write_trajectory

TRAIN = [
    TaskRef(Path("/nonexistent"), f"t{index}", f"f{index}", "snowflake") for index in range(10)
]


class ChooseTasksTests(unittest.TestCase):
    def test_a_count_spreads_over_the_training_tasks(self) -> None:
        self.assertEqual([t.task_id for t in choose_tasks(TRAIN, 3, None)], ["t0", "t3", "t6"])
        self.assertEqual(len(choose_tasks(TRAIN, 50, None)), 10)

    def test_named_tasks_are_returned_in_training_order(self) -> None:
        self.assertEqual([t.task_id for t in choose_tasks(TRAIN, 6, "t7,t2")], ["t2", "t7"])

    def test_a_zero_count_an_unknown_name_and_an_empty_choice_are_refused(self) -> None:
        for count, task_ids, train in ((0, None, TRAIN), (6, "t2,missing", TRAIN), (6, None, [])):
            with self.subTest(count=count, task_ids=task_ids), self.assertRaises(ValueError):
                choose_tasks(train, count, task_ids)


class TrajectoryTests(unittest.TestCase):
    def test_json_and_compressed_turns_round_trip(self):
        turns = [
            {"message": {"content": "雪\n🚀"}, "tokens": [0, 2**54 + 1],
             "logprobs": [float("-inf"), -1.2345678901234567e-9]},
            {"message": None, "output_truncated": True, "reward": 0.75},
            {"message": {"content": "\ud800"}},
        ]
        with TemporaryDirectory() as folder:
            path = Path(folder) / "trajectory_0.json"
            write_trajectory(path, iter(turns))
            self.assertEqual(json.loads(path.read_bytes()), turns)
            packed = path.with_suffix(".json.gz")
            write_trajectory(packed, iter(turns))
            self.assertEqual(gzip.decompress(packed.read_bytes()), path.read_bytes())
            self.assertEqual(read_trajectory(packed), turns)
            self.assertEqual(read_trajectory(path), turns)
            write_trajectory(path, iter(()))
            self.assertEqual(path.read_bytes(), b"[]")

    def test_interrupted_renderer_preserves_existing_trace(self):
        def interrupted():
            yield {"reward": 0.0}
            raise RuntimeError("render failed")

        with TemporaryDirectory() as folder:
            path = Path(folder) / "trajectory_0.json"
            path.write_bytes(b"[]")
            with self.assertRaisesRegex(RuntimeError, "render failed"):
                write_trajectory(path, interrupted())
            self.assertEqual(path.read_bytes(), b"[]")
            self.assertEqual(list(Path(folder).iterdir()), [path])


class ProbeDiagnosticsTests(unittest.IsolatedAsyncioTestCase):
    async def test_guide_drift_does_not_publish_a_mixed_score(self):
        task = TaskRef(Path("/nonexistent"), "t", "f", "duckdb")
        step = SimpleNamespace(
            ob=SimpleNamespace(length=1), ac=SimpleNamespace(tokens=[7]), reward=1.0, metrics={}
        )
        rollout = SimpleNamespace(trajectories_G=[SimpleNamespace(transitions=[step])])
        with (
            TemporaryDirectory() as output,
            patch("elt_environment.probe.check_run", return_value=[task]),
            patch("elt_environment.probe.cached_renderer"),
            patch("elt_environment.probe.admit_tasks",
                  return_value=([SimpleNamespace(task=task)], [])),
            patch("elt_environment.probe.tinker.ServiceClient") as service,
            patch("elt_environment.probe.do_group_rollout", return_value=rollout),
            patch("elt_environment.probe.write_trajectory"),
            patch("elt_environment.probe.startup_identity",
                  side_effect=[{"worker": "first"}, {"worker": "second"}]),
        ):
            service.return_value.create_sampling_client_async = AsyncMock()
            with self.assertRaisesRegex(RuntimeError, "changed during this probe"):
                await probe(ProbeConfig(agent="swe", eval_families=0, out_dir=output, grader_command="grade"))
            self.assertFalse((Path(output) / "summary.json").exists())

    async def test_reports_worker_exit_and_startup_discard_separately(self):
        initial = SimpleNamespace(
            ob=tinker.ModelInput.from_ints([3, 4]),
            ac=SimpleNamespace(tokens=[1, 2], logprobs=[-1.0, -2.0]),
            reward=0.0, metrics={},
        )
        transition = SimpleNamespace(
            ob=tinker.ModelInput.from_ints([3, 4, 1, 2, 5]),
            ac=SimpleNamespace(tokens=[6], logprobs=[-0.25]), reward=0.75,
            metrics={"solver_exit_status/submitted (exit_format)": 1.0, "el_pass": 1.0},
        )
        trajectory = SimpleNamespace(transitions=[initial, transition])
        renderer = Mock()
        renderer.parse_response.return_value = ({}, "stop")
        renderer.to_openai_message.return_value = {}
        with (
            TemporaryDirectory() as output,
            patch("elt_environment.probe.check_run", return_value=TRAIN[:2]),
            patch("elt_environment.probe.cached_renderer", return_value=renderer),
            patch("elt_environment.probe.admit_tasks",
                  return_value=([SimpleNamespace(task=task) for task in TRAIN[:2]], [])) as admit,
            patch("elt_environment.probe.tinker.ServiceClient") as service,
            patch("elt_environment.probe.do_group_rollout", side_effect=[
                SimpleNamespace(trajectories_G=[trajectory]),
                GroupRetryExhausted("startup failure", reason_codes=("swe_rex_relay_unavailable",)),
            ]),
        ):
            service.return_value.create_sampling_client_async = AsyncMock()
            summary = await probe(ProbeConfig(eval_families=0, out_dir=output, grader_command="grade",
                                              compress_trajectories=True))
            self.assertEqual(admit.call_args.args[0], TRAIN[:2])
            self.assertEqual(json.loads((Path(output) / "summary.json").read_bytes()), summary)
            turns = read_trajectory(Path(output) / "t0/trajectory_0.json.gz")
            self.assertEqual([turn["tokens"] for turn in turns], [[1, 2], [6]])
            self.assertEqual([turn["input_tokens"] for turn in turns], [2, 5])
            self.assertEqual([turn["output_tokens"] for turn in turns], [2, 1])

        self.assertEqual(summary["trajectory_format"], "json.gz")
        usage = {"input_tokens": 7, "output_tokens": 3, "max_input_tokens": 5}
        self.assertEqual(summary["token_usage"], usage)
        for key, value in usage.items():
            self.assertEqual(summary["metrics_by_task"]["t0"][0][key], value)
        self.assertNotIn("input_tokens", transition.metrics)
        self.assertEqual(summary["mean_reward"], 0.75)
        self.assertEqual(summary["rollouts"], 1)
        self.assertEqual(summary["groups_discarded"], 1)
        self.assertEqual(summary["discard_reasons_by_task"], {"t1": ["swe_rex_relay_unavailable"]})
        self.assertEqual(summary["solver_exit_status_by_task"], {"t0": ["submitted (exit_format)"]})
        self.assertEqual(summary["solver_exit_status_counts"], {"submitted (exit_format)": 1})


if __name__ == "__main__":
    unittest.main()
