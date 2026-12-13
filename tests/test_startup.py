"""Preflight must remain independent of sampling and training startup."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from task_fixtures import write_bundle

from elt_environment.admission import admit_tasks
from elt_environment.train import CLIConfig, agent_config, check_run


class StartupTests(unittest.TestCase):
    def test_duckdb_entry_points_start_without_cloud_clients(self):
        root = Path(__file__).resolve().parents[1]
        for script in (
            "runtime/duckdb_evaluation.py",
            "runtime/elt_bench_evaluation.py",
            "benchmarks/agent_inputs.py",
            "benchmarks/verify.py",
        ):
            with self.subTest(script=script):
                result = subprocess.run(
                    [sys.executable, "-B", script, "--help"],
                    cwd=root,
                    timeout=60,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("usage:", result.stdout)

    def test_import_only_loads_the_required_runtime(self):
        program = """
import sys
from elt_environment import train

if "tinker_cookbook.rl.train" in sys.modules or "elt_environment.bridge" in sys.modules:
    raise RuntimeError("preflight loaded the trainer or model bridge")
from elt_environment import probe

if "tinker_cookbook.rl.train" in sys.modules:
    raise RuntimeError("probe loaded the trainer")
"""
        subprocess.run(
            [sys.executable, "-c", program],
            timeout=60,
            check=True,
            env={**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
        )

    def test_admission_checks_the_original_preflight_roster(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            write_bundle(root)
            cli = CLIConfig(releases_root=str(root), grader_command="grade")
            with patch("elt_environment.train.preflight") as preflight:
                checked = check_run(cli)
            self.assertIs(preflight.call_args.args[1], checked)
            (task,) = checked
            path = root / "private" / task.task_id / "task_ir.json"
            data = json.loads(path.read_text())
            data["family_id"] = "another_family"
            path.write_text(json.dumps(data))
            with patch("elt_environment.admission.validate_input") as validate:
                admitted, excluded = admit_tasks(checked, agent=agent_config(cli))
            self.assertEqual(admitted, [])
            self.assertEqual([row.task_id for row in excluded], [task.task_id])
            validate.assert_not_called()
