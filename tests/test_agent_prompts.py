"""Offline checks for the cloud prompts, release contracts and fresh solver mounts."""

import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import UUID

import yaml

AGENTS = Path(__file__).resolve().parents[1] / "agents"
with patch.object(sys, "path", [str(AGENTS), *sys.path]):
    from common import warehouse
    from common.attempts import copy_solver_input


class CloudPromptTests(unittest.TestCase):
    def test_standalone_clients_share_one_task(self):
        for mode in ("fc", "ta"):
            config = yaml.safe_load((AGENTS / f"swe-agent/config/elt_{mode}.yaml").read_bytes())
            templates = config["agent"]["templates"]
            self.assertTrue(templates["instance_template"].startswith(warehouse.CLOUD_TASK))
        prompts = runpy.run_path(str(AGENTS / "spider-agent/spider_agent/agent/prompts.py"))
        spider = prompts["ELT_SYSTEM"].format(
            work_dir="/workspace", action_space="", task="", max_steps=2
        )
        self.assertIn(warehouse.CLOUD_TASK, spider)
        for name, spec in warehouse.DESTINATIONS.items():
            prompt = warehouse.adapt_prompt(warehouse.CLOUD_TASK, name)
            self.assertIn(spec.display_name, prompt)
            self.assertIn("--timeout 90", prompt)
            self.assertNotRegex(prompt.lower(), r"\b(reward|score|grader|gold|answer_key)\b")
            for other in warehouse.DESTINATIONS.values():
                if other != spec:
                    self.assertNotIn(other.display_name, prompt)

    def test_job_helper_is_inspected_without_executing_it(self):
        with tempfile.TemporaryDirectory() as folder:
            helper = Path(folder) / "check_job_status.py"
            for body in ("# --timeout", "print('--timeout')", "invalid ("):
                helper.write_text(body)
                with self.assertRaises(ValueError):
                    warehouse._check_job_helper(helper)
            helper.write_text("raise SystemExit(1)\nparser.add_argument('--timeout')\n")
            warehouse._check_job_helper(helper)


class CloudInstallationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.release = self.root / "release" / "snowflake"
        self.inputs = self.root / "inputs"
        self.task = self.release / "books"
        self.installed = self.inputs / "books"
        for part in ("documentation", "elt", "schemas"):
            (self.task / part).mkdir(parents=True)
        self.config = {
            "Airbyte": {
                "config": {
                    "namespace_definition": "destination",
                    "server_url": "http://localhost/api",
                    "username": "fixture",
                    "password": "fixture",
                    "workspace_id": str(UUID(int=1)),
                    "snowflake_definition_id": str(UUID(int=2)),
                    "postgres_definition_id": str(UUID(int=3)),
                }
            },
            "postgres": {"config": {"tables": ["titles"], "sync_mode": "full_refresh"}},
            "snowflake": {
                "config": {
                    "account": "test",
                    "username": "test",
                    "password": "fixture",
                    "database": "dev",
                    "schema": "books",
                    "warehouse": "fixture",
                }
            },
        }
        (self.task / "config.yaml").write_text(yaml.safe_dump(self.config))
        (self.task / "check_job_status.py").write_text("parser.add_argument('--timeout')\n")
        (self.task / "data_model.yaml").write_text("models: []\n")
        (self.task / "elt/main.tf").write_text("terraform {}\n")
        (self.task / "schemas/titles.csv").write_text("name,type\nid,integer\n")
        for name in warehouse.solver_references(self.root, "snowflake"):
            (self.task / "documentation" / name).write_text("Public reference\n")
        shutil.copytree(self.task, self.installed)
        (self.installed / "snowflake_credential.json").write_text("{}")
        with (self.installed / "config.yaml").open("a") as f:
            f.write("# private installation note\n")

    def check_roster(self):
        warehouse.preflight_solver_roster("snowflake", self.inputs, self.release, ["books"])

    def test_only_validated_public_content_reaches_the_workspace(self):
        self.check_roster()
        out = self.root / "workspace"
        copy_solver_input(self.installed, out)
        self.assertFalse((out / "snowflake_credential.json").exists())
        config = (out / "config.yaml").read_text()
        self.assertEqual(yaml.safe_load(config), self.config)
        self.assertNotIn("private installation note", config)
        with self.assertRaises(ValueError):
            copy_solver_input(self.installed, out)
        for name in ("documentation/README.md", "check_job_status.py", "schemas/titles.csv"):
            with self.subTest(name=name):
                (self.installed / name).write_text("Additional notes\n")
                with self.assertRaisesRegex(ValueError, "differs from the release"):
                    self.check_roster()
                shutil.copyfile(self.task / name, self.installed / name)

    def test_incompatible_shared_release_fails_before_dispatch(self):
        shutil.rmtree(self.task / "documentation")
        with self.assertRaisesRegex(ValueError, "agent_workspace.md"):
            self.check_roster()
        (self.root / "setup").mkdir()
        (self.root / "setup/agent_workspace.md").write_text("Public reference\n")
        (self.root / "setup/check_job_status.py").write_text("parser.add_argument('--server')")
        with self.assertRaisesRegex(ValueError, "--timeout"):
            self.check_roster()

    def test_shared_references_must_match_the_release(self):
        shutil.rmtree(self.task / "documentation")
        for name, source in warehouse.solver_references(self.root, "snowflake").items():
            source.parent.mkdir(exist_ok=True)
            shutil.copyfile(self.installed / "documentation" / name, source)
        shutil.copyfile(self.task / "elt/main.tf", self.root / "setup/main.tf")
        shutil.copyfile(self.task / "check_job_status.py", self.root / "setup/check_job_status.py")
        shutil.copytree(self.task / "schemas", self.release.parent / "schemas/books")
        self.check_roster()
        (self.root / "documentation/trigger_job.md").unlink()
        with self.assertRaisesRegex(ValueError, "trigger_job.md differs from the release"):
            self.check_roster()

    def test_dry_runs_validate_the_selected_task_even_after_an_earlier_result(self):
        (self.release / ".cache").mkdir()
        result = self.root / "out/fixture-first/books/spider/result.json"
        result.parent.mkdir(parents=True)
        result.write_text('{"finished": true}')
        for client in (
            ["run.py", "swe", "--only", "books"],
            [
                "spider-agent/run.py",
                "--example_index",
                "0",
                "--model",
                "fixture",
                "--suffix",
                "first",
            ],
        ):
            with self.subTest(client=client[0]):
                cmd = [
                    sys.executable,
                    "-B",
                    str(AGENTS / client[0]),
                    *client[1:],
                    "--dry-run",
                    "--test_path",
                    str(self.inputs),
                    "--elt_bench",
                    str(self.release),
                    "--output_dir",
                    str(self.root / "out"),
                ]
                run = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=False)
                self.assertEqual(run.returncode, 0, run.stderr)
                self.assertIn("books", run.stdout)
                notes = self.installed / "solution.sql"
                notes.write_text("prior attempt\n")
                run = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=False)
                self.assertNotEqual(run.returncode, 0)
                self.assertIn("Unexpected link, private data or prior attempt", run.stderr)
                notes.unlink()
        self.assertEqual(result.read_text(), '{"finished": true}')
