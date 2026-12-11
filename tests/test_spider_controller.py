"""Regression tests for the Spider shell controller's execution receipt."""

import importlib.util
from pathlib import Path
import sys
import unittest
from types import ModuleType
from unittest.mock import Mock, patch


SPIDER = Path(__file__).resolve().parents[1] / "agents" / "spider-agent"


def load_controller():
    path = SPIDER / "spider_agent" / "controllers" / "python.py"
    spec = importlib.util.spec_from_file_location("spider_python_controller", path)
    module = importlib.util.module_from_spec(spec)
    with (
        patch.dict(sys.modules, {name: ModuleType(name) for name in ("docker", "requests")}),
        patch.object(sys, "path", [str(SPIDER), *sys.path]),
    ):
        spec.loader.exec_module(module)
    return module.PythonController


class SpiderControllerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.controller_class = load_controller()

    def setUp(self):
        self.container = Mock(attrs={"Mounts": [{"Source": "/fixture"}]})
        self.controller = self.controller_class(self.container)

    def test_compound_cd_returns_output_without_persisting_directory(self):
        self.container.exec_run.return_value = 0, b"pipeline done\n"
        for command in (
            "cd /workspace/elt && printf 'pipeline done'",
            "cd /workspace/elt; printf 'pipeline done'",
            "cd /workspace/elt\nprintf 'pipeline done'",
        ):
            with self.subTest(command=command):
                self.assertEqual(self.controller.execute_command(command), "pipeline done")
                self.assertEqual(self.controller.work_dir, "/workspace")
                self.container.exec_run.assert_called_with(["bash", "-c", command], workdir="/workspace")

    def test_compound_failure_returns_exit_code_and_stderr(self):
        self.container.exec_run.return_value = 7, b"terraform could not register a source\n"
        command = "cd /workspace/elt && terraform apply"
        self.assertEqual(
            self.controller.execute_command(command),
            "[exit code 7]\nterraform could not register a source",
        )
        self.assertEqual(self.controller.work_dir, "/workspace")

    def test_standalone_cd_persists_actual_directory_on_success(self):
        self.container.exec_run.return_value = 0, b"/workspace/a & b \n"
        result = self.controller.execute_command('cd "a & b "')
        self.assertIn("successfully", result)
        self.assertEqual(self.controller.work_dir, "/workspace/a & b ")
        self.assertTrue(self.container.exec_run.call_args.args[0][-1].endswith("pwd -P"))
        self.container.exec_run.return_value = 0, b"ls output\n"
        self.assertEqual(self.controller.execute_command("ls"), "ls output")
        self.container.exec_run.assert_called_with(["bash", "-c", "ls"], workdir="/workspace/a & b ")

    def test_standalone_cd_failure_does_not_change_directory(self):
        self.container.exec_run.return_value = 1, b"bash: cd: missing: No such file or directory\n"
        result = self.controller.execute_command("cd missing")
        self.assertIn("[exit code 1]\n", result)
        self.assertIn("No such file", result)
        self.assertEqual(self.controller.work_dir, "/workspace")

    def test_failed_command_without_output_is_not_reported_as_success(self):
        self.container.exec_run.return_value = 9, b""
        self.assertEqual(self.controller.execute_command("exit 9"), "[exit code 9]")
