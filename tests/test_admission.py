from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

import yaml

from task_fixtures import write_bundle

from elt_environment.admission import admit_tasks
from elt_environment.runner import AgentConfig, installed_snapshot, public_snapshot
from elt_environment.tasks import discover_tasks


class AdmissionTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        public = write_bundle(self.root / "bundle")
        (self.task,) = discover_tasks(self.root / "bundle")
        self.installed = self.root / "inputs/t"
        shutil.copytree(public, self.installed)
        self.agent = AgentConfig(inputs_root=str(self.root / "inputs"))

    def test_bundle_is_admitted_without_release_metadata(self):
        admitted, excluded = admit_tasks([self.task], agent=self.agent)
        self.assertEqual([entry.task for entry in admitted], [self.task])
        self.assertEqual(excluded, [])

    def test_changed_family_is_excluded(self):
        write_bundle(self.task.release_dir, family="other")
        admitted, excluded = admit_tasks([self.task], agent=self.agent)
        self.assertEqual(admitted, [])
        self.assertEqual(excluded[0].reason, "input_invalid:ValueError")

    def test_changed_development_schema_is_excluded(self):
        (self.installed / "data_model.yaml").write_text("models: [unexpected]\n")
        admitted, excluded = admit_tasks([self.task], agent=self.agent)
        self.assertEqual(admitted, [])
        self.assertEqual(excluded[0].task_id, self.task.task_id)

    def test_private_task_ir_cannot_enter_agent_inputs(self):
        (self.installed / "task_ir.json").write_text("{}")
        admitted, excluded = admit_tasks([self.task], agent=self.agent)
        self.assertEqual(admitted, [])
        self.assertEqual(excluded[0].reason, "input_invalid:ValueError")

    def test_cloud_workspace_rejects_added_or_modified_guidance(self):
        for root in (self.task.public_dir, self.installed):
            (root / "documentation").mkdir()
            (root / "documentation/README.md").write_text("Published instructions\n")
            (root / "check_job_status.py").write_text("# published helper\n")
        (self.installed / "snowflake_credential.json").write_text("{}")
        self.assertEqual(admit_tasks([self.task], agent=self.agent)[1], [])
        for name in ("documentation/README.md", "check_job_status.py", "solution.sql",
                     "documentation/admin_credential.json", "elt/terraform.tfstate"):
            with self.subTest(name=name):
                target = self.installed / name
                target.parent.mkdir(exist_ok=True)
                target.write_text("prior attempt\n")
                admitted, excluded = admit_tasks([self.task], agent=self.agent)
                self.assertEqual(admitted, [])
                self.assertEqual(excluded[0].reason, "input_invalid:ValueError")
                target.unlink()
                if (self.task.public_dir / name).exists():
                    shutil.copyfile(self.task.public_dir / name, target)

    def test_cloud_credentials_are_installable_but_extra_hints_are_not(self):
        config = self.installed / "config.yaml"
        document = yaml.safe_load(config.read_bytes())
        document["snowflake"]["config"]["password"] = "fixture"
        config.write_text(yaml.safe_dump(document))
        self.assertEqual(admit_tasks([self.task], agent=self.agent)[1], [])
        for key, value in (("notes", "private hint"), ("database", "other")):
            with self.subTest(key=key):
                changed = yaml.safe_load(yaml.safe_dump(document))
                changed["snowflake"]["config"][key] = value
                config.write_text(yaml.safe_dump(changed))
                self.assertEqual(admit_tasks([self.task], agent=self.agent)[0], [])

    def test_snapshot_protects_the_normalized_contents_that_the_worker_receives(self):
        config = self.installed / "config.yaml"
        config.write_text("# operator-only comments\nsnowflake: {config: {database: dev}}\n")
        baseline = installed_snapshot(self.installed, "snowflake")
        self.assertNotEqual(public_snapshot(self.installed), baseline)
        config.write_text("snowflake:\n  config:\n    database: dev\n")
        self.assertEqual(public_snapshot(self.installed), baseline)
        config.write_text("snowflake:\n  config:\n    database: changed\n")
        self.assertNotEqual(public_snapshot(self.installed), baseline)


if __name__ == "__main__":
    unittest.main()
