"""Agent-visible inputs and prompts must agree before the first model request."""

import asyncio
import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import yaml
from task_fixtures import write_bundle

from elt_environment import agent_worker, duckdb_guide, swe_rex_server
from elt_environment.agent_startup import (
    MODELS,
    check_saved_scores,
    startup_identity,
    suite_statistics,
)
from elt_environment.artifact import (
    MAX_PROJECT_BYTES,
    MAX_PROJECT_FILES,
    PROJECT_SUFFIXES,
)
from elt_environment.duckdb_grader import stage_submission
from elt_environment.duckdb_guide import DESTINATION, GUIDE
from elt_environment.duckdb_target import stage_duckdb_input, validate_duckdb_workspace
from elt_environment.runner import (
    PROJECT_ROOT,
    AgentConfig,
    SubmissionViolation,
    collect_artifact,
    public_snapshot,
    submission_artifact,
    validate_input,
)
from elt_environment.tasks import discover_tasks

ID = "f57da55e-d465-4e75-8afd-2ad38ed7ed0e"


class AgentStartupTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.public = write_bundle(self.root)
        self.config = {
            "Airbyte": {
                "config": {
                    "server_url": "http://gateway:7801/api/public/v1/",
                    "workspace_id": ID,
                    "username": "fixture",
                    "password": "secret-fixture-value",
                    "files_definition_id": ID,
                    "custom_api_definition_id": ID,
                }
            },
            "flat_files": [{"table": "Events", "sync_mode": "full_refresh_append"}],
            "custom_api": {
                "config": {"tables": ["users", "orders"], "sync_mode": "full_refresh_append"}
            },
            "duckdb": {"config": {"definition_id": ID, "schema": "raw"}},
        }
        (self.public / "config.yaml").write_text(yaml.safe_dump(self.config))
        for name in ("events", "users", "orders"):
            (self.public / "schemas" / f"{name}.csv").write_text("name,type\nid,int\n")
        (self.public / "elt").mkdir()
        (self.public / "elt/main.tf").write_text("# provider\n")
        (self.public / "check_job_status.py").write_text("# script\n")
        docs = self.public / "documentation"
        docs.mkdir()
        for name in ("README.md", "source_file.md", "source_custom_api.md", "connection.md"):
            (docs / name).write_text(f"Task notes for {name}\n")
        (self.task,) = discover_tasks(self.root)
        self.installed = self.root / "inputs" / "t"
        shutil.copytree(self.public, self.installed)
        self.settings = AgentConfig(
            agent="swe", inputs_root=str(self.installed.parent), duckdb_local_root=str(self.root)
        )

    def test_published_index_does_not_depend_on_a_local_maintainer_readme(self):
        docs = self.root / "references"
        docs.mkdir()
        for name in (
            "airbyte_Provider.md",
            "connection.md",
            "trigger_job.md",
            *(file for _, file in duckdb_guide.SOURCES.values()),
        ):
            (docs / name).write_text(name)
        (docs / "unpublished.md").write_text("Unexpected file")
        for case in ("absent", "present"):
            with self.subTest(case=case):
                if case == "present":
                    (docs / "README.md").write_text("Private maintainer note")
                target = self.root / case
                duckdb_guide.stage_published_references(docs, target)
                self.assertEqual((target / "README.md").read_text(), duckdb_guide.INDEX)
                self.assertEqual((target / "connection.md").read_text(), "connection.md")
                self.assertFalse((target / "unpublished.md").exists())

    def test_guide_is_identical_with_and_without_feedback_and_keeps_task_notes_separate(self):
        validate_input(self.settings, self.task)
        before = public_snapshot(self.installed)
        for feedback in (False, True):
            target = self.root / f"attempt-{feedback}"
            stage_duckdb_input(
                self.installed, target, self.root / "storage", agent_feedback=feedback
            )
            guide = (target / "documentation/duckdb_start.md").read_text()
            self.assertEqual(guide, GUIDE.read_text())
            self.assertNotIn("2 streams", guide)
            self.assertIn("files_definition_id", guide)
            self.assertIn("source_custom_api.md", guide)
            self.assertIn("postgres_definition_id", guide)
            self.assertNotIn("secret-fixture-value", guide)
            self.assertNotIn(ID, guide)
            self.assertNotIn("configuration.streams", guide)
            self.assertNotIn("check_streams.py", guide)
            self.assertEqual((target / "check_streams.py").exists(), feedback)
            self.assertEqual(
                (target / "documentation/README.md").read_text(), "Task notes for README.md\n"
            )
            self.assertEqual(
                (target / "documentation/destination_duckdb.md").read_text(), DESTINATION
            )
        self.assertEqual(before, public_snapshot(self.installed))

    def test_documented_project_bounds_match_collection_and_replay(self):
        guide = GUIDE.read_text()
        self.assertIn(f"{MAX_PROJECT_FILES} files", guide)
        self.assertIn(f"{MAX_PROJECT_BYTES // 1024**2} MiB", guide)
        for extension in PROJECT_SUFFIXES:
            self.assertIn(f"`{extension}`", guide)
        work = self.root / "source"
        project = work / "elt"
        project.mkdir(parents=True)
        (project / "dbt_project.yml").write_text("name: demo\n")
        (project / "models.yaml").write_text("version: 2\n")
        (project / "main.tf").write_text("# provider\n")
        sql = project / "demo.sql"
        sql.write_text("-- é\n", encoding="utf-8")
        for n in range(MAX_PROJECT_FILES - 4):
            (project / f"macro{n}.sql").touch()
        size = sum(p.stat().st_size for p in project.iterdir())
        with sql.open("ab") as file:
            file.write(b" " * (MAX_PROJECT_BYTES - size))
        files = collect_artifact(work)
        self.assertEqual(len(files), MAX_PROJECT_FILES)
        self.assertEqual(sum(len(body.encode()) for body in files.values()), MAX_PROJECT_BYTES)
        replay = self.root / "replay"
        self.assertEqual(stage_submission(files, replay), replay / "elt")
        self.assertEqual(collect_artifact(replay), files)
        extra = project / "one_more.sql"
        extra.touch()
        with self.assertRaises(SubmissionViolation):
            collect_artifact(work)
        with self.assertRaises(ValueError):
            stage_submission(files | {"elt/one_more.sql": ""}, self.root / "too-many")
        extra.unlink()
        with sql.open("ab") as file:
            file.write(b" ")
        files["elt/demo.sql"] += " "
        with self.assertRaises(SubmissionViolation):
            collect_artifact(work)
        with self.assertRaisesRegex(ValueError, "size"):
            stage_submission(files, self.root / "too-big")

    def test_no_solution_or_scoring_information_in_runner_guidance(self):
        # A drift alarm alongside the pinned full-workspace digest. These strings
        # are never used to judge an agent's submitted code or task documents.
        for text in (
            GUIDE.read_text(),
            DESTINATION,
            *(
                agent_worker.duckdb_task_prompt(agent_feedback=feedback, swe=swe)
                for feedback in (True, False)
                for swe in (True, False)
            ),
        ):
            self.assertNotRegex(
                text.lower(),
                r"\b(reward|grader|grading|pass.rate|score|gold|"
                r"oracle|hidden|replay|answer.key|counterfactual|resampled|"
                r"select|insert|join|where|limit|group by|union|fixture_mart)\b",
            )
            self.assertNotIn("```", text)
        self.config["custom_api"]["config"]["tables"] = ["sentinel-do-not-render"]
        (self.installed / "config.yaml").write_text(yaml.safe_dump(self.config))
        (self.installed / "data_model.yaml").write_text("models: [sentinel-do-not-render]")
        target = self.root / "staged"
        stage_duckdb_input(self.installed, target, self.root / "storage")
        self.assertEqual(
            (target / "documentation/duckdb_start.md").read_bytes(), GUIDE.read_bytes()
        )

    def test_unreleased_hints_and_reserved_helper_names_cannot_enter_the_workspace(self):
        for name in (
            "documentation/hint.md",
            "solution.sql",
            "elt/extra.tf",
            "check_streams.py",
            "wait_for_job.py",
            "documentation/duckdb_start.md",
        ):
            with self.subTest(name=name):
                path = self.installed / name
                path.write_text("private hint")
                with self.assertRaisesRegex(ValueError, "differs from release"):
                    validate_input(self.settings, self.task)
                if name in ("check_streams.py", "wait_for_job.py", "documentation/duckdb_start.md"):
                    with self.assertRaisesRegex(ValueError, "conflict"):
                        stage_duckdb_input(self.installed, self.root / "out", self.root / "attempt")
                path.unlink()

    def test_supplied_files_are_protected_and_only_pipeline_code_is_submitted(self):
        target = self.root / "workspace"
        stage_duckdb_input(self.installed, target, self.root / "storage")
        baseline = public_snapshot(target, protect_provider=True)
        (target / "elt/custom.tf").write_text("# allowed pipeline source")

        def submit():
            return submission_artifact(target, baseline, swe=True, duckdb=True)

        self.assertEqual(set(submit()), {"elt/main.tf", "elt/custom.tf"})
        for name in (
            "elt/main.tf",
            "documentation/duckdb_start.md",
            "wait_for_job.py",
            "profiles.yml",
            "documentation/README.md",
            "data_model.yaml",
        ):
            with self.subTest(name=name):
                path = target / name
                original = path.read_bytes()
                path.write_bytes(b"changed")
                with self.assertRaises(SubmissionViolation):
                    submit()
                path.unlink()
                with self.assertRaises(SubmissionViolation):
                    submit()
                path.write_bytes(original)
        self.assertIn("elt/custom.tf", submit())
        with (target / "elt/main.tf").open("a") as provider:
            provider.write("\n# agent additions\n")
        self.assertIn("agent additions", submit()["elt/main.tf"])

    def test_preserve_destination_reference_and_advertise_local_dependency(self):
        docs = self.installed / "documentation"
        (docs / "destination_duckdb.md").write_text("Custom destination notes\n")
        (docs / "dbt_utils.md").write_text("Local package instructions\n")
        target = self.root / "staged"
        stage_duckdb_input(self.installed, target, self.root / "storage")
        guide = target / "documentation"
        self.assertIn("dbt_utils.md", (guide / "duckdb_start.md").read_text())
        self.assertEqual(
            (guide / "destination_duckdb.md").read_text(), "Custom destination notes\n"
        )

    def test_cloud_schema_directions_and_catalog_sizes_are_not_duckdb_requirements(self):
        docs = self.installed / "documentation"
        notes = docs / "README.md"
        requirement = "Report groups with 12 or more events. Preserve the label '12 real rows'."
        notes.write_text(
            duckdb_guide._CLOUD_INDEX
            + "\n# Example\n\n## Transformation specification\n\n"
            + requirement
            + "\n\n"
            + duckdb_guide._CLOUD_OUTPUT
            + "\n\n## Source tables\n\n### events\nSource table events of the sample database "
            "(42 real rows).\n- `id`: integer NOT NULL\n"
        )
        (docs / "destination_duckdb.md").write_text(duckdb_guide._OLD_DESTINATION)
        baseline = public_snapshot(self.installed)
        for feedback in (False, True):
            target = self.root / f"staged-{feedback}"
            stage_duckdb_input(
                self.installed, target, self.root / "storage", agent_feedback=feedback
            )
            staged = (target / "documentation/README.md").read_text()
            self.assertIn(requirement, staged)
            self.assertIn("`elt_models`", staged)
            self.assertIn(
                "Source table events of the sample database.\n- `id`: integer NOT NULL", staged
            )
            for fragment in ("42 real rows", "same database", "not count", "docs/RUNTIME_STATUS"):
                self.assertNotIn(fragment, staged)
            self.assertEqual(
                (target / "documentation/destination_duckdb.md").read_text(), DESTINATION
            )
        self.assertEqual(public_snapshot(self.installed), baseline)

    def test_ambiguous_warehouse_instructions_fail_before_inference(self):
        (self.installed / "documentation/README.md").write_text(
            "Build the models in the same database and schema\nthe raw source tables use."
        )
        with self.assertRaisesRegex(ValueError, "conflicting warehouse"):
            stage_duckdb_input(self.installed, self.root / "staged", self.root / "storage")

    def test_runtime_config_cannot_insert_hints_or_reassign_streams(self):
        path = self.installed / "config.yaml"
        config = yaml.safe_load(path.read_bytes())
        config["Airbyte"]["config"]["password"] = "new-scoped-password"
        config["duckdb"]["config"]["airbyte_directory"] = "/local/attempt"
        path.write_text(yaml.safe_dump(config))
        validate_input(self.settings, self.task)
        original = path.read_bytes()
        for section, key, value in (
            (None, "additional_notes", "extra guidance"),
            ("Airbyte", "hint", "extra guidance"),
            ("custom_api", "tables", ["users"]),
            ("custom_api", "sync_mode", "changed"),
            ("duckdb", "schema", "changed"),
        ):
            changed = yaml.safe_load(original)
            mapping = changed[section]["config"] if section else changed
            mapping[key] = value
            path.write_text(yaml.safe_dump(changed))
            with self.subTest(section=section, key=key), self.assertRaises(ValueError) as error:
                validate_input(self.settings, self.task)
            self.assertNotIn("new-scoped-password", str(error.exception))

    def test_detect_drift_before_worker_startup(self):
        for name in (
            "elt/main.tf",
            "documentation/README.md",
            "check_job_status.py",
            "schemas/users.csv",
        ):
            with self.subTest(name=name):
                installed = self.installed / name
                installed.write_text("different\n")
                with self.assertRaisesRegex(ValueError, "differs from release"):
                    validate_input(self.settings, self.task)
                shutil.copyfile(self.public / name, installed)
        (self.installed / "schemas/events.csv").unlink()
        with self.assertRaisesRegex(ValueError, "missing or empty schema"):
            validate_input(self.settings, self.task)

    def test_invalid_workspace_is_rejected_without_echoing_secrets(self):
        for field, value in (
            ("files_definition_id", "secret-fixture-value"),
            ("custom_api_definition_id", "00000000-0000-0000-0000-000000000000"),
            ("namespace_definition", "source"),
            ("server_url", "http://secret-fixture-value@localhost:7801"),
            ("server_url", "http://gateway:70000"),
            ("server_url", "airbyte"),
            ("server_url", "https://gateway/?password=secret-fixture-value"),
        ):
            with self.subTest(field=field):
                config = json.loads(json.dumps(self.config))
                config["Airbyte"]["config"][field] = value
                with self.assertRaises(ValueError) as error:
                    validate_duckdb_workspace(config, self.installed)
                self.assertNotIn("secret-fixture-value", str(error.exception))

    def test_streams_need_unique_names_and_installed_schema_files(self):
        self.config["custom_api"]["config"]["tables"].append("EVENTS")
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            validate_duckdb_workspace(self.config, self.installed)
        self.config["flat_files"] = [{"url": "missing table name"}]
        with self.assertRaisesRegex(ValueError, "invalid flat_files"):
            validate_duckdb_workspace(self.config, self.installed)

    def test_native_workers_share_the_prompt_and_swe_retains_the_state_footer(self):
        for feedback in (True, False):
            common = agent_worker.duckdb_task_prompt(agent_feedback=feedback)
            self.assertEqual("check_streams.py" in common, feedback)
            for value in (
                "duckdb_start.md",
                "configurations.streams",
                "elt/terraform.tfstate",
                "elt/main.tf",
                "--profiles-dir /workspace",
                "elt_models",
                "duckdb package",
            ):
                self.assertIn(value, common)
            for value in (
                "configuration.streams",
                "Do NOT wait",
                "in a new directory directly",
                "psql",
                "Databricks",
                "Snowflake",
                "sleep 60",
                "secret-fixture-value",
            ):
                self.assertNotIn(value, common)
            config = PROJECT_ROOT / "agents/SWE-agent/config/elt_fc.yaml"
            templates = yaml.safe_load(config.read_text())["agent"]["templates"]
            agent_worker.configure_swe_duckdb(templates, agent_feedback=feedback)
            self.assertTrue(templates["instance_template"].startswith(common))
            self.assertTrue(templates["instance_template"].endswith("bash-$"))
            for configure in (
                agent_worker.configure_claude_duckdb,
                agent_worker.configure_openhands_duckdb,
            ):
                upstream = SimpleNamespace(TASK_INSTRUCTION="stale")
                configure(upstream, {"agent_feedback": feedback, "duckdb_control_port": 12345})
                self.assertEqual(upstream.TASK_INSTRUCTION, common)


class SavedScoreTests(unittest.TestCase):
    @staticmethod
    def result(task="t", reward=0.5):
        model, renderer = MODELS["inkling"]
        return {
            "groups_discarded": 0,
            "model": model,
            "renderer": renderer,
            "agent": "swe",
            "tasks": 1,
            "rollouts": 1,
            "mean_reward": reward,
            "per_task": {task: [reward]},
        }

    def test_only_reuse_matching_completed_attempts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "inkling" / "t" / "summary.json"
            path.parent.mkdir(parents=True)
            result = self.result()
            path.write_text(json.dumps(result))
            with self.assertRaisesRegex(ValueError, "separate --output"):
                check_saved_scores(root, ["inkling"], "swe")
            check_saved_scores(root, ["inkling-mini"], "swe")
            result["agent_startup"] = startup_identity("swe", True)
            path.write_text(json.dumps(result))
            check_saved_scores(root, ["inkling"], "swe", True)
            for grader in ("duckdb_grader.py", "elt_bench_grader.py"):
                with self.subTest(grader=grader):
                    old = json.loads(json.dumps(result))
                    old["agent_startup"]["replay_sha256"][grader] = "old"
                    path.write_text(json.dumps(old))
                    with self.assertRaisesRegex(ValueError, "separate --output"):
                        check_saved_scores(root, ["inkling"], "swe", True)
            path.write_text(json.dumps(result))
            for agent, feedback in (("swe", False), ("claude", True)):
                with self.assertRaisesRegex(ValueError, "separate --output"):
                    check_saved_scores(root, ["inkling"], agent, feedback)
            with patch.object(agent_worker, "DUCKDB_TASK", "changed"):
                with self.assertRaisesRegex(ValueError, "separate --output"):
                    check_saved_scores(root, ["inkling"], "swe", True)
            self.assertEqual(json.loads(path.read_text()), result)
            path.write_text(json.dumps({"groups_discarded": 1}))
            check_saved_scores(root, ["inkling"], "swe", False)

    def test_running_launcher_detects_changes_to_the_guide_and_worker(self):
        first = startup_identity("swe")
        files = set(first["helpers_sha256"]) | set(first["replay_sha256"])
        files.update({"agent_worker.py", "terraform_evidence.py"})
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name in files:
                shutil.copyfile(Path(agent_worker.__file__).with_name(name), root / name)
            with patch("elt_environment.agent_startup.__file__", str(root / "agent_startup.py")):
                self.assertEqual(startup_identity("swe"), first)
                for name in ("duckdb_start.md", "agent_worker.py", "duckdb_grader.py"):
                    with self.subTest(name=name):
                        original = (root / name).read_bytes()
                        replacement = root / "replacement"
                        replacement.write_bytes(b"!" + original[1:])
                        replacement.replace(root / name)
                        self.assertNotEqual(startup_identity("swe"), first)
                        (root / name).write_bytes(original)
                        self.assertEqual(startup_identity("swe"), first)

    def test_reject_moved_or_inconsistent_completions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "inkling" / "t" / "summary.json"
            path.parent.mkdir(parents=True)
            valid = dict(self.result(), agent_startup=startup_identity("swe"))
            for changes in (
                {"model": MODELS["inkling-mini"][0]},
                {"renderer": "other"},
                {"tasks": 2},
                {"rollouts": 2},
                {"per_task": {"other": [0.5]}},
                {"per_task": {"t": [0.5], "other": [0.5]}},
                {"mean_reward": 1.0},
                {"mean_reward": -1.0, "per_task": {"t": [-1.0]}},
                {"mean_reward": 2.0, "per_task": {"t": [2.0]}},
                {"mean_reward": True, "per_task": {"t": [True]}},
                {"mean_reward": float("nan"), "per_task": {"t": [float("nan")]}},
            ):
                with self.subTest(changes=changes):
                    path.write_text(json.dumps(valid | changes))
                    with self.assertRaisesRegex(ValueError, "separate --output"):
                        check_saved_scores(root, ["inkling"], "swe")

    def test_checkpoints_are_scoped_to_selected_tasks_and_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("inkling/a", "inkling/b", "inkling/c", "inkling-mini/d", "smoke/e"):
                path = root / name / "summary.json"
                path.parent.mkdir(parents=True)
                task = path.parent.name
                result = dict(self.result(task, 0.0), agent_startup=startup_identity("swe"))
                if task == "b":
                    result = {"groups_discarded": 1, "rollouts": 0}
                path.write_text(json.dumps(result))
            self.assertEqual(
                check_saved_scores(root, ["inkling"], "swe", task_ids={"a", "b", "d", "e"}),
                [root / "inkling/a/summary.json"],
            )

    def test_missing_tasks_remain_unknown_even_when_all_observed_scores_pass(self):
        roster = ["a", "b", "c", "d"]
        empty = suite_statistics(roster, {})
        self.assertIsNone(empty["mean_reward"])
        self.assertEqual(empty["full_roster_mean_bounds"], {"lower": 0.0, "upper": 1.0})
        one = suite_statistics(roster, {"a": 1.0})
        self.assertEqual(one["mean_reward"], 1.0)
        self.assertEqual(one["coverage"], 0.25)
        self.assertEqual(one["missing_tasks"], ["b", "c", "d"])
        self.assertEqual(one["full_roster_mean_bounds"], {"lower": 0.25, "upper": 1.0})
        all_results = suite_statistics(roster, {"a": 1.0, "b": 0.5, "c": 0.0, "d": 1.0})
        self.assertEqual(all_results["coverage"], 1.0)
        self.assertEqual(all_results["full_passes"], 2)
        self.assertEqual(all_results["full_roster_mean_bounds"], {"lower": 0.625, "upper": 0.625})
        for invalid in ([], ["a", "a"], ["b"]):
            with self.subTest(roster=invalid), self.assertRaises(ValueError):
                suite_statistics(invalid, {"a": 1.0})


class RexReadinessTests(unittest.TestCase):
    def test_unknown_or_uninspectable_version_uses_native_start(self):
        original = AsyncMock()
        cls = SimpleNamespace(start=original)
        for source in ("unknown", OSError()):
            with patch.object(swe_rex_server.inspect, "getsource", side_effect=[source]):
                self.assertFalse(swe_rex_server.configure_session(cls))
                self.assertIs(cls.start, original)

    def test_delay_changes_only_after_native_ready_and_with_echo_disabled(self):
        for echo in (True, False, None, OSError("no PTY")):
            getecho = (
                Mock(side_effect=echo) if isinstance(echo, OSError) else Mock(return_value=echo)
            )
            shell = SimpleNamespace(delaybeforesend=0.05, getecho=getecho)
            session = SimpleNamespace(shell=shell)

            async def original(instance):
                self.assertEqual(instance.shell.delaybeforesend, 0.05)
                return "ready"

            cls = SimpleNamespace(start=original)
            sha = hashlib.sha256(b"known").hexdigest()
            with (
                patch.object(swe_rex_server.inspect, "getsource", return_value="known"),
                patch.object(swe_rex_server, "START_SHA256", sha),
            ):
                self.assertTrue(swe_rex_server.configure_session(cls))
            self.assertEqual(asyncio.run(cls.start(session)), "ready")
            self.assertEqual(shell.delaybeforesend, None if echo is False else 0.05)


if __name__ == "__main__":
    unittest.main()
