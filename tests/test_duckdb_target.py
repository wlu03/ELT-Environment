import fcntl
import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from urllib.error import HTTPError

import yaml
from task_fixtures import write_bundle

from elt_environment.airbyte_runtime import ReplayAirbyteClient, airbyte_lease
from elt_environment.agent_worker import (
    configure_claude_duckdb, configure_codex_duckdb, configure_swe_duckdb, duckdb_task_prompt, start_duckdb_host_solver,
)
from elt_environment.duckdb_grader import (
    DbtReplayError, fresh_storage, invalid_s3_stream, missing_required_streams,
    offline_warehouse, run_dbt, sandbox, settle_jobs, stage_submission,
)
from elt_environment.duckdb_target import stage_duckdb_input
from elt_environment.elt_bench_grader import (
    development_sync_statuses, prepare_dbt_packages, replay, replay_connections, replay_rows,
    wait_for_airbyte_slot,
)
from elt_environment.grading import GraderConfig, grade_artifact
from elt_environment.outcomes import DiscardGroup
from elt_environment.runner import (
    PROJECT_ROOT, AgentConfig, AgentSession, SubmissionViolation, agent_image, public_snapshot,
    submission_artifact, validate_input,
)
from elt_environment.tasks import discover_tasks
from elt_taskgen.runtime.airbyte import (
    AirbyteError, AirbyteSyncConflict, AirbyteSyncFailure, AirbyteSyncReceipt,
)
from elt_taskgen.runtime.source_environment import SourceEnvironment


CONNECTOR = "457da65e-d465-4e75-8afd-2ad38ed7ed0e"
WORKSPACE = "25493451-6d20-4747-965b-d1409299bdea"


def duckdb_task(bundle: Path) -> Path:
    public = write_bundle(bundle)
    (public / "config.yaml").write_text(yaml.safe_dump({
        "duckdb": {"config": {"definition_id": CONNECTOR, "schema": "raw"}},
        "Airbyte": {"config": {
            "workspace_id": WORKSPACE, "server_url": "http://gateway/api/public/v1/",
            "username": "scoped", "password": "example-dev-password",
        }},
    }))
    return public


class AirbyteRetryTests(unittest.TestCase):
    def test_generated_and_reference_replays_share_the_same_lock(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            reference = root / "elt-bench-100"
            reference.mkdir()
            name = "elt-bench-grading.lock"
            with patch("elt_environment.airbyte_runtime.LOCAL_AIRBYTE_ROOT", root):
                with airbyte_lease(name, reference), (root / name).open("a") as contender:
                    with self.assertRaises(BlockingIOError):
                        fcntl.flock(contender, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with airbyte_lease(name, root):
                    self.assertFalse((reference / name).exists())

    def test_replays_read_after_airbyte_timeout(self):
        opener = Mock(side_effect=[TimeoutError(), BytesIO(b'{"status":"succeeded"}')])
        client = ReplayAirbyteClient("http://airbyte/api/public/v1", bearer_token="test", opener=opener)
        with patch("elt_environment.airbyte_runtime.time.sleep") as sleep:
            self.assertEqual(client.job_status(100), "succeeded")
        self.assertEqual(opener.call_count, 2)
        sleep.assert_called_once_with(1)

    def test_post_and_authorization_errors_are_not_retried(self):
        for method, error in (
            ("POST", TimeoutError()),
            ("GET", HTTPError("http://airbyte", 403, "Forbidden", {}, None)),
        ):
            with self.subTest(method=method):
                opener = Mock(side_effect=error)
                client = ReplayAirbyteClient("http://airbyte", bearer_token="test", opener=opener)
                with self.assertRaises(AirbyteError):
                    client.request(method, "workspaces")
                opener.assert_called_once()

    def test_delete_accepts_workspace_already_removed_after_timeout(self):
        opener = Mock(side_effect=[
            TimeoutError(), HTTPError("http://airbyte", 404, "Missing", {}, None),
        ])
        client = ReplayAirbyteClient("http://airbyte", bearer_token="test", opener=opener)
        with patch("elt_environment.airbyte_runtime.time.sleep"):
            client.delete_workspace(WORKSPACE)
        self.assertEqual(opener.call_count, 2)


class DuckDBTargetTests(unittest.TestCase):
    def test_development_sync_evidence_is_scoped_to_gateway_jobs_and_connections(self):
        client = Mock()
        client.job_status.side_effect = ["succeeded", "failed"]
        client.request.return_value = {"attempts": []}
        with tempfile.TemporaryDirectory() as directory:
            receipt = Path(directory) / "development-syncs.json"
            receipt.write_text(json.dumps({"10": "first", "8": "first", "11": "second", "12": "other"}))
            statuses = development_sync_statuses(client, receipt, ["first", "second", "third"])
        self.assertEqual(statuses, {"first": "succeeded", "second": "failed", "third": "not_started"})
        self.assertEqual([call.args for call in client.job_status.call_args_list], [(10,), (11,)])

    def test_benchmark_replay_cannot_award_el_for_an_unstarted_development_sync(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            public = duckdb_task(root / "bundle")
            evaluation, gold = root / "evaluation", root / "gold"
            evaluation.mkdir()
            gold.mkdir()
            (evaluation / "table.json").write_text('{"t": {"stream": 1}}')
            (gold / "mart.csv").write_text("key\n1\n")
            runtime = {
                "release_dir": str(root / "bundle"), "task_id": "t", "definition_id": CONNECTOR,
                "evaluation": str(evaluation), "gold": str(gold),
                "development_receipt": str(root / "development-syncs.json"),
            }
            Path(runtime["development_receipt"]).write_text("{}")
            request = {"release_dir": runtime["release_dir"], "task_id": "t", "destination": "duckdb"}
            with (
                patch("elt_environment.elt_bench_grader.read_task",
                      return_value=SimpleNamespace(public_dir=public, destination="duckdb")),
                patch("elt_environment.elt_bench_grader.registered_submission",
                      return_value=(root / "store", {"connection": {}}, ["connection"])),
                patch("elt_environment.elt_bench_grader.replay_rows") as replay_rows,
            ):
                result = replay(request, runtime, Mock(), root)
            self.assertTrue(result["label_valid"])
            self.assertEqual(result["reward"], 0.0)
            self.assertEqual(result["metrics"]["el_incomplete_development_sync"], 1.0)
            replay_rows.assert_not_called()


    def test_new_docker_paths_preserve_loaded_files_and_restore_on_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = Path(tmp) / "elt-duckdb-test"
            store.mkdir()
            (store / "development").write_text("old")
            areas = set()
            for value in ("one", "two", "three"):
                with fresh_storage(store):
                    self.assertEqual(list(store.iterdir()), [])
                    db = store / "warehouse.duckdb"
                    wal = store / "warehouse.duckdb.wal"
                    db.write_text(value)
                    wal.write_text("transactions")
                    inode = db.stat().st_ino
                    with self.assertRaisesRegex(RuntimeError, "interrupted"):
                        with offline_warehouse(store) as mounted:
                            self.assertFalse(store.exists())
                            self.assertNotIn(mounted, areas)
                            areas.add(mounted)
                            self.assertEqual((mounted / db.name).stat().st_ino, inode)
                            self.assertEqual((mounted / wal.name).read_text(), "transactions")
                            raise RuntimeError("interrupted")
                    self.assertEqual(db.read_text(), value)
                    self.assertFalse(mounted.exists())
            self.assertEqual(list(Path(tmp).iterdir()), [store])

    def test_offline_replay_rejects_unexpected_writer(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = Path(tmp) / "warehouse"
            store.mkdir()
            with self.assertRaisesRegex(DbtReplayError, "Unexpected writer"):
                with offline_warehouse(store):
                    store.mkdir()
                    (store / "external").write_text("do not replace")
            self.assertEqual((store / "external").read_text(), "do not replace")

    def test_successful_auto_remove_skips_redundant_docker_call(self):
        success = subprocess.CompletedProcess([], 0, "", "")
        with patch("elt_environment.duckdb_grader.subprocess.run", return_value=success) as run:
            sandbox(Path("/example"), "python", "-V")
            run.assert_called_once()
            self.assertIn("--rm", run.call_args.args[0])
            run.reset_mock()
            run.side_effect = [subprocess.TimeoutExpired("docker", 1), success]
            with self.assertRaises(subprocess.TimeoutExpired):
                sandbox(Path("/example"), "python", "-V")
            self.assertEqual(run.call_count, 2)
            self.assertEqual(run.call_args.args[0][:3], ["docker", "rm", "-f"])
            start = run.call_args_list[0].args[0]
            self.assertEqual(run.call_args.args[0][-1], start[start.index("--name") + 1])

    def test_openhands_duckdb_image_matches_the_versioned_worker(self):
        self.assertEqual(agent_image(AgentConfig(agent="openhands"), "duckdb"), "elt-openhands-duckdb:1.66.0")
        self.assertEqual(agent_image(AgentConfig(agent="openhands", image="custom"), "duckdb"), "custom")

    def test_memory_retry_uses_a_clean_load_and_never_grades_partial_replay(self):
        oom = subprocess.CompletedProcess([], 1, json.dumps({
            "info": {"name": "RunResultError", "level": "error"},
            "data": {"msg": "Out of Memory Error: failed to pin block of size 256.0 KiB"},
        }), "")
        ok = subprocess.CompletedProcess([], 0, "", "")
        for rows, reload_rows, dbt_results, limits, succeeds in (
            (1, 1, [oom, ok], [2, 5], True),
            (1, 1, [oom, oom], [2, 5], False),
            (1, 0, [oom], [2], False),
            (50_000_000, None, [oom], [5], False),
            (1, None, [subprocess.CompletedProcess([], 137, "", "")], [2], False),
        ):
            with self.subTest(rows=rows, reload_rows=reload_rows, limits=limits, succeeds=succeeds), \
                    tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                public = duckdb_task(root / "bundle")
                (root / "store").mkdir()
                (root / "table.json").write_text(json.dumps({"t": {"stream": rows}}))
                (root / "mart.csv").write_text("key\n1\n")
                request = {"release_dir": str(root / "bundle"), "task_id": "t", "destination": "duckdb",
                           "files": {"elt/dbt_project.yml": "name: test"}}
                runtime = {**request, "definition_id": CONNECTOR, "evaluation": str(root),
                           "gold": str(root), "development_receipt": str(root / "development.json")}
                with (
                    patch("elt_environment.elt_bench_grader.read_task",
                          return_value=SimpleNamespace(public_dir=public, destination="duckdb")),
                    patch("elt_environment.elt_bench_grader.registered_submission",
                          return_value=(root / "store", {"connection": {}}, ["connection"])),
                    patch("elt_environment.elt_bench_grader.development_sync_statuses",
                          return_value={"connection": "succeeded"}),
                    patch("elt_environment.elt_bench_grader.replay_rows",
                          side_effect=[{"stream": rows}, {"stream": reload_rows}]) as load,
                    patch("elt_environment.duckdb_grader.sandbox", side_effect=dbt_results) as dbt,
                    patch("elt_environment.elt_bench_grader.compare_marts",
                          return_value={"mart": {"match": True}}) as compare,
                    patch("sys.stderr"),
                ):
                    if succeeds:
                        self.assertEqual(replay(request, runtime, Mock(), root)["reward"], 1.0)
                        compare.assert_called_once()
                    else:
                        with self.assertRaises(DbtReplayError):
                            replay(request, runtime, Mock(), root)
                        compare.assert_not_called()
                self.assertEqual([c.kwargs["memory_gb"] for c in dbt.call_args_list], limits)
                self.assertEqual(load.call_count, 1 if reload_rows is None else 2)

    def test_duckdb_replaces_the_swe_bulk_sync_steps(self):
        path = PROJECT_ROOT / "agents/SWE-agent/config/elt_fc.yaml"
        templates = yaml.safe_load(path.read_text())["agent"]["templates"]
        original = templates["instance_template"]
        configure_swe_duckdb(templates)
        rewritten = templates["instance_template"]
        self.assertIn("{{working_dir}}", rewritten)
        self.assertIn("{{open_file}}", rewritten)
        self.assertIn("submit tool", rewritten)
        self.assertIn("trigger a sync for each applied connection_id", original)
        self.assertIn("python check_job_status.py", original)
        self.assertNotIn("check_job_status.py", rewritten)
        self.assertNotIn("Snowflake", rewritten)
        self.assertIn("/workspace/wait_for_job.py", rewritten)
        self.assertNotIn("Trigger All Sync Jobs", rewritten)
        self.assertNotIn("Airbyte API along with the retrieved connection IDs to trigger all jobs", rewritten)
        self.assertIn("before triggering the next sync", rewritten)
        self.assertIn("Start dbt only after all syncs succeed", rewritten)

    def test_benchmark_replay_waits_for_another_sync_between_retries(self):
        client = Mock()
        client.request.side_effect = [{"data": [{"jobId": 12}]}] + [{"data": []}] * 3
        with patch("elt_environment.elt_bench_grader.time.sleep") as sleep:
            wait_for_airbyte_slot(client)
        sleep.assert_called_once_with(5)
        first_query = client.request.call_args_list[0].args[1]
        self.assertIn("status=incomplete", first_query)
        self.assertEqual(client.request.call_count, 4)

    def test_busy_airbyte_worker_does_not_discard_the_submission(self):
        client = Mock()
        client.request.return_value = {"data": [{"jobId": 12}]}
        with (
            patch("elt_environment.elt_bench_grader.time.monotonic", side_effect=[0, 120]),
            patch("elt_environment.elt_bench_grader.sys.stderr"),
        ):
            wait_for_airbyte_slot(client)
        client.request.assert_called_once()

    def test_development_job_settles_after_airbyte_retry(self):
        client = Mock()
        client.request.return_value = {"data": [{"jobId": 42, "status": "incomplete"}]}
        client.job_status.side_effect = ["incomplete", "running", "succeeded"]
        with patch("elt_environment.duckdb_grader.time.sleep"):
            settle_jobs(client, ["connection"])
        self.assertEqual([call.args for call in client.job_status.call_args_list], [(42,)] * 3)

    def test_cancel_stops_retrying_workspace_jobs_before_replay(self):
        client = Mock()
        client.request.return_value = {"data": [
            {"jobId": 41, "status": "succeeded"}, {"jobId": 42, "status": "incomplete"},
        ]}
        client.job_status.side_effect = ["incomplete", "cancelled"]
        with patch("elt_environment.duckdb_grader.time.sleep") as sleep:
            settle_jobs(client, ["connection"], cancel=True)
        client.request.assert_called_with("DELETE", "jobs/42")
        self.assertEqual(client.request.call_count, 2)
        sleep.assert_called_once_with(3)

    def test_conflicted_replay_restarts_all_connections_with_empty_storage(self):
        client = Mock()
        client.request.return_value = {"data": []}
        attempted = []
        with tempfile.TemporaryDirectory() as scratch:
            store = Path(scratch) / "attempt"
            store.mkdir()
            warehouse = store / "warehouse.duckdb"
            warehouse.write_text("development")

            def trigger(connections, **kwargs):
                connection, = connections
                attempted.append(connection)
                if connection == "first":
                    self.assertFalse(warehouse.exists())
                    warehouse.write_text("first replay")
                elif len(attempted) == 2:
                    warehouse.write_text("conflicting job")
                    raise AirbyteSyncConflict("sync already running")
                else:
                    self.assertEqual(warehouse.read_text(), "first replay")
                return AirbyteSyncReceipt({connection: len(attempted)}, {connection: "succeeded"})

            client.trigger_and_wait_receipt.side_effect = trigger
            with (
                patch("elt_environment.elt_bench_grader.settle_jobs") as settle,
                patch("elt_environment.elt_bench_grader.time.sleep"),
                patch("elt_environment.elt_bench_grader.sys.stderr"),
            ):
                replay_connections(client, ["first", "second"], ["first", "second"], store)
            self.assertEqual(settle.call_count, 2)
            self.assertEqual(attempted, ["first", "second", "first", "second"])

    def test_row_count_mismatch_after_airbyte_retry_gets_a_clean_replay(self):
        client = Mock()
        client.request.return_value = {"attempts": [{"attempt": {"status": "failed"}}]}
        with tempfile.TemporaryDirectory() as directory:
            store = Path(directory)
            (store / "warehouse.duckdb").touch()
            with (
                patch("elt_environment.elt_bench_grader.replay_connections",
                      side_effect=[[21], [22]]) as replay,
                patch("elt_environment.elt_bench_grader.warehouse_rows",
                      side_effect=[{"stream": 150}, {"stream": 100}]) as reads,
                patch("elt_environment.elt_bench_grader.sys.stderr"),
            ):
                actual = replay_rows(client, ["connection"], ["connection"], store,
                                     "main", {"stream": 100})
        self.assertEqual(actual, {"stream": 100})
        mounts = {call.args[0] for call in reads.call_args_list}
        self.assertNotIn(store, mounts)
        self.assertEqual(len(mounts), 2)
        self.assertEqual(replay.call_count, 2)
        client.request.assert_called_once_with("POST", "../../v1/jobs/get", {"id": 21})

    def test_hidden_dbt_preserves_model_failures_and_flags_runtime_failures(self):
        for returncode, event, data, status in (
            (0, None, {}, "success"),
            (1, "RunResultError", {"msg": "Catalog Error: table is missing"}, "model_error"),
            (2, "MainEncounteredError", {"exc": "Compilation Error\n  Invalid ref"}, "project_error"),
            (2, "MainEncounteredError", {"exc": "Runtime Error\n  Could not find profile named 'bad'"},
             "project_error"),
            (1, "RunResultError", {"msg": "IO Error: Could not set lock on file"}, "grader_error"),
            (1, "RunResultError", {"msg": "Out of Memory Error: failed to pin block of size 256.0 KiB"},
             "grader_error"),
            (2, "MainEncounteredError", {"exc": 'IO Error: could not read "/duckdb/warehouse.duckdb"'},
             "grader_error"),
            (137, None, {}, "grader_error"),
        ):
            with self.subTest(returncode=returncode, status=status):
                stdout = json.dumps({"info": {"level": "error", "name": event}, "data": data}) if event else ""
                result = subprocess.CompletedProcess([], returncode, stdout, "")
                with patch("elt_environment.duckdb_grader.sandbox", return_value=result), patch(
                    "elt_environment.duckdb_grader.sys.stderr"
                ) as stderr:
                    root = Path("/tmp/submission")
                    if status == "grader_error":
                        with self.assertRaises(DbtReplayError):
                            run_dbt(Path("/tmp/db"), root, root / "elt", "primary")
                    else:
                        run_dbt(Path("/tmp/db"), root, root / "elt", "primary")
                log = json.loads(stderr.write.call_args_list[0].args[0])
                self.assertEqual(log["status"], status)
                self.assertEqual(log["population"], "primary")
                self.assertEqual(log["stdout"], stdout)

    def test_hidden_dbt_timeout_makes_replay_unscorable_and_keeps_output(self):
        timeout = subprocess.TimeoutExpired(["dbt"], 240, output=b"dbt startup")
        with patch("elt_environment.duckdb_grader.sandbox", side_effect=timeout), patch(
            "elt_environment.duckdb_grader.sys.stderr"
        ) as stderr:
            root = Path("/tmp/submission")
            with self.assertRaises(DbtReplayError):
                run_dbt(Path("/tmp/db"), root, root / "elt", "stress")
        log = json.loads(stderr.write.call_args_list[0].args[0])
        self.assertEqual(log["status"], "grader_error")
        self.assertEqual(log["stdout"], "dbt startup")

    def test_hidden_dbt_diagnostics_survive_grading_without_leaving_private_requests(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            duckdb_task(root / "bundle")
            task, = discover_tasks(root / "bundle")
            response = json.dumps({"label_valid": False, "reason_code": "duckdb_dbt_replay_failed"})
            config = GraderConfig(root / "attempts", (
                sys.executable, "-c",
                "import sys; print('private dbt error', file=sys.stderr); "
                f"print({response!r})",
            ))
            self.assertEqual(grade_artifact(task, {}, config), DiscardGroup("duckdb_dbt_replay_failed"))
            log, = (config.attempts_root / "diagnostics").iterdir()
            self.assertEqual(log.read_text(), "private dbt error\n")
            self.assertEqual(stat.S_IMODE(log.stat().st_mode), 0o600)
            self.assertEqual(list(config.attempts_root.iterdir()), [log.parent])

    def test_discover_and_validate_swe_task(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            duckdb_task(root)
            task, = discover_tasks(root)
            self.assertEqual(task.destination, "duckdb")
            config = AgentConfig(agent="swe", inputs_root=str(root / "public"), duckdb_local_root=str(root))
            validate_input(config, task)
            self.assertEqual(agent_image(config, task.destination), "elt-swe-duckdb")
            claude = AgentConfig(agent="claude", inputs_root=str(root / "public"),
                                 duckdb_local_root=str(root), duckdb_control_port=12345)
            claude.validate()
            validate_input(claude, task)
            self.assertEqual(agent_image(claude, task.destination), "elt-claude-duckdb")
            with self.assertRaisesRegex(ValueError, "private control relay"):
                validate_input(AgentConfig(agent="claude", inputs_root=str(root / "public"),
                                           duckdb_local_root=str(root)), task)
            with self.assertRaisesRegex(ValueError, "duckdb_local_root"):
                validate_input(AgentConfig(agent="swe", inputs_root=str(root / "public")), task)
            for agent in ("codex", "spider"):
                with self.subTest(agent=agent):
                    host = AgentConfig(agent=agent, inputs_root=str(root / "public"), duckdb_local_root=str(root))
                    host.validate()
                    validate_input(host, task)
                    self.assertEqual(agent_image(host, task.destination), "elt-swe-duckdb")
            settings = task.public_dir / "config.yaml"
            settings.write_text(settings.read_text().replace(WORKSPACE, "development-template"))
            with self.assertRaisesRegex(ValueError, "scoped Airbyte development workspace"):
                validate_input(config, task)

    def test_codex_duckdb_uses_the_attempt_storage_on_an_internal_network(self):
        upstream = SimpleNamespace(TASK_INSTRUCTION="7. Trigger all jobs\n8. Monitor them\n")
        spec = {"network": "private-solver", "image": "elt-swe-duckdb", "duckdb_storage": "/test/duckdb"}
        configure_codex_duckdb(upstream, spec)
        self.assertEqual(upstream.get_destination("duckdb").display_name, "DuckDB")
        self.assertEqual(upstream.prepare_destination("duckdb", Path("fixture"), None), "elt_models")
        self.assertIn("before triggering the next sync", upstream.TASK_INSTRUCTION)
        self.assertEqual(upstream.TASK_INSTRUCTION, duckdb_task_prompt())
        self.assertIn("under /workspace/elt", upstream.TASK_INSTRUCTION)
        with tempfile.TemporaryDirectory() as directory, patch(
            "elt_environment.agent_worker.subprocess.check_output", return_value="true\n",
        ) as inspect, patch("elt_environment.agent_worker.subprocess.run") as run:
            workspace = Path(directory)
            upstream.ensure_container("attempt-solver", workspace)
            self.assertEqual(inspect.call_args.args[0][-1], "private-solver")
            command = run.call_args.args[0]
            self.assertEqual([command[i + 1] for i, flag in enumerate(command) if flag == "-v"],
                             [f"{workspace.resolve()}:/workspace", "/test/duckdb:/duckdb"])
            self.assertIn("--pull=never", command)
            self.assertIn("--read-only", command)
            self.assertNotIn("--env", command)

    def test_duckdb_host_solver_rejects_a_non_internal_network(self):
        with patch("elt_environment.agent_worker.subprocess.check_output", return_value="false\n"), patch(
            "elt_environment.agent_worker.subprocess.run",
        ) as run, self.assertRaisesRegex(ValueError, "private solver network"):
            start_duckdb_host_solver({"network": "public"}, "attempt-solver", Path("workspace"))
        run.assert_not_called()

    def test_claude_duckdb_uses_the_scoped_relay_and_attempt_mounts(self):
        upstream = SimpleNamespace(
            TASK_INSTRUCTION=("7. Trigger Sync Jobs with a delay. Do NOT wait for a job.\n"
                              "Set up dbt. When you need to connect to Databricks, use OAuth. "
                              "See databricks_authentication.md for the required configuration details."),
            CONTAINER_ENV_FIXED={"DISABLE_TELEMETRY": "1"},
        )
        spec = {"model_relay_name": "attempt-model", "model_bridge_port": 8800,
                "image": "elt-claude-duckdb", "network": "private-solver", "duckdb_storage": "/test/duckdb"}
        configure_claude_duckdb(upstream, spec)
        self.assertNotIn("Do NOT wait", upstream.TASK_INSTRUCTION)
        self.assertNotIn("databricks_authentication.md", upstream.TASK_INSTRUCTION)
        self.assertIn("before triggering the next sync", upstream.TASK_INSTRUCTION)
        self.assertEqual(upstream.get_destination("duckdb").display_name, "DuckDB")
        with tempfile.TemporaryDirectory() as workspace, patch("elt_environment.agent_worker.subprocess.run") as run:
            upstream.ensure_container("attempt-solver", Path(workspace))
        relay, connect, solver = (call.args[0] for call in run.call_args_list)
        self.assertIn("bridge", relay)
        self.assertEqual(connect, ["docker", "network", "connect", "--alias", "elt-model",
                                   "private-solver", "attempt-model"])
        self.assertIn("--read-only", solver)
        self.assertIn(f"{Path(workspace).resolve()}:/workspace", solver)
        self.assertIn("/test/duckdb:/duckdb", solver)
        self.assertNotIn("bridge", solver)
        self.assertNotIn("--publish", solver)

    def test_snapshot_preparation_gives_each_attempt_a_distinct_airbyte_path(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            source = duckdb_task(root)
            original = (source / "config.yaml").read_bytes()
            (source / "snowflake_credential.json").write_text("{}")
            for name in ("attempt-a", "attempt-b"):
                target = root / "staged" / name
                storage = root / "local" / name
                stage_duckdb_input(source, target, storage)
                config = yaml.safe_load((target / "config.yaml").read_text())
                self.assertEqual(config["duckdb"]["config"], {
                    "definition_id": CONNECTOR,
                    "destination_path": f"/local/{name}/warehouse.duckdb",
                    "schema": "raw",
                })
                self.assertEqual(config["Airbyte"]["config"]["workspace_id"], WORKSPACE)
                profile = yaml.safe_load((target / "profiles.yml").read_text())
                self.assertEqual(profile["elt_environment"]["outputs"]["development"], {
                    "type": "duckdb", "path": "/duckdb/warehouse.duckdb", "schema": "elt_models", "threads": 1,
                })
                self.assertFalse((target / "snowflake_credential.json").exists())
            self.assertEqual((source / "config.yaml").read_bytes(), original)

    def test_stage_keeps_the_airbyte_storage_namespace(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            source = duckdb_task(root)
            config = yaml.safe_load((source / "config.yaml").read_text())
            config["duckdb"]["config"]["airbyte_directory"] = "/local/elt-bench-100"
            (source / "config.yaml").write_text(yaml.safe_dump(config))
            stage_duckdb_input(source, root / "staged", root / "attempt")
            staged = yaml.safe_load((root / "staged" / "config.yaml").read_text())
            self.assertEqual(staged["duckdb"]["config"]["destination_path"],
                             "/local/elt-bench-100/attempt/warehouse.duckdb")

    def test_stage_supplies_postgres_connector_blocks_without_overriding_explicit_values(self):
        defaults = {
            "ssl_mode": {"disable": {}},
            "tunnel_method": {"no_tunnel": {}},
            "replication_method": {"detect_changes_with_xmin_system_column": {}},
        }
        explicit = {
            "ssl_mode": {"require": {}},
            "tunnel_method": {"password_authentication": {"tunnel_host": "fixture"}},
            "replication_method": {"scan_changes_with_user_defined_cursor": {}},
        }
        for postgres in ({}, explicit):
            with self.subTest(postgres=postgres), tempfile.TemporaryDirectory() as scratch:
                root = Path(scratch)
                source = duckdb_task(root)
                config_path = source / "config.yaml"
                config = yaml.safe_load(config_path.read_text())
                config["postgres"] = {"config": {"tables": ["customers"], **postgres}}
                original = yaml.safe_dump(config)
                config_path.write_text(original)
                target = root / "staged"
                stage_duckdb_input(source, target, root / "attempt")
                staged = yaml.safe_load((target / "config.yaml").read_text())
                self.assertEqual(staged["postgres"]["config"], {
                    "tables": ["customers"], **defaults, **postgres,
                })
                self.assertEqual(config_path.read_text(), original)

    def test_feedback_checks_only_configured_and_applied_streams(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            source = duckdb_task(root)
            config_path = source / "config.yaml"
            config = yaml.safe_load(config_path.read_text())
            config.update(
                postgres={"config": {"tables": ["customers"]}},
                mongodb={"config": {"tables": ["settings"]}},
                custom_api={"config": {"tables": ["invoices"]}},
                flat_files=[{"table": "payments"}],
                aws_s3={"data": [{"table": "items"}]},
            )
            config_path.write_text(yaml.safe_dump(config))
            target = root / "staged"
            stage_duckdb_input(source, root / "baseline", root / "attempt")
            self.assertFalse((root / "baseline" / "check_streams.py").exists())
            staged = yaml.safe_load((root / "baseline/config.yaml").read_text())
            self.assertEqual(staged["postgres"]["config"]["ssl_mode"], {"disable": {}})
            self.assertNotIn("ssl_mode", yaml.safe_load(config_path.read_text())["postgres"]["config"])
            stage_duckdb_input(source, target, root / "attempt", agent_feedback=True)
            self.assertIn("check_streams.py", public_snapshot(target))
            state = target / "elt" / "terraform.tfstate"
            state.parent.mkdir(exist_ok=True)
            state.write_text(json.dumps({"resources": [{
                "type": "airbyte_connection",
                "instances": [{"attributes": {"configurations": {"streams": [
                    {"name": "Customers"}, {"name": "invoices"}, {"name": "items"},
                ]}}}],
            }, {
                "type": "airbyte_source",
                "instances": [{"attributes": {"configurations": {"streams": [{"name": "payments"}]}}}],
            }]}))
            result = subprocess.run([sys.executable, str(target / "check_streams.py")],
                                    capture_output=True, text=True, check=False)
            self.assertEqual(result.returncode, 1)
            self.assertEqual(result.stderr.strip(), "Missing streams in applied connections: payments, settings")

    def test_destination_does_not_mix_warehouse_configs(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            config = duckdb_task(root) / "config.yaml"
            with config.open("a") as output:
                output.write("snowflake: {config: {database: dev}}\n")
            with self.assertRaisesRegex(ValueError, "single destination"):
                discover_tasks(root)

    def test_hidden_project_uses_trusted_profile_and_rejects_unsafe_paths(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            project = stage_submission({"elt/dbt_project.yml": "profile: elt_environment"}, root)
            self.assertEqual(project, root / "elt")
            self.assertTrue((root / "profiles.yml").is_file())
            for path in ("elt/../outside.sql", "elt/profiles.yml", "other/dbt_project.yml"):
                with self.subTest(path=path), self.assertRaisesRegex(ValueError, "submission path"):
                    stage_submission({path: ""}, root)

    def test_declared_local_package_does_not_count_as_a_second_project(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            files = {
                "elt/dbt_project.yml": "name: pipeline\nprofile: elt_environment\n",
                "elt/packages.yml": "packages:\n  - local: local_packages/dbt_utils\n",
                "elt/local_packages/dbt_utils/dbt_project.yml": "name: dbt_utils\n",
            }
            project = stage_submission(files, root)
            self.assertEqual(project, root / "elt")
            self.assertTrue(prepare_dbt_packages(root, project, None))
            self.assertEqual(yaml.safe_load((project / "packages.yml").read_text()), {
                "packages": [{"local": "local_packages/dbt_utils"}],
            })
            files["elt/independent/dbt_project.yml"] = "name: independent\n"
            self.assertIsNone(stage_submission(files, root / "ambiguous"))

    def test_offline_dbt_utils_is_restored_only_when_declared(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            package = root / "package"
            (package / "macros").mkdir(parents=True)
            (package / "dbt_project.yml").write_text("name: dbt_utils\nversion: '1.3.0'\n")
            (package / "LICENSE").write_text("test license\n")
            staged = root / "submission"
            project = stage_submission({"elt/dbt_project.yml": "name: pipeline\n"}, staged)
            self.assertFalse(prepare_dbt_packages(staged, project, package))
            self.assertFalse((staged / "vendor").exists())
            (project / "dependencies.yml").write_text(
                "packages:\n  - local: /workspace/vendor/dbt_utils\n",
            )
            self.assertTrue(prepare_dbt_packages(staged, project, package))
            self.assertTrue((staged / "vendor/dbt_utils/dbt_project.yml").is_file())
            self.assertEqual(yaml.safe_load((project / "dependencies.yml").read_text()), {
                "packages": [{"local": "../vendor/dbt_utils"}],
            })

    def test_copy_of_declared_offline_package_does_not_hide_the_pipeline(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            project = stage_submission({
                "elt/dbt_project.yml": "name: pipeline\n",
                "elt/packages.yml": "packages:\n  - local: /workspace/vendor/dbt_utils\n",
                "elt/packages/dbt_utils/dbt_project.yml": "name: dbt_utils\n",
            }, root)
            self.assertEqual(project, root / "elt")

    def test_real_swe_submit_does_not_invalidate_duckdb_pipeline(self):
        submit = Path(__file__).resolve().parents[1] / "agents/SWE-agent/tools/submit/bin/submit"
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            (root / "config.yaml").write_text("public: true\n")
            (root / "check_job_status.py").write_text("print('public helper')\n")
            (root / "elt").mkdir()
            baseline = public_snapshot(root)
            subprocess.run(["git", "init", "-q"], cwd=root, check=True)
            (root / "elt/main.tf").write_text("terraform {}\n")
            (root / ".user.yml").write_text("id: example\n")
            (root / "logs").mkdir()
            (root / "logs/dbt.log").write_text("dbt run\n")
            (root / ".terraform.lock.hcl").write_text("# Terraform provider lock\n")
            (root / "check_one.py").write_text("print('development check')\n")
            (root / "poll_job.sh").write_text("echo 'development check'\n")
            (root / "sync_pg.log").write_text("development sync\n")
            subprocess.run(["bash", str(submit)], cwd=root, check=True, capture_output=True,
                           env={**os.environ, "ROOT": str(root)})
            self.assertTrue((root / "model.patch").is_file())
            self.assertEqual(submission_artifact(root, baseline, swe=True, duckdb=True), {
                "elt/main.tf": "terraform {}\n",
            })
            unexpected = root / "logs/unexpected.sql"
            unexpected.write_text("select 1\n")
            with self.assertRaisesRegex(SubmissionViolation, "public input changed"):
                submission_artifact(root, baseline, swe=True, duckdb=True)
            unexpected.unlink()
            (root / "check_job_status.py").write_text("print('changed helper')\n")
            with self.assertRaisesRegex(SubmissionViolation, "public input changed"):
                submission_artifact(root, baseline, swe=True, duckdb=True)
            (root / "check_job_status.py").write_text("print('public helper')\n")
            (root / "config.yaml").write_text("public: false\n")
            with self.assertRaisesRegex(SubmissionViolation, "public input changed"):
                submission_artifact(root, baseline, swe=True, duckdb=True)

    def test_openhands_duckdb_allows_development_scratch_but_protects_public_inputs(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            (root / "check_job_status.py").write_text("print('public helper')\n")
            (root / "elt").mkdir()
            baseline = public_snapshot(root)
            (root / "elt/main.tf").write_text("terraform {}\n")
            (root / ".user.yml").write_text("id: example\n")
            (root / "logs").mkdir()
            (root / "logs/dbt.log").write_text("dbt run\n")
            (root / "trigger_one.py").write_text("print('development scratch')\n")
            (root / ".terraform.lock.hcl").write_text("# Terraform provider lock\n")

            self.assertEqual(submission_artifact(root, baseline, swe=False, duckdb=True, sdk_agent=True), {
                "elt/main.tf": "terraform {}\n",
            })

            (root / "check_job_status.py").write_text("print('changed helper')\n")
            with self.assertRaisesRegex(SubmissionViolation, "public input changed"):
                submission_artifact(root, baseline, swe=False, duckdb=True, sdk_agent=True)

    def test_spider_duckdb_csv_exports_are_excluded_from_replay(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            (root / "elt").mkdir()
            (root / "elt/main.tf").write_text("terraform {}\n")
            baseline = public_snapshot(root)
            (root / "elt/dbt_project.yml").write_text("name: trains\n")
            (root / "elt/trains.sql").write_text("select 1 as id\n")
            (root / "trains.csv").write_text("id\n999\n")
            (root / "preview.csv").write_text("id\n0\n")

            def collect(agent, destination):
                session = AgentSession(SimpleNamespace(destination=destination), None, AgentConfig(agent=agent))
                session.workspace, session.snapshot = root, baseline
                return session.artifact()

            self.assertEqual(collect("spider", "duckdb"), {
                "elt/main.tf": "terraform {}\n",
                "elt/dbt_project.yml": "name: trains\n",
                "elt/trains.sql": "select 1 as id\n",
            })
            with self.assertRaises(SubmissionViolation):
                collect("spider", "snowflake")

    def test_spider_csv_exception_keeps_public_inputs_protected(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            supplied = root / "provided.csv"
            supplied.write_text("id\n1\n")
            (root / "schemas").mkdir()
            session = AgentSession(SimpleNamespace(destination="duckdb"), None, AgentConfig(agent="spider"))
            session.workspace, session.snapshot = root, public_snapshot(root)
            (root / "result.csv").write_text("id\n2\n")
            for extra in ("notes.bin", "schemas/preview.csv", "provided.csv"):
                path = root / extra
                path.write_text("changed\n")
                with self.subTest(extra=extra), self.assertRaisesRegex(SubmissionViolation, "public input changed"):
                    session.artifact()
                path.unlink()
            supplied.write_text("id\n1\n")
            (root / "link.csv").symlink_to(supplied)
            with self.assertRaisesRegex(SubmissionViolation, "public symlink"):
                session.artifact()

    def test_sibling_dbt_project_is_staged_under_elt(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch) / "workspace"
            root.mkdir()
            (root / "profiles.yml").write_text("provided\n")
            baseline = public_snapshot(root)
            project = root / "my_models"
            project.mkdir()
            (project / "dbt_project.yml").write_text("profile: elt_environment\n")
            (project / "model.sql").write_text("select 1\n")
            (project / "do_not_collect.tf").write_text("terraform {}\n")
            (root / "stg_customer.sql").write_text("select 42\n")
            artifact = submission_artifact(root, baseline, swe=True, duckdb=True)
            self.assertEqual(set(artifact), {"elt/my_models/dbt_project.yml", "elt/my_models/model.sql"})
            staging = root.parent / "hidden"
            self.assertEqual(stage_submission(artifact, staging), staging / "elt/my_models")
            (project / "private.sql").symlink_to(root / "profiles.yml")
            with self.assertRaisesRegex(SubmissionViolation, "public symlink"):
                submission_artifact(root, baseline, swe=True, duckdb=True)

    def test_diagnostic_files_never_reach_replay_or_exempt_provided_files(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            (root / "elt").mkdir()
            (root / "elt/main.tf").write_text("terraform {}")
            (root / "provided.csv").write_text("id\n1\n")
            baseline = public_snapshot(root)
            for path in ("result.csv", "notes.txt", "work/trigger.py", "scripts/monitor.sh",
                         "__pycache__/monitor.cpython-312.pyc"):
                (root / path).parent.mkdir(exist_ok=True)
                (root / path).write_text("diagnostic")
            options = {"duckdb": True, "swe": False, "sdk_agent": True}
            self.assertEqual(submission_artifact(root, baseline, **options), {"elt/main.tf": "terraform {}"})
            (root / "work/hidden.sql").write_text("select 1")
            with self.assertRaises(SubmissionViolation):
                submission_artifact(root, baseline, **options)
            (root / "work/hidden.sql").unlink()
            (root / "provided.csv").write_text("changed")
            with self.assertRaises(SubmissionViolation):
                submission_artifact(root, baseline, **options)

    def test_provided_root_sql_stays_protected(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            public_sql = root / "source.sql"
            public_sql.write_text("select 1\n")
            baseline = public_snapshot(root)
            public_sql.write_text("select 2\n")
            with self.assertRaisesRegex(SubmissionViolation, "public input changed"):
                submission_artifact(root, baseline, swe=True, duckdb=True)

    def test_dbt_init_scaffold_does_not_hide_written_project(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            (root / "config.yaml").write_text("public: true\n")
            baseline = public_snapshot(root)
            scaffold = root / "unused_project"
            example = scaffold / "models/example"
            example.mkdir(parents=True)
            (scaffold / "dbt_project.yml").write_text("name: unused_project\n")
            (example / "my_first_dbt_model.sql").write_text(
                "{{ config(materialized='table') }}\n"
                "with source_data as ( select 1 as id union all select null as id )\n"
                "select * from source_data\n"
            )
            (example / "my_second_dbt_model.sql").write_text(
                "-- Starter model\nselect * from {{ ref('my_first_dbt_model') }}\nwhere id = 1\n"
            )
            project = root / "pipeline"
            project.mkdir()
            (project / "dbt_project.yml").write_text("name: pipeline\n")
            (project / "model.sql").write_text("select 2\n")
            self.assertEqual(set(submission_artifact(root, baseline, swe=True, duckdb=True)), {
                "elt/pipeline/dbt_project.yml", "elt/pipeline/model.sql",
            })
            (example / "my_second_dbt_model.sql").write_text("select 3\n")
            with self.assertRaises(SubmissionViolation):
                submission_artifact(root, baseline, swe=True, duckdb=True)

    def test_missing_streams_require_complete_airbyte_metadata(self):
        required = {"public_users", "public_events"}
        configured = {
            "connectionId": "one", "prefix": "public_",
            "configurations": {"streams": [{"name": "Users"}]},
        }
        empty = {"connectionId": "two", "configurations": {"streams": []}}
        unknown = {"connectionId": "two"}
        self.assertEqual(missing_required_streams(required, [configured, empty]), {"public_events"})
        self.assertIsNone(missing_required_streams(required, [configured, unknown]))
        self.assertEqual(missing_required_streams({"public_users"}, [configured, empty]), set())

    def test_s3_replay_error_requires_a_selected_missing_literal(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            (root / "parts").mkdir()
            (root / "parts/part-00000.jsonl").write_text("{}\n")
            (root / "mirror.parquet").touch()
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"tables": {
                "users": {"backend": "s3", "bucket": "fixture", "rendered_dir": "parts",
                          "object_key": "users.jsonl"},
                "mirror": {"backend": "files", "rendered_file": "mirror.parquet"},
            }}))
            hidden = SourceEnvironment(
                root, "task", "primary", root, root, manifest, root / "compose.yaml", "task", "net",
            )
            error = AirbyteSyncFailure("connection", 100, "failed")
            failure = {
                "failureOrigin": "source", "failureType": "config_error",
                "internalMessage": "No files were identified in the stream",
            }
            connection = {"sourceId": "source", "configurations": {"streams": [{"name": "users"}]}}
            for glob, expected in (
                ("wrong.jsonl", True), ("users.jsonl", False), ("mirror.parquet", False),
                ("**/wrong.jsonl", False),
            ):
                with self.subTest(glob=glob):
                    client = Mock()
                    client.request.side_effect = [
                        {"attempts": [{"attempt": {"failureSummary": {"failures": [failure]}}}]},
                        connection,
                        {"configuration": {"bucket": "fixture",
                                           "streams": [{"name": "users", "globs": [glob]}]}},
                    ]
                    self.assertEqual(invalid_s3_stream(client, error, hidden), expected)

    def test_s3_wrong_bucket_requires_agreement_between_public_and_seeded_buckets(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            config = root / "public" / "task" / "config.yaml"
            config.parent.mkdir(parents=True)
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"tables": {
                "users": {"backend": "s3", "bucket": "provided-bucket"},
            }}))
            hidden = SourceEnvironment(
                root, "task", "primary", root, root, manifest, root / "compose.yaml", "task", "net",
            )
            error = AirbyteSyncFailure("connection", 100, "failed")
            for public, applied, reported, origin, expected in (
                ("provided-bucket", "wrong-bucket", "wrong-bucket", "source", True),
                ("provided-bucket", "wrong_bucket", "wrong_bucket", "source", True),
                ("provided-bucket", "provided-bucket", "provided-bucket", "source", False),
                ("different-bucket", "wrong-bucket", "wrong-bucket", "source", False),
                ("provided-bucket", "wrong-bucket", "different-bucket", "source", False),
                ("provided-bucket", "wrong-bucket", "wrong-bucket", "destination", False),
            ):
                with self.subTest(public=public, applied=applied, reported=reported, origin=origin):
                    config.write_text(yaml.safe_dump({
                        "aws_s3": {"data": [{"path": f"s3://{public}/users.jsonl"}]},
                    }))
                    failure = {
                        "failureOrigin": origin, "failureType": "config_error",
                        "internalMessage": f"3 streams with errors: The bucket {reported} does not exist.",
                    }
                    client = Mock()
                    client.request.side_effect = [
                        {"attempts": [{"attempt": {"failureSummary": {"failures": [failure]}}}]},
                        {"sourceId": "source"},
                        {"configuration": {"bucket": applied}},
                    ]
                    self.assertEqual(invalid_s3_stream(client, error, hidden), expected)


class DuckDBSessionTests(unittest.IsolatedAsyncioTestCase):
    async def test_duckdb_session_passes_attempt_storage_to_worker_and_cleans_it(self):
        class FinishedProcess:
            returncode = 0

            async def wait(self):
                return self.returncode

        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            duckdb_task(root)
            task, = discover_tasks(root)
            storage = root / "local"
            storage.mkdir()
            config = AgentConfig(
                agent="swe", inputs_root=str(root / "public"), duckdb_local_root=str(storage),
                attempts_root=str(root / "attempts"),
            )
            session = AgentSession(task, None, config)
            with patch("elt_environment.runner.asyncio.create_subprocess_exec", return_value=FinishedProcess()):
                await session.start()
                try:
                    spec = json.loads((session.root / "worker.json").read_text())
                    shared = Path(spec["duckdb_storage"])
                    self.assertEqual(shared.parent, storage.resolve())
                    self.assertTrue(shared.is_dir())
                    self.assertEqual(stat.S_IMODE(shared.stat().st_mode), 0o733)
                    self.assertEqual(spec["image"], "elt-swe-duckdb")
                    staged = Path(spec["inputs_root"]) / task.task_id
                    config = yaml.safe_load((staged / "config.yaml").read_text())
                    self.assertEqual(config["duckdb"]["config"]["destination_path"],
                                     f"/local/{shared.name}/warehouse.duckdb")
                    self.assertIn("profiles.yml", session.snapshot)
                    state = session.workspace / "elt" / "terraform.tfstate"
                    state.parent.mkdir(parents=True)
                    connection = "95977bc0-1d4d-4505-ad88-3ec3823c425d"
                    state.write_text(json.dumps({"resources": [{
                        "type": "airbyte_connection", "mode": "managed", "name": "pipeline",
                        "instances": [{
                            "attributes": {"connection_id": connection, "source_id": WORKSPACE,
                                           "destination_id": CONNECTOR},
                        }],
                    }]}))
                    self.assertEqual(session.duckdb_replay_receipt(), {
                        "storage": str(shared), "connection_ids": [connection],
                        "terraform_connections": {connection: {
                            "name": "pipeline", "source_id": WORKSPACE, "destination_id": CONNECTOR,
                        }},
                    })
                finally:
                    await session.close()
                await session.close()
            self.assertEqual(list(storage.iterdir()), [])
