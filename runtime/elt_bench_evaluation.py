"""Evaluate the upstream ELT-Bench tasks with the DuckDB verifier."""

from __future__ import annotations

import argparse
import os
from contextlib import nullcontext
from dataclasses import dataclass, replace
import fcntl
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import tempfile
from threading import Thread
from uuid import uuid4
from zipfile import ZipFile

import yaml

from duckdb_evaluation import (
    ENVIRONMENT, IMAGE, LOCAL_ROOT, MODELS, TASKGEN, DuckDBGateway, connect_egress,
    discard_gateway_failure, environment_variables, inkling_tokenizer_ready, priority_tasks, read, register_duckdb, run_probe,
    runtime_smoke, safe_agent_network, save_gateway_requests, start_desktop_relay, verify_airbyte_gateway, write,
)
from elt_bench_sources import check_task, load_task, stage_sources
from elt_environment.agent_worker import DUCKDB_AGENTS
from elt_environment.airbyte_runtime import ReplayAirbyteClient, airbyte_lease
from elt_environment.duckdb_grader import settle_jobs
from elt_environment.grader_worker import current_worker
from elt_environment.elt_bench_grader import (
    DBT_UTILS_PATH, ELT_BENCH_GRADER_VERSION, copy_dbt_utils, mart_queries,
)
from elt_taskgen.destinations import SOURCE_CONNECTOR_CONTRACTS
from elt_taskgen.export.eltbench import write_airbyte_task_entrypoints
from elt_taskgen.runtime import source_server
from elt_taskgen.runtime.airbyte import AirbyteError, access_token_provider, definition_versions
from elt_taskgen.runtime.airbyte_gateway import BasicCredential, make_handler
from elt_taskgen.runtime.process import SubprocessRunner
from elt_taskgen.runtime.source_environment import SourceEnvironment, _compose_document


BENCH = ENVIRONMENT.parent / "ELT-Bench"
STATE = ENVIRONMENT / ".state/elt-bench-100"
WORKER = current_worker()
AIRBYTE = WORKER.node if WORKER else "airbyte-abctl-control-plane"
DUCKDB_IMAGE_TAG = "0.6.0-state-alias-bounded-v4"


@dataclass(frozen=True)
class BenchmarkRuntime:
    project_prefix: str = "elt-bench100"
    storage_name: str = "elt-bench-100"

    @property
    def storage(self) -> Path:
        return LOCAL_ROOT / self.storage_name

    @property
    def airbyte_directory(self) -> str:
        return f"/local/{self.storage_name}"

    @property
    def hosts(self) -> dict[str, str]:
        return {f"elt-{kind}": f"{self.project_prefix}-{kind}" for kind in (
            "postgres", "mongodb", "localstack", "api", "files",
        )}


@dataclass(frozen=True)
class BenchmarkSources(SourceEnvironment):
    """Use unique Docker service names on the shared Airbyte control plane."""

    hosts: dict[str, str]

    def _compose(self, *args):
        return super()._compose(*(self.hosts.get(arg, arg) for arg in args))

    def start(self, runner=None, *, airbyte_container=AIRBYTE):
        runner = runner or SubprocessRunner(timeout=180)
        networks = json.loads(runner.run((
            "docker", "inspect", "--format", "{{json .NetworkSettings.Networks}}", airbyte_container,
        )).stdout)
        prefix = self.project.rsplit("-", 1)[0]
        own_network = re.compile(rf"{re.escape(prefix)}-[0-9a-f]{{12}}-sources")
        if any(own_network.fullmatch(name) for name in networks):
            raise RuntimeError("This ELT-Bench namespace already has a source network attached")
        runner.run(self._compose("up", "--detach", "--wait"))
        runner.run(("docker", "network", "connect", self.network, airbyte_container))

    def seed(self, runner=None):
        runner = runner or SubprocessRunner(timeout=900)
        if (self.environment_dir / "seed" / "postgres.sh").is_file():
            runner.run(self._compose(
                "exec", "--no-TTY", "elt-postgres", "bash", "-e", "/original/postgres.sh", "/original",
            ))
        manifest = read(self.manifest_path)
        manifest["tables"] = {name: entry for name, entry in manifest["tables"].items()
                              if entry["backend"] in {"s3", "mongodb"}}
        seed_manifest = self.environment_dir / "seed.json"
        write(seed_manifest, manifest)
        SourceEnvironment.seed(replace(self, manifest_path=seed_manifest), runner)


def file_tls(root: Path, host: str) -> Path:
    tls = root / "tls"
    tls.mkdir(mode=0o700)
    authority = TASKGEN / "source_tls"
    shutil.copyfile(authority / "ca.crt", tls / "ca.crt")
    csr = root / "server.csr"
    extensions = root / "server.ext"
    extensions.write_text(f"subjectAltName=DNS:{host},DNS:localhost\nextendedKeyUsage=serverAuth\n")
    subprocess.run([
        "openssl", "req", "-new", "-newkey", "rsa:2048", "-nodes", "-subj", f"/CN={host}",
        "-keyout", str(tls / "server.key"), "-out", str(csr),
    ], check=True, capture_output=True, timeout=30)
    subprocess.run([
        "openssl", "x509", "-req", "-in", str(csr), "-CA", str(authority / "ca.crt"),
        "-CAkey", str(authority / "ca.key"), "-set_serial", "0x" + uuid4().hex,
        "-days", "7", "-extfile", str(extensions), "-out", str(tls / "server.crt"),
    ], check=True, capture_output=True, timeout=30)
    return tls


def prepare_sources(root: Path, release: Path, config: dict, manifest: dict, task: str,
                    runtime: BenchmarkRuntime):
    hosts = runtime.hosts
    project = f"{runtime.project_prefix}-{uuid4().hex[:12]}"
    network, solver = project + "-sources", project + "-solver"
    manifest_path, compose_path = root / "sources.json", root / "compose.yaml"
    rendered = root / "seed" / "rendered"
    write(manifest_path, manifest)
    compose = _compose_document(rendered_root=rendered, manifest_path=manifest_path,
                                server_script=Path(source_server.__file__), network=network)
    services = compose["services"]
    safe_agent_network(compose, solver)
    if "postgres" in config:
        services["elt-postgres"]["volumes"] = [f"{root / 'seed'}:/original:ro"]
    else:
        services.pop("elt-postgres")
    if "mongodb" in config:
        mongo = services["elt-mongodb"]
        mongo["command"].extend([
            "--wiredTigerCacheSizeGB", "0.75", "--setParameter", "tcmallocReleaseRate=33554432",
        ])
        test = mongo["healthcheck"]["test"]
        test[1] = test[1].replace("elt-mongodb:27017", hosts["elt-mongodb"] + ":27017")
    else:
        services.pop("elt-mongodb")
    if "aws_s3" not in config:
        services.pop("elt-localstack")
    if "flat_files" in config:
        tls = file_tls(root, hosts["elt-files"])
        volumes = services["elt-files"]["volumes"]
        services["elt-files"]["volumes"] = [
            f"{tls}:/tls:ro" if item.endswith(":/tls:ro") else item for item in volumes
        ]
    else:
        services.pop("elt-files")
    compose["services"] = {hosts[name]: value for name, value in services.items()}
    compose_path.write_text(yaml.safe_dump(compose, sort_keys=False))
    return BenchmarkSources(release, task, "benchmark", root, rendered, manifest_path,
                            compose_path, project, network, hosts), solver


def register_sources(api, workspace, config, rest, *, large_load=False):
    airbyte = config["Airbyte"]["config"]
    definitions = set()
    available = definition_versions(api.list_source_definitions(workspace))
    for section, contract in SOURCE_CONNECTOR_CONTRACTS.items():
        if section not in config or section == "flat_files":
            continue
        definition = airbyte.setdefault(contract.definition_key, contract.definition_id)
        if available.get(definition) != contract.connector_version:
            raise ValueError(f"Airbyte {section} requires connector {contract.connector_version}")
        if section == "postgres" and large_load:
            response = api.request("POST", "../../v1/source_definitions/create_custom", {
                "workspaceId": workspace,
                "sourceDefinition": {
                    "name": "ELT-Bench PostgreSQL", "dockerRepository": "local/elt-source-postgres",
                    "dockerImageTag": f"{contract.connector_version}-bounded-fetch",
                    "documentationUrl": "https://docs.airbyte.com/integrations/sources/postgres",
                    "resourceRequirements": {
                        "default": {"memory_request": "1Gi", "memory_limit": "4Gi"},
                    },
                },
            })
            definition = response["sourceDefinitionId"]
            airbyte[contract.definition_key] = definition
        definitions.add(definition)
    if rest:
        definition = api.publish_declarative_source_definition(
            workspace, name="ELT-Bench REST", manifest=rest,
        )
        airbyte["custom_api_definition_id"] = definition
        definitions.add(definition)
    if "flat_files" in config:
        response = api.request("POST", "../../v1/source_definitions/create_custom", {
            "workspaceId": workspace,
            "sourceDefinition": {
                "name": "ELT-Bench File", "dockerRepository": os.getenv("ELT_PILOT_FILE", "ghcr.io/wlu03/elt-taskgen-source-file"),
                "dockerImageTag": "0.6.0-ca-temporal1",
                "documentationUrl": "https://docs.airbyte.com/integrations/sources/file",
            },
        })
        airbyte["files_definition_id"] = response["sourceDefinitionId"]
        definitions.add(response["sourceDefinitionId"])
    return definitions


def stage_task(task, release, inputs, config):
    public = release / "public" / task.name
    private = release / "private" / task.name
    public.mkdir(parents=True)
    private.mkdir(parents=True, mode=0o700)
    write_airbyte_task_entrypoints(public)
    shutil.copyfile(task.original / "data_model.yaml", public / "data_model.yaml")
    shutil.copytree(task.bench / "elt-bench" / "schemas" / task.name, public / "schemas")
    shutil.copytree(task.bench / "documentation", public / "documentation",
                    ignore=shutil.ignore_patterns("destination_snowflake.md", "*_credential.json"))
    if task.dbt_utils:
        copy_dbt_utils(task.dbt_utils, public / DBT_UTILS_PATH)
        (public / "documentation" / "dbt_utils.md").write_text(
            "dbt_utils 1.3.0 is available offline at /workspace/vendor/dbt_utils.\n"
            "For a project in /workspace/elt, declare it in elt/packages.yml and run dbt deps there.\n"
            "\n```yaml\npackages:\n  - local: /workspace/vendor/dbt_utils\n```\n"
        )
    public_config = yaml.safe_load(yaml.safe_dump(config))
    airbyte = public_config["Airbyte"]["config"]
    for name in ("username", "password", "workspace_id"):
        airbyte.pop(name, None)
    (public / "config.yaml").write_text(yaml.safe_dump(public_config, sort_keys=False))
    write(private / "task_ir.json", {"task_id": task.name, "family_id": "elt-bench:" + task.name})
    installed = inputs / task.name
    shutil.copytree(public, installed)
    (installed / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    return installed


def run_task(task, database, database_names, api_archive, client, credentials, url, output, smoke,
             bench_runtime, row_count, label, agent="swe", agent_python=None):
    output.mkdir(parents=True, exist_ok=True, mode=0o700)
    sync_timeout = max(1500, 600 + row_count // 10_000)
    with tempfile.TemporaryDirectory(prefix="elt-bench100-") as temporary:
        root = Path(temporary)
        release, inputs = root / "bundle", root / "inputs"
        seed = root / "seed"
        seed.mkdir()
        config, manifest = stage_sources(task, database, database_names, api_archive, seed,
                                         bench_runtime.hosts)
        source, network = prepare_sources(root, release, config, manifest, task.name, bench_runtime)
        shared = read(WORKER.gateway_credentials if WORKER else TASKGEN / "secrets/airbyte-gateway.json")
        scoped = BasicCredential("airbyte", secrets.token_urlsafe(32))
        relay = source.project + "-relay"
        server = gateway = None
        workspace = client.create_workspace(f"ELT-Bench {label} {task.name}")
        try:
            sources = register_sources(client, workspace, config, task.rest, large_load=row_count > 6_000_000)
            definition = register_duckdb(client, workspace, image_tag=DUCKDB_IMAGE_TAG)
            config["duckdb"] = {"config": {"definition_id": definition, "schema": "main",
                                           "airbyte_directory": bench_runtime.airbyte_directory}}
            config["Airbyte"]["config"].update(
                username=scoped.username, password=scoped.password, workspace_id=workspace,
                server_url="http://elt-egress:7801/api/public/v1/",
            )
            installed = stage_task(task, release, inputs, config)
            hosts = set(bench_runtime.hosts.values())
            hosts.update(entry["bucket"] for entry in manifest["tables"].values() if "bucket" in entry)
            development_receipt = root / "development-syncs.json"
            gateway = DuckDBGateway(
                scoped, shared, workspace, {"sources": sources, "destinations": {definition}},
                hosts, "main", local_root=bench_runtime.storage,
                airbyte_directory=bench_runtime.airbyte_directory,
                development_receipt=development_receipt,
            )
            if WORKER:
                # The pinned GatewayBridge defaults to port 8006. Route before serving any requests.
                gateway._host, gateway._port = "127.0.0.1", WORKER.gateway_port
            server = ThreadingHTTPServer((os.getenv("ELT_PILOT_BRIDGE","127.0.0.1"), 0), make_handler(gateway))
            Thread(target=server.serve_forever, daemon=True).start()
            verify_airbyte_gateway(server, scoped, workspace)
            source.start()
            source.seed(SubprocessRunner(timeout=max(900, 300 + row_count // 100_000)))
            port = start_desktop_relay(relay, "elt-solver", server.server_port, "disabled.invalid",
                                       {"ELT_EVAL_SWE_IMAGE": IMAGE})
            connect_egress(relay, network)
            if smoke:
                runtime_smoke(network, port, installed)
                return None
            runtime = root / "grader.json"
            runtime_config = {
                "release_dir": str(release), "task_id": task.name, "workspace_id": workspace,
                "definition_id": definition, "airbyte_url": url,
                "airbyte_credentials_file": str(credentials), "local_root": str(bench_runtime.storage),
                "airbyte_directory": bench_runtime.airbyte_directory,
                "development_receipt": str(development_receipt),
                "evaluation": str(task.bench / "evaluation"),
                "gold": str(task.gold),
                "sync_timeout_s": sync_timeout,
                "dbt_timeout_s": min(1800, 240 + row_count // 100_000),
            }
            if task.dbt_utils:
                runtime_config["dbt_utils"] = str(task.dbt_utils)
            write(runtime, runtime_config)
            result = run_probe(release=release, inputs=inputs, output=output, network=network,
                               port=port, runtime=runtime, label=label, local_root=bench_runtime.storage,
                               grader="elt_environment.elt_bench_grader", agent=agent,
                               agent_python=agent_python,
                               agent_timeout_s=7200 if os.getenv("ELT_PILOT_TRACE") else max(7200, sync_timeout + 900),
                               grader_deadline_s=max(7200, 2 * sync_timeout + 1800))
            result = discard_gateway_failure(output, task.name, result, gateway)
            result["elt_bench_grader_version"] = ELT_BENCH_GRADER_VERSION
            write(output / "summary.json", result)
            return result
        finally:
            try:
                if server:
                    server.shutdown()
                    server.server_close()
                if gateway:
                    save_gateway_requests(output, gateway, client)
                    connections = [item["connectionId"] for item in client.list_connections(workspace)]
                    settle_jobs(client, connections, timeout=180, cancel=True)
            except (AirbyteError, TimeoutError) as error:
                print(f"{task.name}: stopping workspace jobs during teardown: {error}", flush=True)
            finally:
                try:
                    subprocess.run(["docker", "rm", "-f", relay], capture_output=True, timeout=25)
                    source.stop(airbyte_container=AIRBYTE)
                finally:
                    client.delete_workspace(workspace)


def report(output, roster, failures, status, label, lane=None, agent="swe"):
    if lane is None:
        write_report(output, roster, failures, status, label, agent)
        return
    with (output / ".report.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        write(output / f"lane-{lane}.json", {"status": status, "unscored": failures})
        lanes = [read(path) for path in output.glob("lane-*.json")]
        pending = {task: reason for worker in lanes for task, reason in worker["unscored"].items()}
        state = "running" if any(worker["status"] == "running" for worker in lanes) else "incomplete"
        write_report(output, roster, pending, state, label, agent)


def write_report(output, roster, failures, status, label, agent="swe"):
    scores = {}
    for task in roster:
        path = output / label / task / "summary.json"
        if path.is_file():
            result = read(path)
            if (not result["groups_discarded"] and result.get("agent") == agent
                    and result.get("elt_bench_grader_version") == ELT_BENCH_GRADER_VERSION):
                scores[task] = result["mean_reward"]
    if len(scores) == len(roster):
        status = "complete"
    write(output / "suite_summary.json", {
        "benchmark": "ELT-Bench++", "backend": "duckdb", "model": MODELS[label][0], "agent": agent,
        "elt_bench_grader_version": ELT_BENCH_GRADER_VERSION,
        "status": status, "task_count": len(roster), "scored": len(scores),
        "full_passes": sum(value == 1.0 for value in scores.values()),
        "mean_reward": sum(scores.values()) / len(scores) if scores else None,
        "scores": scores, "unscored": {task: reason for task, reason in failures.items() if task not in scores},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", type=Path, default=BENCH)
    parser.add_argument("--assets", type=Path, default=STATE / "assets")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--model", choices=("inkling", "inkling-mini"), default="inkling")
    parser.add_argument("--agent", choices=DUCKDB_AGENTS, default="swe")
    parser.add_argument("--agent-python", type=Path, help="Python interpreter for the selected agent worker.")
    parser.add_argument("--runtime-namespace", help="Use a separate Docker and DuckDB namespace.")
    parser.add_argument("--parallel-with-generated", action="store_true",
                        help="Run beside the generated suite using an isolated runtime namespace.")
    parser.add_argument("--lane", type=int, choices=(1, 2),
                        help="Run one half of the roster with isolated storage on shared Airbyte.")
    parser.add_argument("--task-id", action="append", help="Evaluate only the named task(s).")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--check", action="store_true", help="Validate assets without Docker or inference.")
    action.add_argument("--smoke", action="store_true", help="Start the selected task runtime without inference.")
    args = parser.parse_args()
    if (args.lane is not None or args.parallel_with_generated) and not args.runtime_namespace:
        parser.error("--lane and --parallel-with-generated require --runtime-namespace")
    label = args.model
    model = MODELS[label][0]
    if args.output is None:
        args.output = STATE / (("run" if label == "inkling" else label) if args.agent == "swe"
                               else f"{label}-{args.agent}")
    bench_runtime = BenchmarkRuntime()
    if args.runtime_namespace is not None:
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,19}", args.runtime_namespace):
            parser.error("--runtime-namespace must be a short lowercase Docker name")
        name = f"elt-bench-rerun-{args.runtime_namespace}"
        if args.lane is not None:
            name += f"-{args.lane}"
        bench_runtime = BenchmarkRuntime(name, name)
    bench, assets, output = (value.resolve() for value in (args.bench, args.assets, args.output))
    counts = read(bench / "evaluation" / "table.json")
    roster = sorted(path.parent.name for path in (bench / "elt-bench" / "snowflake").glob("*/config.yaml"))
    if len(roster) != 100 or set(roster) != counts.keys():
        parser.error("The ELT-Bench checkout must contain the 100 upstream tasks and count entries.")
    ordered = sorted(roster, key=lambda name: (sum(counts[name].values()), name))
    lane_tasks = ordered if args.lane is None else ordered[args.lane - 1::2]
    default_tasks = (["amplitude"] if args.lane is None else lane_tasks[:1]) if args.smoke else lane_tasks
    selected = args.task_id or default_tasks
    if set(selected) - set(lane_tasks):
        parser.error("Each selected task must belong to this ELT-Bench roster or lane.")
    priority = priority_tasks(output)
    tasks = sorted(set(selected), key=lambda name: (name not in priority, sum(counts[name].values()), name))
    rest = yaml.safe_load((bench / "setup" / "elt_snowflake.yaml").read_text())
    with ZipFile(assets / "data_db.zip") as database, ZipFile(assets / "data_api.zip") as api_archive:
        database_names = {name.casefold(): name for name in database.namelist()}
        tasks = [load_task(bench, assets, name, rest, bench_runtime.hosts) for name in tasks]
        for task in tasks:
            check_task(task, counts[task.name], database_names, api_archive)
            mart_queries(bench / "evaluation", task.name, [p.stem for p in task.gold.glob("*.csv")])
        print(f"Validated upstream assets for {len(tasks)} of {len(roster)} tasks", flush=True)
        if args.check:
            return
        # Reject an older suite before report() could overwrite its scoreboard.
        previous = output / "suite_summary.json"
        if not args.smoke and previous.is_file():
            saved = read(previous)
            if (saved.get("elt_bench_grader_version") != ELT_BENCH_GRADER_VERSION
                    or saved.get("agent") != args.agent or saved.get("model") != model):
                parser.error("The saved suite uses another grader, agent or model. Use a fresh --output.")
        if not args.smoke and not inkling_tokenizer_ready(model):
            parser.error(f"{model} requires Cookbook support for the H200k tokenizer.")
        url = WORKER.api if WORKER else environment_variables()["AIRBYTE_HARNESS_URL"]
        credentials = WORKER.credentials if WORKER else TASKGEN / "secrets/airbyte-base.json"
        creds = read(credentials)
        client = ReplayAirbyteClient(url, token_provider=access_token_provider(
            url, creds["client_id"], creds["client_secret"],
        ), timeout=100)
        bench_runtime.storage.mkdir(mode=0o711, exist_ok=True)
        output.mkdir(parents=True, exist_ok=True, mode=0o700)
        if os.getenv("ELT_PILOT_TRACE") and args.runtime_namespace:
            bench_runtime.storage.chmod(0o711)
        failures = {}
        suite_lock_mode = fcntl.LOCK_SH if args.lane is not None else fcntl.LOCK_EX
        lane_lock_name = ".serial.lock" if args.lane is None else f".lane-{args.lane}.lock"
        with ((output / ".evaluation.lock").open("a") as suite_lock,
              (output / lane_lock_name).open("a") as lane_lock,
              (bench_runtime.storage / "runtime.lock").open("a") as lock):
            fcntl.flock(suite_lock, suite_lock_mode | fcntl.LOCK_NB)
            fcntl.flock(lane_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if not args.smoke:
                report(output, roster, failures, "running", label, args.lane, args.agent)
            for task in tasks:
                dest = output / ("smoke" if args.smoke else label) / task.name
                summary = dest / "summary.json"
                if summary.is_file():
                    saved = read(summary)
                    if not saved["groups_discarded"]:
                        if saved.get("agent") != args.agent:
                            parser.error(f"{summary} was scored by another agent; use a separate --output")
                        if saved.get("elt_bench_grader_version") != ELT_BENCH_GRADER_VERSION:
                            parser.error(f"{summary} uses an older grader; use a separate --output")
                        print(f"{task.name}: reusing saved score", flush=True)
                        continue
                print(f"Starting {model} on ELT-Bench task {task.name}", flush=True)
                for attempt in range(2 if not args.smoke and not os.getenv("ELT_PILOT_TRACE") else 1):
                    try:
                        parallel = args.lane is not None or args.parallel_with_generated
                        with (nullcontext() if parallel else airbyte_lease("airbyte-attempt.lock")):
                            result = run_task(task, database, database_names, api_archive, client,
                                              credentials, url, dest, args.smoke, bench_runtime,
                                              sum(counts[task.name].values()), label, args.agent, args.agent_python)
                        if result is None or not result["groups_discarded"]:
                            failures.pop(task.name, None)
                            print(f"{task.name}: " + ("smoke passed" if result is None else
                                  f"reward={result['mean_reward']:.6f}"), flush=True)
                            break
                        failures[task.name] = result["per_task"][task.name]
                    except Exception as error:
                        failures[task.name] = f"{type(error).__name__}: {error}"
                    print(f"{task.name}: attempt {attempt + 1} unscored: {failures[task.name]}", flush=True)
                if not args.smoke:
                    report(output, roster, failures, "running", label, args.lane, args.agent)
            if not args.smoke:
                complete = not failures and len(tasks) == len(lane_tasks)
                report(output, roster, failures, "complete" if complete else "incomplete", label, args.lane,
                       args.agent)
        if failures:
            raise SystemExit(f"{len(failures)} selected tasks remain unscored")


if __name__ == "__main__":
    if WORKER:
        with WORKER.claim():
            WORKER.verify()
            main()
    else:
        main()
