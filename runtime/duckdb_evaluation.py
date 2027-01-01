"""Evaluate the frozen DuckDB suite using the selected agent harness."""

from __future__ import annotations

import argparse
from base64 import b64encode
from collections import Counter
from dataclasses import asdict, replace
from enum import Enum, auto
import fcntl
from http.client import HTTPException
from http.server import ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import secrets
import shlex
import shutil
import subprocess
import sys
import tempfile
from threading import Event, Lock, Thread
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
from uuid import uuid4

import yaml

ENVIRONMENT = Path(__file__).resolve().parents[1]
TASKGEN = Path(os.getenv("ELT_PILOT_TASKGEN", ENVIRONMENT.parent / "ELT-taskgen"))
if os.environ.get("ELT_PILOT_TASKGEN"):
    # Match the worker tools to their own taskgen package, even in an editable install.
    sys.path.insert(0, str(TASKGEN / "src"))
sys.path.insert(0, str(TASKGEN / "tools/elt_bench"))
sys.path.insert(0, str(ENVIRONMENT / "src"))

from attempt import (  # noqa: E402
    PREFIX, GatewayBridge, connect_egress, prepare_airbyte,
    start_desktop_relay,
)
from common import environment_variables  # noqa: E402
from security import safe_agent_network  # noqa: E402
from elt_taskgen.runtime import source_server
from elt_taskgen.runtime.airbyte import (
    AIRBYTE_TERMINAL_JOB_STATUSES, AirbyteError, access_token_provider,
)
from elt_taskgen.runtime.airbyte_gateway import BasicCredential, ForwardResult, make_handler
from elt_taskgen.runtime.source_environment import _compose_document, _safe_project
from elt_environment.agent_startup import MODELS, check_saved_score, check_saved_scores, startup_identity
from elt_environment.agent_worker import (
    DUCKDB_AGENTS, OPENHANDS_DUCKDB_IMAGE, OPENHANDS_RELEASE, PRIVATE_SDK_DOCKER_FLAGS, SHORTLIST_AGENTS,
    SWE_STARTUP_FAILURES, start_private_swe,
)
from elt_environment.airbyte_runtime import (
    LOCAL_AIRBYTE_ROOT, ReplayAirbyteClient, airbyte_lease, is_transient_airbyte_error,
)
from elt_environment.duckdb_grader import settle_jobs
from elt_environment.duckdb_target import duckdb_destination_path, stage_duckdb_input, validate_duckdb_workspace
from elt_environment.runner import AgentConfig, agent_image
from elt_environment.source_services import GeneratedSources, configure_generated

DEFAULT_MODELS = ("inkling", "nemotron")
IMAGE = "elt-swe-duckdb"
LOCAL_ROOT = LOCAL_AIRBYTE_ROOT
WORKER = ENVIRONMENT.parent / "elt_agent_eval_run/agentvenv/bin/python"
OPENHANDS_WORKER = ENVIRONMENT / f".state/openhands-{OPENHANDS_RELEASE}/bin/python"
COORDINATOR = ENVIRONMENT / ".venv/bin/python"
CONNECTOR = "local/elt-destination-duckdb"


class AttemptResult(Enum):
    SCORED = auto()
    UNSCORED = auto()
    STARTUP_FAILURE = auto()


def mongo_target(config):
    """Identify a benchmark MongoDB replica set that doesn't require a login."""
    mongo = config.get("mongodb", {}).get("config", {})
    definition = config.get("Airbyte", {}).get("config", {}).get("mongodb_definition_id")
    uri, database = mongo.get("connection_string"), mongo.get("database")
    if not all(isinstance(field, str) and field for field in (definition, uri, database)):
        return None
    if "username" in mongo or "password" in mongo or "@" in uri:
        return None
    return definition, uri, database


class DuckDBGateway(GatewayBridge):
    """Limit DuckDB destinations to the storage opened by the current runner."""

    def __init__(self, scoped, shared, workspace, definitions, hosts, schema, *,
                 local_root=LOCAL_ROOT, airbyte_directory="/local", development_receipt=None,
                 mongo_target=None):
        super().__init__(scoped, shared, workspace, definitions, "", "", hosts)
        self.schema = schema
        self.mongo_target = mongo_target
        self.local_root = local_root
        self.airbyte_directory = airbyte_directory
        self.previous_paths = set(local_root.iterdir())
        self.sync_lock = Lock()
        self.transport_failed = Event()
        self.connection_errors = {}
        self.diagnostics = Counter()
        self.development_receipt = development_receipt
        if development_receipt is not None:
            write(development_receipt, {})

    def _mongo_body(self, method, path, body):
        # GatewayBridge has already checked the workspace, ownership and endpoints.
        # Airbyte may store an empty optional password as an unresolvable secret.
        if self.mongo_target is None:
            return body
        definition, uri, database = self.mongo_target
        if method == "POST" and path == PREFIX + "sources":
            payload = json.loads(body)
            if payload.get("definitionId") != definition:
                return body
        elif method == "PUT" and path.startswith(PREFIX + "sources/"):
            source_id = path.removeprefix(PREFIX + "sources/")
            if self.source_definitions.get(source_id) != definition:
                return body
            payload = json.loads(body)
        else:
            return body
        config = payload.get("configuration")
        if not isinstance(config, dict):
            return body
        replica = config.get("database_config")
        if (not isinstance(replica, dict) or replica.get("connection_string") != uri
                or replica.get("database") != database or replica.get("username") != ""
                or replica.get("password") != ""):
            return body
        del replica["username"], replica["password"]
        with self.lock:
            self.diagnostics["mongodb_empty_login_omitted"] += 1
        return json.dumps(payload).encode()

    def _send(self, method, path, headers, body, token):
        body = self._mongo_body(method, path, body)
        try:
            result = super()._send(method, path, headers, body, token)
        except (OSError, HTTPException):
            self.transport_failed.set()
            raise
        if result.status in {502, 503, 504}:
            self.transport_failed.set()
        if (method == "GET" and result.status == 200
                and urlsplit(path).path == f"{PREFIX}workspaces/{self.workspace}"):
            try:
                workspace = json.loads(result.body)
            except ValueError:
                return result
            if isinstance(workspace, dict):
                # The operator label includes the model and task. Neither is
                # needed to configure a provider or identify this workspace.
                if "name" in workspace:
                    workspace["name"] = "ELT workspace"
                if "slug" in workspace:
                    workspace["slug"] = "elt-workspace"
                if workspace.get("dataResidency") == "":
                    workspace["dataResidency"] = "auto"
                result = replace(result, body=json.dumps(workspace).encode())
        return result

    def forward(self, method, path, headers, body):
        location = urlsplit(path)
        if not location.netloc and location.path.startswith(PREFIX):
            suffix = location.path.removeprefix(PREFIX).strip("/")
            path = location._replace(path=PREFIX + suffix).geturl()
        resource = urlsplit(path).path.removeprefix(PREFIX)
        if (not location.netloc and location.path.startswith(PREFIX) and method == "POST"
                and resource in {"destinations", "sources", "jobs", "connections"}):
            try:
                payload = json.loads(body)
            except ValueError:
                payload = None
            authorization = next(
                (value for name, value in headers.items() if name.lower() == "authorization"), None,
            )
            if isinstance(payload, dict) and self.authorized(authorization):
                if resource == "jobs":
                    with self.sync_lock:
                        return self._submit_sync(method, path, headers, body, payload)
                result = super().forward(method, path, headers, body)
                return self._record_submission(resource, payload, result)
        return super().forward(method, path, headers, body)

    def _record_submission(self, resource, payload, result):
        with self.lock:
            if resource == "connections" and isinstance(payload.get("sourceId"), str):
                source = payload["sourceId"]
                if result.status == 500:
                    detail = result.body[:16384].lower()
                    category = "connector_discovery" if b"discover" in detail or b"connector" in detail else "server_error"
                    self.diagnostics[f"connection_{category}"] += 1
                    self.connection_errors[source] = category
                elif result.status in {200, 201, 202}:
                    self.connection_errors.pop(source, None)
            if result.status != 403 or payload.get("workspaceId") != self.workspace:
                return result
            if resource in {"sources", "destinations"}:
                definitions = self.definitions[resource]
                definition = payload.get("definitionId")
                if not isinstance(definition, str) or definition not in definitions:
                    return self._feedback(
                        "definition_not_assigned",
                        "Set definition_id to the assigned connector ID in /workspace/config.yaml.",
                    )
                config = payload.get("configuration")
                if resource == "sources" and not self._source_configuration_valid(config):
                    return self._feedback(
                        "source_config_outside_scope",
                        "Use the exact source endpoint and configuration from /workspace/config.yaml.",
                    )
                if resource == "destinations":
                    return self._feedback(
                        "destination_config_outside_scope",
                        "Set the destination path to duckdb.config.destination_path and the schema to "
                        "duckdb.config.schema from /workspace/config.yaml. "
                        "Use /duckdb/warehouse.duckdb for solver and dbt reads.",
                    )
            return result

    def _feedback(self, reason, message, status=403):
        self.diagnostics[reason] += 1
        return ForwardResult(status, "Forbidden" if status == 403 else "Conflict",
                             (("Content-Type", "application/json"),),
                             json.dumps({"message": message}).encode())

    def _submit_sync(self, method, path, headers, body, payload):
        with self.lock:
            allowed = not urlsplit(path).query and super()._allowed("POST", ["jobs"], {}, payload)
            last = next(reversed(self.job_connections), None)
        if allowed and last is not None:
            response = self._send("GET", f"{PREFIX}jobs/{last}", {"Authorization": self.shared}, b"", None)
            if response.status != 200:
                self.transport_failed.set()
                return ForwardResult(502, "Bad Gateway", (("Content-Type", "application/json"),),
                                     b'{"message":"Could not verify the active Airbyte sync status"}')
            try:
                job = json.loads(response.body)
                status = job.get("data", job.get("job", job))["status"]
            except (KeyError, TypeError, ValueError, AttributeError):
                self.transport_failed.set()
                return ForwardResult(502, "Bad Gateway", (("Content-Type", "application/json"),),
                                     b'{"message":"Airbyte returned invalid sync status"}')
            if status not in AIRBYTE_TERMINAL_JOB_STATUSES:
                with self.lock:
                    return self._feedback(
                        "sync_already_running",
                        "Wait for the current Airbyte sync to reach a terminal state before starting another "
                        "sync or opening DuckDB.",
                        status=409,
                    )
        result = super().forward(method, path, headers, body)
        if self.development_receipt is not None and allowed and result.status in {200, 201, 202}:
            with self.lock:
                if next(reversed(self.job_connections), None) == last:
                    self.transport_failed.set()
                try:
                    write(self.development_receipt, self.job_connections)
                except OSError:
                    self.transport_failed.set()
                    raise
        return result

    def _in_destination_scope(self, payload):
        definition = payload.get("definitionId")
        return (
            payload.get("workspaceId") == self.workspace
            and isinstance(definition, str)
            and definition in self.definitions["destinations"]
        )

    def _allowed(self, method, parts, query, body):
        if method == "POST" and parts == ["destinations"]:
            config = body.get("configuration")
            active = [
                path for path in self.local_root.iterdir()
                if path not in self.previous_paths and path.is_dir() and not path.is_symlink()
                and re.fullmatch(r"elt-duckdb-[a-z0-9_]+", path.name)
            ]
            return (
                not query and self._in_destination_scope(body)
                and isinstance(config, dict) and set(config) <= {"destination_path", "schema"}
                and config.get("schema", "main") == self.schema and len(active) == 1
                and config.get("destination_path") == duckdb_destination_path(
                    active[0], self.airbyte_directory,
                )
            )
        return super()._allowed(method, parts, query, body)


def read(path):
    return json.loads(Path(path).read_text())


def priority_tasks(output: Path) -> frozenset[str]:
    path = output / "priority-tasks.json"
    if not path.is_file():
        return frozenset()
    tasks = read(path)
    if not isinstance(tasks, list) or not all(isinstance(task, str) for task in tasks):
        raise ValueError(f"{path} must contain a list of task IDs")
    return frozenset(tasks)


def write(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.chmod(0o600)
    temporary.replace(path)


def inkling_tokenizer_ready(model):
    check = subprocess.run([
        str(COORDINATOR), "-c",
        "import sys; "
        "from tinker_cookbook.tokenizer_utils import get_tokenizer; "
        "tok = get_tokenizer(sys.argv[1]); "
        "sys.exit(type(getattr(tok, 'tml_tokenizer', None)).__name__ != 'H200kBaseChatTokenizer')",
        model,
    ], timeout=45)
    return check.returncode == 0


def register_duckdb(api, workspace, *, image_tag="0.6.0-state-alias"):
    return api.request("POST", "../../v1/destination_definitions/create_custom", {
        "workspaceId": workspace,
        "destinationDefinition": {
            "name": "ELT DuckDB with protocol aliases", "dockerRepository": CONNECTOR,
            "dockerImageTag": image_tag,
            "documentationUrl": "https://docs.airbyte.com/integrations/destinations/duckdb",
        },
    })["destinationDefinitionId"]


def verify_airbyte_gateway(server, scoped, workspace):
    credentials = b64encode(f"{scoped.username}:{scoped.password}".encode()).decode()
    request = Request(
        f"http://{server.server_address[0]}:{server.server_port}{PREFIX}workspaces/{workspace}",
        headers={"Authorization": f"Basic {credentials}"},
    )
    try:
        with urlopen(request, timeout=120) as response:
            if response.status != 200:
                raise AirbyteError(f"Scoped Airbyte gateway returned HTTP {response.status}")
    except OSError as error:
        raise AirbyteError("Scoped Airbyte gateway is unavailable") from error


def run_probe(*, release, inputs, output, network, port, runtime, label="inkling",
              local_root=LOCAL_ROOT, grader="elt_environment.duckdb_grader", agent_feedback=False,
              agent_timeout_s=None, grader_deadline_s=None, agent="swe", agent_python=None, max_turns=100):
    model, renderer = MODELS[label]
    startup = startup_identity(agent, agent_feedback)
    if agent_python is not None:
        worker = Path(agent_python).expanduser().absolute()
    elif agent in SHORTLIST_AGENTS:
        worker = COORDINATOR
    else:
        worker = OPENHANDS_WORKER if agent == "openhands" else WORKER
    grader_command = shlex.join((str(COORDINATOR), "-m", grader, "--runtime", str(runtime)))
    command = [
        str(COORDINATOR), "-m", "elt_environment.probe",
        f"releases_root={release}", f"inputs_root={inputs}", f"agent={agent}",
        f"agent_python={worker}", f"agent_network={network}",
        f"duckdb_local_root={local_root}", f"duckdb_control_port={port}",
        f"grader_command={grader_command}", f"model_name={model}", f"renderer_name={renderer}",
        "eval_families=0", "samples=1", "max_group_attempts=1", "context_length=65536", f"max_turns={max_turns}",
        f"out_dir={output}",
    ]
    if agent == "openhands":
        command.append(f"agent_image={OPENHANDS_DUCKDB_IMAGE}")
    if agent_feedback:
        command.append("agent_feedback=True")
    if agent_timeout_s is not None:
        command.append(f"agent_timeout_s={agent_timeout_s}")
    if grader_deadline_s is not None:
        command.append(f"grader_deadline_s={grader_deadline_s}")
    with (output / "probe.log").open("w") as log:
        Path(log.name).chmod(0o600)
        subprocess.run(command, cwd=ENVIRONMENT, stdout=log, stderr=subprocess.STDOUT, check=True)
    path = output / "summary.json"
    result = read(path)
    check_saved_score(path, result, startup)
    return result


def discard_gateway_failure(output, task, result, gateway):
    if result["groups_discarded"] or result["el_pass_rate"] == 1.0:
        return result
    if gateway.transport_failed.is_set():
        reason = "airbyte_gateway_transport_failure"
    elif gateway.connection_errors:
        reason = "airbyte_connection_creation_unattributed"
    else:
        return result
    unscored = {
        "model": result["model"], "rollouts": 0, "groups_discarded": 1,
        "per_task": {task: reason}, "discard_reasons_by_task": {task: [reason]},
    }
    write(output / "summary.json", unscored)
    return unscored


def save_gateway_requests(output, gateway, client=None):
    with gateway.lock:
        requests = dict(gateway.requests)
        diagnostics = {"events": dict(gateway.diagnostics),
                       "unresolved_connection_errors": dict(Counter(gateway.connection_errors.values()))}
        job_ids = list(gateway.job_connections)
    if client is not None:
        jobs = {}
        for job_id in job_ids:
            try:
                job = client.request("GET", f"jobs/{job_id}")
            except (AirbyteError, TimeoutError):
                jobs[job_id] = {"status": "unavailable"}
                continue
            if isinstance(job, dict):
                job = job.get("data", job.get("job", job))
            if isinstance(job, dict):
                jobs[job_id] = {key: job[key] for key in ("status", "startTime", "lastUpdatedAt",
                                                         "duration", "rowsSynced", "bytesSynced")
                                if key in job and type(job[key]) in {str, int, float}}
        diagnostics["development_jobs"] = jobs
    try:
        write(output / "gateway_requests.json", requests)
        write(output / "gateway_diagnostics.json", diagnostics)
    except OSError:
        print("Could not retain the scoped Airbyte request counts", flush=True)


def runtime_smoke(network, control_port, stage, *, local_root=LOCAL_ROOT, agent="swe", agent_feedback=False):
    """Exercise the final workspace and actual solver image without requesting inference."""
    validate_duckdb_workspace(yaml.safe_load((stage / "config.yaml").read_text()), stage)
    with (tempfile.TemporaryDirectory(prefix="elt-smoke-") as scratch,
          tempfile.TemporaryDirectory(prefix="elt-duckdb-", dir=local_root) as directory):
        workspace = Path(scratch) / "workspace"
        storage = Path(directory)
        storage.chmod(0o733)
        stage_duckdb_input(stage, workspace, storage, agent_feedback=agent_feedback)
        if (workspace / "check_streams.py").is_file() != agent_feedback:
            raise ValueError("stream checker does not match the agent feedback setting")
        smoke_solver(network, control_port, workspace, storage, agent)


def smoke_solver(network, control_port, workspace, storage, agent):
    container = "elt-duckdb-smoke-" + uuid4().hex[:12]
    mounts = ["--network", network, "-v", f"{workspace}:/workspace", "-v", f"{storage}:/duckdb"]
    image = agent_image(AgentConfig(agent=agent), "duckdb")
    try:
        if agent == "swe":
            start_private_swe(
                {"container_name": container, "image": image, "duckdb_control_port": control_port},
                mounts,
            )
        else:
            subprocess.run([
                "docker", "run", "--rm", "--detach", "--pull=never", "--name", container,
                *PRIVATE_SDK_DOCKER_FLAGS, "--pids-limit=256", "--memory=4g", "--cpus=2",
                "--tmpfs", "/tmp:rw,exec,nosuid,size=512m", "--tmpfs", "/root:rw,exec,nosuid,size=128m",
                *mounts, "-w", "/workspace", "--entrypoint", "sleep", image, "infinity",
            ], capture_output=True, check=True, timeout=45)
        script = """
import base64, duckdb, json, subprocess, urllib.request, yaml
from pathlib import Path
from urllib.error import HTTPError
config = yaml.safe_load(open('/workspace/config.yaml'))
workspace = Path('/workspace')
for name in ('documentation/duckdb_start.md', 'documentation/README.md',
             'documentation/destination_duckdb.md', 'wait_for_job.py', 'data_model.yaml', 'elt/main.tf'):
    assert (workspace / name).stat().st_size, name
assert any((workspace / 'schemas').iterdir())
profile = yaml.safe_load((workspace / 'profiles.yml').read_text())['elt_environment']
target = profile['outputs'][profile['target']]
assert target['path'] == '/duckdb/warehouse.duckdb' and target['schema'] == 'elt_models'
notes = (workspace / 'documentation/README.md').read_text()
assert 'same database and schema the raw source' not in ' '.join(notes.lower().split())
assert 'elt_models' in (workspace / 'documentation/duckdb_start.md').read_text()
if '## Transformation specification' in notes:
    assert 'elt_models' in notes and 'do not route marts' not in notes
assert config['duckdb']['config']['destination_path'].startswith('/local/')
c = config['Airbyte']['config']
pair = base64.b64encode((c['username'] + ':' + c['password']).encode()).decode()
def request(path, payload=None):
    req = urllib.request.Request(
        c['server_url'] + path, data=json.dumps(payload).encode() if payload else None,
        headers={'Authorization': 'Basic ' + pair, 'Content-Type': 'application/json'},
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as reply:
            return reply.status, json.load(reply)
    except HTTPError as exc:
        return exc.code, json.load(exc)
status, metadata = request('workspaces/' + c['workspace_id'])
assert status == 200 and metadata.get('dataResidency') in {'auto', 'us', 'eu'}
assert metadata['workspaceId'] == c['workspace_id'] and metadata['name'] == 'ELT workspace'
assert metadata.get('slug', 'elt-workspace') == 'elt-workspace'
assert request('/workspaces/' + c['workspace_id'])[0] == 200
assert request('workspaces')[0] == 403
assert request('/workspaces/outside-this-task')[0] == 403
status, error = request('sources', {'workspaceId': c['workspace_id'], 'configuration': {}})
assert status == 403 and 'assigned connector ID' in error['message']
body = {
    'workspaceId': c['workspace_id'],
    'definitionId': config['duckdb']['config']['definition_id'],
    'configuration': {'destination_path': '/duckdb/warehouse.duckdb'},
}
status, error = request('destinations', body)
assert status == 403 and 'duckdb.config.destination_path' in error['message'], (status, error)
status, error = request('destinations', {**body, 'workspaceId': 'outside-this-task'})
assert status == 403 and 'duckdb.config.destination_path' not in error['message'], (status, error)
directory = workspace / 'elt'
(directory / 'smoke.tf.json').write_text(json.dumps({
    'locals': {'settings': '${yamldecode(file("../config.yaml")).Airbyte.config}'},
    'provider': {'airbyte': {key: '${local.settings.' + key + '}' for key in ('server_url', 'username', 'password')}},
    'data': {'airbyte_workspace': {'scoped': {'workspace_id': c['workspace_id']}}},
    'output': {'residency': {'value': '${data.airbyte_workspace.scoped.data_residency}'}},
}))
subprocess.run(['terraform', 'init', '-input=false'], cwd=directory, check=True, timeout=180)
subprocess.run(['terraform', 'plan', '-input=false'], cwd=directory, check=True, timeout=120)
project = directory / 'smoke'
(project / 'models').mkdir(parents=True)
(project / 'dbt_project.yml').write_text(yaml.safe_dump({
    'name': 'smoke', 'version': '1.0.0', 'profile': 'elt_environment', 'config-version': 2,
    'models': {'smoke': {'+materialized': 'table'}},
}))
(project / 'models' / 'ready.sql').write_text('select 42 as answer')
subprocess.run(['dbt', 'run', '--profiles-dir', str(workspace)], cwd=project, check=True, timeout=40)
with duckdb.connect(target['path'], read_only=True) as db:
    assert db.execute('select answer from elt_models.ready').fetchall() == [(42,)]
"""
        subprocess.run(["docker", "exec", "-i", container, "python", "-"],
                       input=script, text=True, check=True, timeout=390, stdout=subprocess.DEVNULL)
    finally:
        subprocess.run(["docker", "rm", "-f", container], capture_output=True, timeout=120)


def run_attempt(args, record, label, api, credentials_file, airbyte_url, *, execute=None):
    task = record["task_id"]
    answer = Path(record["private"]) / "answer_key"
    public = Path(record["public"])
    original = args.suite / "bundle_duckdb"
    output = args.output / label / task
    output.mkdir(parents=True, exist_ok=True, mode=0o700)
    local_root = LOCAL_ROOT / "agent-feedback" if args.agent_feedback else LOCAL_ROOT
    airbyte_directory = "/local/agent-feedback" if args.agent_feedback else "/local"
    with tempfile.TemporaryDirectory(prefix="duckdb-eval-") as directory:
        root = Path(directory)
        release, inputs = root / "bundle", root / "installed"
        frozen = original / "private" / task
        stage = inputs / task
        project = _safe_project(task, "development", directory)
        network, solver_network = project + "-source-network", project + "-solver"
        rendered = frozen / "populations" / "development" / "rendered"
        source = GeneratedSources(
            release, task, "development", root, rendered, answer / "sources_serving.json",
            root / "compose.yaml", project, network,
        )
        compose = _compose_document(
            rendered_root=rendered, manifest_path=source.manifest_path,
            server_script=Path(source_server.__file__).resolve(), network=network,
        )
        safe_agent_network(compose, solver_network)
        manifest = read(source.manifest_path)
        configure_generated(compose, manifest, rendered)
        source.compose_path.write_text(yaml.safe_dump(compose))
        shared = read(TASKGEN / "secrets/airbyte-gateway.json")
        scoped = BasicCredential("airbyte", secrets.token_urlsafe(32))
        relay = "elt-duckdb-relay-" + uuid4().hex[:12]
        workspace_name = f"ELT DuckDB {label} {task[:70]} {uuid4().hex[:12]}"
        workspace = gateway = server = None
        probe_started = False
        try:
            workspace = api.create_workspace(workspace_name)
            config = yaml.safe_load((original / "public" / task / "config.yaml").read_text())
            _, definitions = prepare_airbyte(public, answer, task, api, workspace, config)
            definition = register_duckdb(api, workspace)
            definitions["destinations"] = {definition}
            config["duckdb"]["config"]["definition_id"] = definition
            config["duckdb"]["config"]["airbyte_directory"] = airbyte_directory
            airbyte = config["Airbyte"]["config"]
            airbyte.pop("snowflake_definition_id", None)
            airbyte.update(username=scoped.username, password=scoped.password, workspace_id=workspace,
                           server_url="http://elt-egress:7801/api/public/v1/")
            hosts = set(compose["services"])
            hosts.update(item["bucket"] for item in manifest["tables"].values()
                         if item.get("bucket"))
            gateway = DuckDBGateway(scoped, shared, workspace, definitions, hosts,
                                    config["duckdb"]["config"]["schema"],
                                    local_root=local_root, airbyte_directory=airbyte_directory)
            server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(gateway))
            Thread(target=server.serve_forever, daemon=True).start()
            verify_airbyte_gateway(server, scoped, workspace)
            source.start()
            source.seed()
            port = start_desktop_relay(relay, "elt-solver", server.server_port, "disabled.invalid",
                                       {"ELT_EVAL_SWE_IMAGE": IMAGE})
            connect_egress(relay, solver_network)
            shutil.copytree(original / "public" / task, release / "public" / task)
            released = release / "public" / task / "config.yaml"
            release_config = yaml.safe_load(released.read_text())
            release_config["duckdb"]["config"]["definition_id"] = definition
            released.write_text(yaml.safe_dump(release_config, sort_keys=False))
            shutil.copytree(frozen, release / "private" / task, copy_function=os.link)
            shutil.copytree(released.parent, stage)
            (stage / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
            runtime = root / "grader-runtime.json"
            write(runtime, {
                "release_dir": str(release), "task_id": task, "workspace_id": workspace,
                "definition_id": definition, "airbyte_url": airbyte_url,
                "airbyte_credentials_file": str(credentials_file), "local_root": str(local_root),
                "airbyte_directory": airbyte_directory,
                "development": {key: str(value) for key, value in asdict(source).items()},
            })
            if args.smoke:
                runtime_smoke(solver_network, port, stage, local_root=local_root,
                              agent=getattr(args, "agent", "swe"), agent_feedback=args.agent_feedback)
                return AttemptResult.SCORED
            probe_started = True
            result = (execute or run_probe)(
                release=release, inputs=inputs, output=output, network=solver_network, port=port,
                runtime=runtime, label=label, local_root=local_root, agent_feedback=args.agent_feedback,
                **({"agent": getattr(args, "agent", "swe"),
                    "agent_python": getattr(args, "agent_python", None)} if execute is None else {}),
            )
            result = discard_gateway_failure(output, task, result, gateway)
            if result["groups_discarded"]:
                print(f"{label} {task} unscored: {result['per_task'][task]}", flush=True)
                reasons = result.get("discard_reasons_by_task", {}).get(task, [])
                if reasons and SWE_STARTUP_FAILURES.issuperset(reasons):
                    return AttemptResult.STARTUP_FAILURE
                return AttemptResult.UNSCORED
            print(f"{label} {task} reward={result['mean_reward']}", flush=True)
            return AttemptResult.SCORED
        except AirbyteError as error:
            if probe_started or not is_transient_airbyte_error(error):
                raise
            reason = "airbyte_setup_unavailable"
            write(output / "summary.json", {
                "model": MODELS[label][0] if label in MODELS else label,
                "rollouts": 0, "groups_discarded": 1,
                "per_task": {task: reason}, "discard_reasons_by_task": {task: [reason]},
            })
            print(f"{label} {task} unscored: {reason}", flush=True)
            return AttemptResult.STARTUP_FAILURE
        finally:
            try:
                if server:
                    server.shutdown()
                    server.server_close()
                if gateway:
                    save_gateway_requests(output, gateway)
                    try:
                        settle_jobs(api, sorted(set(gateway.job_connections.values())), timeout=180, cancel=True)
                    except AirbyteError as error:
                        if not is_transient_airbyte_error(error):
                            raise
                        print(f"{label} {task} Airbyte unavailable while checking development jobs", flush=True)
                    except TimeoutError:
                        print(f"{label} {task} development jobs exceeded their cleanup deadline", flush=True)
            finally:
                try:
                    subprocess.run(["docker", "rm", "-f", relay], capture_output=True, timeout=25)
                    source.stop()
                finally:
                    cleanup_workspace(api, output, workspace, workspace_name)


def cleanup_workspace(api, output, workspace, workspace_name):
    receipt = output / f"cleanup-{workspace_name.split()[-1]}.json"
    try:
        if workspace is None:
            matches = [row["workspaceId"] for row in api.list_workspaces()
                       if row.get("name") == workspace_name]
            if len(matches) > 1:
                raise ValueError("multiple Airbyte workspaces matched a single attempt")
            if matches:
                workspace = matches[0]
        if workspace:
            api.delete_workspace(workspace)
        receipt.unlink(missing_ok=True)
    except AirbyteError as error:
        if not is_transient_airbyte_error(error):
            raise
        write(receipt, {"workspace_id": workspace, "workspace_name": workspace_name})
        print("Airbyte workspace cleanup deferred until the API is reachable", flush=True)


def run_with_startup_retry(args, record, label, api, credentials_file, url):
    result = run_attempt(args, record, label, api, credentials_file, url)
    if result is not AttemptResult.STARTUP_FAILURE:
        return result
    task = record["task_id"]
    output = args.output / label / task
    archive = Path(tempfile.mkdtemp(prefix="startup-failure-", dir=output))
    for filename in ("summary.json", "probe.log"):
        if (output / filename).is_file():
            (output / filename).replace(archive / filename)
    print(f"retrying {label} {task} with fresh runtime after pre-inference failure", flush=True)
    return run_attempt(args, record, label, api, credentials_file, url)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", required=True, type=lambda value: Path(value).resolve())
    parser.add_argument("--output", required=True, type=lambda value: Path(value).resolve())
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--task-id", action="append")
    parser.add_argument("--model", choices=MODELS, help="Run only this model.")
    parser.add_argument("--agent", choices=DUCKDB_AGENTS, default="swe")
    parser.add_argument("--agent-python", type=Path, help="Python interpreter for the selected agent worker.")
    parser.add_argument("--agent-feedback", action="store_true")
    parser.add_argument("--checkpoint-after", type=int, choices=range(1, 101), metavar="SCORES",
                        help="Pause after this many scored attempts in the selected models and tasks.")
    parser.add_argument("--retry-unscored", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.limit <= 50:
        parser.error("--limit must be between 1 and 50")
    labels = ("smoke",) if args.smoke else (args.model,) if args.model else DEFAULT_MODELS
    if not args.smoke:
        try:
            check_saved_scores(args.output, labels, args.agent, args.agent_feedback)
        except ValueError as exc:
            parser.error(str(exc))
    for label in labels:
        if label == "smoke":
            continue
        model, renderer = MODELS[label]
        if renderer == "tml_v0" and not inkling_tokenizer_ready(model):
            parser.error(f"{model} requires Cookbook support for the H200k tokenizer.")
    args.output.mkdir(parents=True, exist_ok=True, mode=0o700)
    if args.agent_feedback:
        (LOCAL_ROOT / "agent-feedback").mkdir(mode=0o711, exist_ok=True)
    roster = args.suite.parent / "elt_bench_gpt4o"
    records = list(read(roster / "readiness.json")["records"].values())
    records.sort(key=lambda row: (not row["task_id"].startswith("dbt__snapchat_ads__"), row["task_id"]))
    if args.task_id:
        records = [record for record in records if record["task_id"] in args.task_id]
        if len(records) != len(set(args.task_id)):
            parser.error("every --task-id must identify a task in the frozen roster")
    records = records[:1 if args.smoke else args.limit]
    priority = priority_tasks(args.output)
    records.sort(key=lambda row: row["task_id"] not in priority)
    env = environment_variables()
    url = env["AIRBYTE_HARNESS_URL"]
    credentials_file = TASKGEN / "secrets/airbyte-base.json"
    credential = read(credentials_file)
    api = ReplayAirbyteClient(url, token_provider=access_token_provider(
        url, credential["client_id"], credential["client_secret"],
    ), timeout=100)
    def evaluate(record, label):
        with (roster / "spider-runtime.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with airbyte_lease("airbyte-attempt.lock"):
                for receipt in args.output.glob("*/*/cleanup-*.json"):
                    saved = read(receipt)
                    cleanup_workspace(api, receipt.parent, saved["workspace_id"], saved["workspace_name"])
                print(f"starting {label} {record['task_id']}", flush=True)
                return run_with_startup_retry(args, record, label, api, credentials_file, url)

    def checkpoint_reached():
        if args.checkpoint_after is None or args.smoke:
            return False
        completed = check_saved_scores(
            args.output, labels, args.agent, args.agent_feedback,
            task_ids={record["task_id"] for record in records},
        )
        scores = sorted(str(path.relative_to(args.output)) for path in completed)
        if len(scores) < args.checkpoint_after:
            return False
        write(args.output / f"checkpoint-{args.checkpoint_after:02d}.json", {
            "status": "awaiting_review", "scored_attempts": len(scores), "results": scores,
        })
        print(f"Paused at {len(scores)} scored attempts for environment review", flush=True)
        return True

    pending = []
    startup_failures = 0
    for record in records:
        for label in labels:
            if checkpoint_reached():
                return
            summary = args.output / label / record["task_id"] / "summary.json"
            if summary.is_file():
                saved = read(summary)
                if not saved["groups_discarded"]:
                    check_saved_score(summary, saved, startup_identity(args.agent, args.agent_feedback))
                    continue
                if args.checkpoint_after is not None and not args.retry_unscored:
                    pending.append((record, label))
                    continue
            elif args.retry_unscored:
                continue
            result = evaluate(record, label)
            if result is AttemptResult.STARTUP_FAILURE:
                startup_failures += 1
            elif result is AttemptResult.UNSCORED:
                pending.append((record, label))
    if checkpoint_reached():
        return
    unscored = startup_failures + len(pending)
    if not args.retry_unscored:
        unscored = startup_failures
        for record, label in pending:
            summary = args.output / label / record["task_id"] / "summary.json"
            if summary.is_file():
                saved = read(summary)
                if not saved["groups_discarded"]:
                    check_saved_score(summary, saved, startup_identity(args.agent, args.agent_feedback))
                    continue
            unscored += evaluate(record, label) is not AttemptResult.SCORED
            if checkpoint_reached():
                return
    if unscored:
        raise SystemExit(f"Evaluation finished with {unscored} unscored attempts after retry")
    print("complete", flush=True)


if __name__ == "__main__":
    main()
