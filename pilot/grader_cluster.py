"""Provision isolated persistent kind workers without changing the existing abctl deployment."""

import hashlib
import json
import os
import shutil
import socket
import subprocess
import tempfile
import uuid
from pathlib import Path

import psutil
import yaml

from elt_environment.grader_worker import POOL

BASE = Path(__file__).resolve().parents[1]
CHART = Path.home() / ".airbyte/abctl/.helmcache/airbyte-2.6.1.tgz"
CHART_HASH = "45a916f8fc53a99557157fa420e0c47b689af24ae20072e8443ad24936b5096a"
NODE = (
    "kindest/node:v1.32.2@sha256:f226345927d7e348497136874b6d207e0b32cc52154ad8323129352923a3142f"
)
NAMESPACE = "airbyte-abctl"
# Read-only image export. Neither live database files nor Kubernetes secrets are copied.
IMAGES = (
    *(
        f"airbyte/{name}:2.6.1"
        for name in (
            "bootloader",
            "connector-sidecar",
            "container-orchestrator",
            "cron",
            "server",
            "worker",
            "workload-api-server",
            "workload-init-container",
            "workload-launcher",
        )
    ),
    "airbyte/db:1.7.0-17",
    "airbyte/manifest-server:7.50.1",
    "airbyte/source-declarative-manifest:6.33.4",
    "airbyte/source-mongodb:1.5.19",
    "airbyte/source-postgres:3.8.5",
    "airbyte/source-s3:4.15.20",
    "temporalio/admin-tools:1.30.8",
    "temporalio/server:1.30.8",
    "local/elt-destination-duckdb:0.6.0-state-alias-bounded-v4",
    "local/elt-pilot-file:0.6.0-ca-temporal1",
    "local/elt-source-postgres:3.8.5-bounded-fetch",
)
GIB = 2**30


def run(*cmd, timeout=180, **kwargs):
    result = subprocess.run(cmd, check=True, timeout=timeout, stdout=subprocess.PIPE, **kwargs)
    return result.stdout.decode().strip()


def kube(worker, *cmd, **kwargs):
    return run("docker", "exec", "-i", worker.node, "kubectl", "-n", NAMESPACE, *cmd, **kwargs)


def kind_settings(worker):
    return {
        "kind": "Cluster",
        "apiVersion": "kind.x-k8s.io/v1alpha4",
        "nodes": [
            {
                "role": "control-plane",
                "image": NODE,
                "extraMounts": [
                    {
                        "hostPath": str(worker.root / "data"),
                        "containerPath": "/var/local-path-provisioner",
                    }
                ],
                "extraPortMappings": [
                    {
                        "containerPort": 30081,
                        "hostPort": worker.api_port,
                        "listenAddress": "127.0.0.1",
                        "protocol": "TCP",
                    }
                ],
            }
        ],
    }


def ensure_space():
    vm = psutil.virtual_memory()
    if vm.available < max(vm.total * 0.10, 4 * GIB) + 24 * GIB:
        raise RuntimeError("Insufficient memory for another control plane and worker")
    if shutil.disk_usage(POOL).free < 35 * GIB or shutil.disk_usage("/").free < 9 * GIB:
        raise RuntimeError("Insufficient disk headroom for another control plane")


def provision_node(worker):
    root = worker.root
    kubeconfig = root / "kubeconfig"
    node_id = root / "node-id"
    if node_id.exists():
        if node_id.read_text() != worker.check_node():
            raise RuntimeError("Provisioning record and node disagree")
        return
    ensure_space()
    for port in [worker.api_port, worker.gateway_port]:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", port))
    if run("docker", "ps", "-aq", "--filter", f"name=^/{worker.node}$"):
        raise RuntimeError("Refusing to adopt a pre-existing cluster")
    var = root / "var"
    var.mkdir(exist_ok=True)
    (root / "data").mkdir(exist_ok=True)
    worker.storage.mkdir(mode=0o711, exist_ok=True)
    if var.is_symlink() or worker.storage.resolve() != worker.storage:
        raise RuntimeError("Refusing redirected mounts")
    volume = worker.name + "-var"
    run(
        "docker",
        "volume",
        "create",
        "--driver",
        "local",
        "--opt",
        "type=none",
        "--opt",
        "o=bind",
        "--opt",
        f"device={var}",
        "--label",
        f"elt.worker={worker.name}",
        volume,
    )
    (spec,) = json.loads(run("docker", "volume", "inspect", volume))
    if spec["Options"] != {"type": "none", "o": "bind", "device": str(var)} or (
        spec["Labels"].get("elt.worker") != worker.name
    ):
        raise RuntimeError("Unexpected backing volume")
    env = dict(
        os.environ,
        PATH=f"{BASE}/pilot/kind-bin:" + os.environ["PATH"],
        ELT_KIND_NAME=worker.name,
        KIND_EXPERIMENTAL_PROVIDER="docker",
        KIND_EXPERIMENTAL_DOCKER_NETWORK=worker.name + "-net",
        KUBECONFIG=str(kubeconfig),
    )
    run(
        BASE / ".state/bin/kind",
        "create",
        "cluster",
        "--name",
        worker.name,
        "--kubeconfig",
        kubeconfig,
        "--config=-",
        "--wait=180s",
        "--verbosity=0",
        input=yaml.safe_dump(kind_settings(worker)).encode(),
        env=env,
        timeout=360,
    )
    node_id.write_text(worker.check_node())


def image_archive(refs):
    key = hashlib.sha256(json.dumps(refs, sort_keys=True).encode()).hexdigest()
    return POOL / f"amd64-{key}.oci"


def preload(worker):
    prefix = ["ctr", "-n", "k8s.io", "images"]

    def inventory(node):
        listing = run("docker", "exec", node, *prefix, "ls")
        return {a[0]: a[2] for line in listing.splitlines()[1:] if len(a := line.split()) >= 3}

    reference = inventory("airbyte-abctl-control-plane")
    expected = {"docker.io/" + i: reference["docker.io/" + i] for i in IMAGES}
    have = inventory(worker.node)
    # Kind discards compressed layers fetched through CRI. The six manually imported
    # connectors remain exportable. Fetch other images by their exact digest once.
    donor = "airbyte-abctl-control-plane"
    if worker.number > 1:
        from elt_environment.grader_worker import GraderWorker

        first = GraderWorker(1)
        first.verify()
        donor = first.node
    exportable = set()
    for line in run("docker", "exec", donor, *prefix, "check").splitlines():
        cols = line.split()
        if len(cols) >= 4 and cols[3] == "complete" and expected.get(cols[0]) == cols[2]:
            exportable.add(cols[0])
    missing = set(expected) - set(have)
    refs = sorted(missing & exportable)
    if refs and worker.number > 1:
        # Keep only the pinned image archive outside the workers' private mounts.
        # Hard-link it for import so concurrent readers do not duplicate 4+ GiB.
        cache = image_archive({ref: expected[ref] for ref in refs})
        if not cache.exists():
            with tempfile.NamedTemporaryFile(dir=first.root / "data", suffix=".oci") as archive:
                path = "/var/local-path-provisioner/" + Path(archive.name).name
                run(
                    "docker",
                    "exec",
                    donor,
                    *prefix,
                    "export",
                    "--local",
                    "--platform",
                    "linux/amd64",
                    path,
                    *refs,
                    timeout=1800,
                )
                try:
                    os.link(archive.name, cache)
                except FileExistsError:
                    pass
        if cache.is_symlink() or not cache.is_file() or cache.stat().st_uid != os.getuid():
            raise RuntimeError("Invalid image archive")
        dest = worker.root / "data" / (uuid.uuid4().hex + ".oci")
        os.link(cache, dest)
        try:
            run(
                "docker",
                "exec",
                worker.node,
                *prefix,
                "import",
                "--local",
                "--platform",
                "linux/amd64",
                f"/var/local-path-provisioner/{dest.name}",
                timeout=1800,
            )
        finally:
            dest.unlink()
    elif refs:
        with subprocess.Popen(
            [
                "docker",
                "exec",
                donor,
                *prefix,
                "export",
                "--local",
                "--platform",
                "linux/amd64",
                "-",
                *refs,
            ],
            stdout=subprocess.PIPE,
        ) as source:
            try:
                run(
                    "docker",
                    "exec",
                    "-i",
                    worker.node,
                    *prefix,
                    "import",
                    "--local",
                    "--platform",
                    "linux/amd64",
                    "-",
                    stdin=source.stdout,
                    timeout=1200,
                )
            finally:
                source.stdout.close()
            if source.wait(timeout=30):
                raise RuntimeError("Incomplete pilot image export")
    for ref in sorted(missing - exportable):
        if ref.startswith("docker.io/local/"):
            raise RuntimeError(f"Missing local build {ref}")
        digest = ref.rsplit(":", 1)[0] + "@" + expected[ref]
        print(worker.name, "fetching", ref, flush=True)
        run(
            "docker",
            "exec",
            worker.node,
            *prefix,
            "pull",
            "--platform",
            "linux/amd64",
            digest,
            timeout=480,
        )
        run("docker", "exec", worker.node, *prefix, "tag", digest, ref)
    have = inventory(worker.node)
    if wrong := [ref for ref, digest in expected.items() if have.get(ref) != digest]:
        raise RuntimeError(f"Image digest mismatch: {wrong}")


def install(worker):
    if hashlib.sha256(CHART.read_bytes()).hexdigest() != CHART_HASH:
        raise RuntimeError("Unexpected Airbyte Helm chart")
    provision_node(worker)
    worker.storage.chmod(0o711)
    print(worker.name, "importing pinned images", flush=True)
    preload(worker)
    ns = {"apiVersion": "v1", "kind": "Namespace", "metadata": {"name": NAMESPACE}}
    kube(worker, "apply", "-f", "-", input=json.dumps(ns).encode())
    for filename in ("local-volume.yaml", "grader-storage.yaml"):
        kube(worker, "apply", "-f", "-", input=(BASE / "pilot" / filename).read_bytes())
    installation = worker.root / "installation-id"
    if not installation.exists():
        installation.write_text(str(uuid.uuid4()))
    values = {
        "global": {
            "airbyteUrl": worker.api.removesuffix("/api/public/v1/"),
            "auth": {"enabled": True},
            "env_vars": {"AIRBYTE_INSTALLATION_ID": installation.read_text()},
            "jobs": {"resources": {"limits": {"cpu": "3", "memory": "4Gi"}}},
            "storage": {"type": "local"},
        },
        "postgresql": {"image": {"tag": "1.7.0-17"}},
        "airbyte-bootloader": {"env_vars": {"PLATFORM_LOG_FORMAT": "json"}},
        "server": {"env_vars": {"WEBAPP_URL": "http://airbyte-abctl-airbyte-server-svc"}},
    }
    print(worker.name, "starting Airbyte", flush=True)
    helm = BASE / ".state/bin/helm"
    run(
        helm,
        "upgrade",
        "--install",
        NAMESPACE,
        CHART,
        "--namespace",
        NAMESPACE,
        "--kubeconfig",
        worker.root / "kubeconfig",
        "--timeout=12m",
        "--wait",
        "--values=-",
        input=yaml.safe_dump(values).encode(),
        timeout=760,
    )
    svc = json.loads(
        kube(worker, "get", "service", "airbyte-abctl-airbyte-server-svc", "-o", "json")
    )
    service = {
        "apiVersion": "v1",
        "kind": "Service",
        "metadata": {"name": "elt-api"},
        "spec": {
            "type": "NodePort",
            "selector": svc["spec"]["selector"],
            "ports": [{"port": 8001, "targetPort": "http", "nodePort": 30081}],
        },
    }
    kube(worker, "apply", "-f", "-", input=json.dumps(service).encode())
    kube(
        worker,
        "patch",
        "cm",
        "airbyte-abctl-airbyte-env",
        "--type=merge",
        "-p",
        '{"data":{"JOB_KUBE_LOCAL_VOLUME_ENABLED":"true"}}',
    )
    services = ["deployment/airbyte-abctl-" + x for x in ("workload-launcher", "worker", "server")]
    for svc in services:
        kube(worker, "rollout", "restart", svc)
    for svc in services:
        kube(worker, "rollout", "status", svc, "--timeout=300s", timeout=325)
    # The same version registration that the reference setup performs, scoped to this cluster.
    run("bash", BASE / "pilot/manifest-image.sh", worker.node)
