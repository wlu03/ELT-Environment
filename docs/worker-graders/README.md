# Run one Airbyte grader per worker

**Check the two existing graders first.** On the study host, run this from the checkout that owns the pool. It takes a few seconds and starts no tasks.

```bash
cd /mydata/ELT-Environment-worker-graders
pilot/with-docker.sh python pilot/worker_graders.py check --workers 2
```

```text
elt-grader-01 ready
elt-grader-02 ready
```

**Both ready?** [Use the graders in a new pilot](pilot.md). Each worker keeps its own Airbyte instance, gateway, credentials and lock. Each task gets a fresh workspace and DuckDB path. Two workers can grade at once.

## Set up a new pool

Skip this section if both graders are ready. Use the repository root on a Linux x86-64 host with Docker. A second checkout on the same host cannot claim the same container names and ports.

1. Follow the [study setup](../harness-tax.md#setup-and-run). The wrapper expects the coordinator in `.venv` and the pinned taskgen checkout in `.state/study/ELT-taskgen`.
2. Check that `airbyte-abctl-control-plane` has the study images, including the rebuilt File connector. Keep the Airbyte 2.6.1 chart in `~/.airbyte/abctl/.helmcache/airbyte-2.6.1.tgz`.
3. Install the pinned local tools and start two graders. Allow about **45 minutes** on hardware like the study host.

```bash
pilot/grader-tools.sh
pilot/with-docker.sh python pilot/worker_graders.py up --workers 2
pilot/with-docker.sh python pilot/worker_graders.py check --workers 2
```

`up` reuses healthy graders. It provisions one new instance at a time. The first instance imports the study connectors and pulls the remaining images by digest. Later instances reuse cached images.

## Verify isolation while the graders are idle

Run these checks after setup or a configuration change. Both use synthetic data and consume no model tokens. The sync check also needs the study test CA and the local `python:3.12-slim` image. The score check uses `.state/acl/bin/setfacl`.

| Check | Expected result | Time on this host |
|---|---|---|
| `test` | Two private workspaces. Serial and parallel scores both equal `[1.0, 0.5]`. | About 30 seconds |
| `sync` | Overlapping File-to-DuckDB replays. Worker 1 loads two rows and worker 2 loads three. | About 9 minutes |

```bash
pilot/with-docker.sh python pilot/worker_graders.py test --workers 2
pilot/with-docker.sh python pilot/worker_graders.py sync --workers 2
```

Each command prints the path to its JSON results. [See the measured results and resource limits](validation.md).

## Add workers when needed

**Start with two.** Disk stalls increased during the paired sync. Six is the software limit. Only two have passed live validation on this host.

To provision six total, allow **60–90 minutes** for the four additional instances.

```bash
pilot/with-docker.sh python pilot/worker_graders.py up --workers 6
pilot/with-docker.sh python pilot/worker_graders.py check --workers 6
```

Repeat the isolation checks with the new count before raising queue capacity. Provisioning alone leaves running queues unchanged.
