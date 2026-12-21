# Use the graders in a pilot

**Open two terminals in the [pool checkout](README.md).** Start with two healthy graders and a fresh, prepared pilot directory. The shared grader remains the default.

## 1. Check the inputs

Use the same directory in both terminals. Replace `results/grader-isolation` below with your prepared directory. Keep earlier pilot results separate.

| Required input | What to check |
|---|---|
| `manifest.json` | The 110 pairs use `experiment_version: "after"`, `explicit_finish: true` and an initial `execution_commit: null`. The launcher records the commit and grading mode on first start. |
| `task_selection.json` | Its SHA-256 matches `selection_sha256` in the manifest. |
| `validation/logging_validation.json` | Use the actual preflight decision and capacity measurements. `ready_for_preflight` controls launch. `preflight_cap` covers the first 11 runs and `validated_capacity` covers the rest. |
| `experiment_status.json` and `resource_usage/` | Initialize the status file and create the metrics directory before starting the monitor. |
| Local runtime | Use a clean checkout with the study assets under `.state/elt-bench-100/assets`, the benchmark in `.state/study/ELT-Bench`, worker environments, solver images and model access. |

## 2. Check the queue without starting tasks

In **terminal 1**, run the dependency check. A successful check exits with code zero. It checks the roster, images, connectors and services. The launch step separately enforces the validation gate and Git revision.

```bash
export ELT_PILOT_RESULTS="$PWD/results/grader-isolation"
export ELT_GRADER_WORKERS=2
pilot/with-docker.sh python pilot/run.py --check
```

## 3. Start the DuckDB permission monitor

In **terminal 2**, run the monitor from the same checkout. Leave it running for the pilot.

```bash
export ELT_PILOT_RESULTS="$PWD/results/grader-isolation"
.venv/bin/python pilot/volume_acl.py
```

## 4. Launch the prepared pilot

In **terminal 1**, run the queue. **This starts model requests.** Use the same settings to resume a cleanly paused queue.

```bash
pilot/with-docker.sh python pilot/run.py
```

The queue assigns each attempt one free grader. The worker count and the validated limit both cap concurrency. The launcher assigns `ELT_GRADER_WORKER` to each child process. Leave that singular variable unset in the queue shell.

## 5. Confirm the assignment

Read `experiment_status.json` in the results directory. Open a running task’s `trajectories/<harness>/<task>/repeat-01/metadata.json` and look for these fields.

```json
{"grader_worker": 1, "grader_node": "elt-grader-01-control-plane"}
```

Concurrent tasks should show different worker numbers. If the queue reports an interrupted attempt, preserve the directory and inspect its logs before resuming. [Troubleshoot worker availability](validation.md#troubleshooting).
