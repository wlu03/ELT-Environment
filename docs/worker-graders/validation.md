# Grader checks and limits

**Use two graders on the study host.** The live checks on 2026-12-18 covered two workers with synthetic inputs. Six-way capacity and benchmark speedup remain unmeasured.

## What passed

- Each evaluator could reach its own workspace through its scoped gateway. Neither grader could see the other test workspace.
- Both graders held their own grading locks for **13.36 seconds** at the same time. The serial and parallel dbt checks returned the same scores, 1.0 and 0.5.
- The Airbyte replays overlapped for **412.69 seconds**. The two DuckDB outputs contained the expected two and three rows.

| Paired sync measurement | Worker 1 | Worker 2 |
|---|---:|---:|
| Replay duration | 421.52 s | 412.69 s |
| Peak sampled anonymous RAM | 6.44 GiB | 6.05 GiB |
| Peak sampled RAM including cache | 16.00 GiB | 16.00 GiB |
| Average CPU cores used | 1.36 | 1.45 |
| Out-of-memory kills | 0 | 0 |

Find the raw checks in `.state/grader-workers/` under `parity-*.json`, `sync-*.json` and `resources-*.jsonl`. Keep that directory private. It also holds administrator credentials and the workers’ data.

## Before adding a worker

1. Check `free -h`. Provisioning requires 24 GiB available above the larger of 4 GiB and 10% of host RAM. Each node has a 16 GiB RAM limit and four CPU cores.
2. Check `df -h .state /`. Provisioning requires 35 GiB free on the pool filesystem and 9 GiB on the root filesystem.
3. Check `cat /proc/pressure/io`. At `full avg60` of 10% or higher, the queue allows a new start only when no tasks are active. Existing tasks continue. Disk waits rose during the paired test while other workloads were active.

## Troubleshooting

| Symptom | First action |
|---|---|
| A grader is already in use | Wait for its current task to finish. The same lock also protects setup and validation. |
| Missing or mismatched node, mount or API | Check the [pool checkout](README.md). The expected mounts are under `.state/grader-workers/elt-grader-NN/`. API ports are 18101–18106 and gateway ports are 18201–18206 on loopback. |
| Gateway unavailable on an idle worker | Run `up` again from the owning checkout, then run `check`. |
| File-watch initialization fails | Read `sysctl fs.inotify.max_user_instances`. This host needed an increase from 128 to 2048 for one boot. Provisioning leaves kernel settings unchanged. |
| Only one task starts | Check the [queue limits](pilot.md), free disk, host load and I/O pressure. A second ready grader can sit idle while these limits apply. |

[Return to the worker commands](README.md)
