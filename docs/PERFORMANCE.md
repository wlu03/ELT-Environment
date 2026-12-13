# What changed in ELT replay and agent startup

Preparing and serving the 193 REST streams took **15.83 seconds** without
persistent caching, down from 686.08 seconds. With a warm cache the same
work took **2.98 seconds**. Serving the prepared pages alone was 412 times
faster. A separate 100-turn scripted SWE session took **7.32 seconds**,
down from 50.51 seconds. The trials exclude model sampling and paid services.

The [workload snapshot](../benchmarks/results/workload.json) covers 255
scored attempts on 24 tasks across 11 harnesses through December 12, 2026.
A typical attempt lasted 500 seconds and made 50 model calls. The 90th
percentiles were 1,097 seconds and 100 calls. The snapshot counts three
unscored attempts separately. Model latency, live syncs and warehouse work
remain outside the replay timings. No complete live trial demonstrated a
100-fold speedup or a 99.9% reduction across all resources.

## Timings and memory

Measurements used an 18-core Apple Silicon host with 48 GiB of RAM and APFS.
Times are medians of three runs unless marked otherwise. Memory is peak
resident size in decimal MB. Each row has its own timer. Several REST
rows cover the same work.

| Workload | Seconds before → after | Speedup | CPU seconds before → after | Peak MB before → after |
| --- | ---: | ---: | ---: | ---: |
| [Serve 1,048 REST pages](../benchmarks/results/rest.json) | 648.97 → 1.58 | 412× | 639.61 → 0.42 | 1,620 → 34 |
| [Prepare and serve, cache disabled](../benchmarks/results/rest.json) | 686.08 → 15.83 | 43.3× | 677.58 → 14.40 | 1,620 → 345 |
| [Prepare and serve, empty cache](../benchmarks/results/rest-cold.json) | 686.08 → 18.44 | 37.2× | 677.58 → 16.53 | 1,620 → 352 |
| [Prepare and serve, warm cache](../benchmarks/results/rest-warm.json) | 686.08 → 2.98 | 230× | 677.58 → 1.55 | 1,620 → 134 |
| [Stream two MongoDB tables to a hashing sink](../benchmarks/results/mongo.json) | 34.27 → 9.69 | 3.54× | 33.54 → 9.35 | 5,383 → 248 |
| [Export 208 CSV files from DuckDB](../benchmarks/results/exports.json) | 15.86 → 13.56 | 1.17× | 13.59 → 11.75 | 1,457 → 668 |
| [Import the CLI and discover 50 tasks, five runs](../benchmarks/results/startup-roster.json) | 1.88 → 0.23 | 8.08× | 1.78 → 0.23 | 366 → 71 |
| [Render 1,352 recorded Qwen prompts](../benchmarks/results/prompts.json) | 46.85 → 2.91 | 16.1× | 46.39 → 2.88 | 914 → 874 |
| [Scripted SWE session, 100 turns](https://github.com/wlu03/ELT-Eval/blob/38fb16bd47abdf47a4b71cabc8b3ccdc90b38f53/benchmarks/results/episode-100.json) | 50.51 → 7.32 | 6.90× | 13.19 → 3.76 | 59 → 59 |
| [Check 13,692 generated plans](https://github.com/wlu03/ELT-taskgen/blob/6686ddffce97afb7ef9bb74b868cbff7d05dcd81/benchmarks/results/plans.json) | 274.12 → 13.27 | 20.7× | 289.97 → 13.08 | 108 → 114 |
| [Execute 250 populations and references](https://github.com/wlu03/ELT-taskgen/blob/6686ddffce97afb7ef9bb74b868cbff7d05dcd81/benchmarks/results/reference.json) | 577.96 → 125.86 | 4.59× | 571.77 → 125.24 | 1,038 → 499 |
| [Check 3,260 rewards](https://github.com/wlu03/ELT-taskgen/blob/6686ddffce97afb7ef9bb74b868cbff7d05dcd81/benchmarks/results/rewards.json) | 50.47 → 12.41 | 4.07× | 49.87 → 12.13 | 138 → 123 |

The REST client verified 8,798,969 rows over loopback. Serving wall time
includes consumption and verification. Server CPU excludes the client.
The REST timers exclude imports and process startup. Peak memory includes
imports and records the largest individual process. The scripted SWE
session used the same actions, observations, final file and submission
status. Its memory use was essentially unchanged. Plan checks used 6 MB
more at peak. None of the speedups should be multiplied.

### Startup without cloud dependencies

The [offline workspace audit](https://github.com/wlu03/ELT-taskgen/blob/6686ddffce97afb7ef9bb74b868cbff7d05dcd81/benchmarks/scoped_startup.py) imports a
shared gateway and installer. Deferring the Snowflake SDK and cryptography
imports until a cloud attempt starts cut the median cold import from
0.81 to 0.36 seconds and peak memory from 180 to 90 MB. The complete
50-task audit went from 2.05 to 1.63 seconds and from 200 to 113 MB.
Five import pairs and three audit pairs alternated order. Both sides
used the same Python 3.14.5 interpreter with the connector installed.
The comparison used taskgen revisions [1876994](https://github.com/wlu03/ELT-taskgen/blob/1876994b53f6202bea2c7e723ec34ced67a8de9e/tools/elt_bench/attempt.py)
and [6686ddf](https://github.com/wlu03/ELT-taskgen/blob/6686ddffce97afb7ef9bb74b868cbff7d05dcd81/tools/elt_bench/attempt.py). Each audit matched the
[reviewed roster](https://github.com/wlu03/ELT-taskgen/blob/6686ddffce97afb7ef9bb74b868cbff7d05dcd81/benchmarks/results/scoped-startup.json).

## Storage and transfer

| Measurement | Before | After | Scope |
| --- | ---: | ---: | --- |
| [REST response bodies](../benchmarks/results/rest.json) | 1.121 GB | 178 MB | Gzip, with 193 connections instead of 1,048 |
| [135 HTTPS revalidations](../benchmarks/results/files.json) | 32.70 MB | 0 body bytes | Conditional requests still send headers |
| [13 Parquet trailer reads](../benchmarks/results/files.json) | 376,596 B | 104 B | Byte ranges |
| [Staged sources](../benchmarks/results/imports-bulk.json) | 20.50 GB | 4.94 GB | Sum of 100 tasks, with 211 MB left after import |
| [Terraform provider per new attempt](../benchmarks/results/provider.json) | 43.78 MB | 100 B | The image retains one shared copy |
| [SWE checkpoint writes](../benchmarks/results/checkpoints.json) | 6.677 GB | 444 MB | Cumulative writes on a clone-capable volume |

Filling a cache costs time and disk space. Persistent caches are optional
and need a trusted location outside solver mounts. The full REST cache
uses about 179 MB. The full MongoDB cache uses about 1.31 GB. The
[historical storage audit](../benchmarks/results/provider-storage.json)
was read-only. Existing attempts were left in place.

## What the checks establish

The [startup guide](AGENT_STARTUP.md) describes the common task wording,
optional feedback and separate worker environments. The
[workspace audit](../benchmarks/results/agent-inputs.json) covers 100
published and 50 generated inputs. The [standard](../benchmarks/results/agent-session.json)
and [feedback](../benchmarks/results/agent-feedback.json) client checks
use scripted responses, real clients and local tools. They verify startup
and submission paths. They cannot establish equal model performance.

The [reward controls](../benchmarks/results/reward-isolation.json) compare
a computed transformation, a constant and a prefilled development table.
Only the computed transformation earned credit. The original published
suite uses a single dataset, so a memorized output could still match.
Keep the generated multi-population results separate. Report missing tasks,
infrastructure failures, retries and budgets alongside scores.

Use the [tested revisions and assets](../README.md#inkling-on-elt-bench)
and [replay instructions](../benchmarks/README.md#quick-check). The
[mutation](../benchmarks/results/marts.json) and
[export round-trip](../benchmarks/results/roundtrip.json) references use the
original Stage 2 comparator. These are controls for grading compatibility.
The three new runs had median peaks of 2,297 MB for the mutation check
and 2,302 MB for the round trip, up from 2,165 and 2,110 MB in the
earlier runs. The comparator itself is unchanged. Inspect output differences
before updating a digest. Apply time or memory limits only to comparable
runs and hosts.
