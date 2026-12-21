# Offline performance and equivalence checks

The [saved results](results/) are aggregate measurements on an 18-core Apple
Silicon machine with 48 GiB RAM and APFS. Use the same interpreter, fixture
revision and workload on both sides. The components run independently and
their speedups should never be multiplied. Model sampling, live warehouses,
shared Airbyte, network latency and the cost of an entire agent trial are
outside these measurements.

## Observed workload

The [workload snapshot](results/workload.json) covers 255 scored attempts
from 11 harnesses. They made 13,665 model calls and produced 9,257,705
output tokens. No attempt CSV reported input tokens. The snapshot records
missing counters as unknown. New probes include the lengths of each model
input and output on the corresponding turn. The total elapsed time adds
overlapping attempts and cannot be read as the duration of the run.

```bash
.venv/bin/python benchmarks/workload.py --through 2026-12-12T23:47:26Z
```

The command reads the local `results/harness-tax/runs/*/attempts.csv` files,
completion receipts and aggregate gateway request counts. It never opens
prompts or transcripts. The completion cutoff lets the same cohort be
checked while other runs finish. Omit it for a current snapshot. Three
unscored attempts were excluded from the timing, call and token statistics.
The report counts all 7,007 gateway requests observed for these scored runs,
including 3,980 successful job queries. These counts describe API calls,
not bytes, latency or the number of distinct jobs.

## Quick check

Run from `ELT-Environment/` with the sibling taskgen and benchmark checkouts,
the local [ELT-Bench assets](../README.md#inkling-on-elt-bench) and the
[locked coordinator environment](../README.md#setup). The replay subprocesses
use the same Python interpreter as the coordinator. They import taskgen
from the sibling checkout. Keep output and caches private. Raw logs can contain
table names, task IDs, result details and paths.

```bash
set -eu
umask 077
run=$(mktemp -d)
envpy=.venv/bin/python
"$envpy" runtime/elt_bench_evaluation.py --check
"$envpy" -m unittest discover -s tests
"$envpy" benchmarks/fixtures.py --stream authors/PaperAuthor > "$run/one.jsonl"
```

Run the combined regression check with one command.

```bash
.venv/bin/python benchmarks/verify.py
```

This checks the full roster's configuration, [three large streams](results/rest-large.json)
covering 5,309,756 rows, both MongoDB stress tables, all 606 grading cases and
all 135 TLS fixtures. It enforces the saved digests, HTTP connection and byte
budgets, plus zero secondary import files. The large-stream reference is a
subset of the same three full REST runs. The temporary logs stay in a private
directory and are removed on exit. No Docker, inference or backend is needed.

Add `--full` for 100 generated CSV cases, binary MongoDB and cache
checks, paired PostgreSQL staging, and all 193 streams with no cache, an
empty cache and a warm cache.
For a correctness-only check these three
REST passes reuse a single process per pass. This saves hundreds of Python
startups. The client still issues every HTTP request on loopback. The
comparator checks payloads, connections and bytes, and omits time and RSS
from these shared runs. Including CLI and worker startup, the
[verification runs](results/verification.json) went from 115.03 to
17.19 seconds uncached, 124.35 to 16.91 with an empty cache, and
104.82 to 3.19 with a warm cache. Both sides used the updated code.

On comparable machines add `--max-time-ratio 2 --max-memory-ratio 1.5` to
check elapsed time and CPU seconds against twice the recorded medians
and peak RSS against 1.5 times the recorded medians. Either limit selects
fresh isolated workers per stream. The three large streams are always
checked in isolation. The TLS workload measures elapsed time and byte
counts only.

With the local solver image, add `--duckdb-export elt-swe-duckdb` for the
202-table [round trip](results/roundtrip.json). This starts temporary
networkless Docker containers. It checks the bytes of both CSVs, all
diagnostics and the grading performance. The standalone export check below
also measures the exporter and tests failure handling.

Add `--generated-inputs` to verify the local 50-task roster, the selected
services, 710 PostgreSQL scripts, 1,180 generated uploads and startup files
across 100 original and 50 generated tasks. Add `--agents` for
[client sessions and scoring controls](#agent-startup-and-reward-isolation).
The generated suite uses the sibling
`ELT-taskgen/runs/new50_population_ablation_20261119` tree, including
`elt_bench_gpt4o/readiness.json`, the private data and frozen populations
under `workspaces`, and `tinker_elt_environment_suite/bundle_duckdb`.
Add `--services` to run one pair each of the standalone S3, MongoDB and
[five-service checks](#source-services), plus a replica read-back of the
two largest test collections. For the slower generated database and
object replays use `--generated-docker`. All three options work independently
of `--full`. No existing services need to be started or stopped.

For a full check, run the commands below in the same shell. Private temporary
files in `$run` are disposable when finished. Each source is staged in its own
temporary directory. Performance thresholds are examples for controlled
runs on comparable hardware. Omit `--max-ratio` for output checks alone.

## Source replay

```bash
"$envpy" benchmarks/fixtures.py --all > "$run/rest.jsonl"
"$envpy" benchmarks/compare.py --reference benchmarks/results/rest.json \
    "$run/rest.jsonl" --cases 193 --max-ratio wall_s=1.5
"$envpy" benchmarks/fixtures.py --all --rest-cache "$run/pages" > "$run/cold.jsonl"
"$envpy" benchmarks/fixtures.py --all --rest-cache "$run/pages" > "$run/warm.jsonl"
"$envpy" benchmarks/compare.py --reference benchmarks/results/rest-warm.json \
    "$run/warm.jsonl" --cases 193 --max-ratio response_body_bytes=1.01
"$envpy" benchmarks/fixtures.py --all --encoding identity > "$run/identity.jsonl"
"$envpy" benchmarks/compare.py --reference benchmarks/results/identity.json \
    "$run/identity.jsonl" --cases 193
"$envpy" benchmarks/fixtures.py --page-size 100 --rest-cache "$run/pages" \
    --stream address/alias --stream app_store/user_reviews \
    --stream codebase_community/badges > "$run/windows.jsonl"
"$envpy" benchmarks/compare.py --reference benchmarks/results/windows.json \
    "$run/windows.jsonl" --cases 3
"$envpy" benchmarks/files.py --runs 5
```

The REST workload uses all 193 streams, 8,798,969 rows and 1,048 offset
requests. A new staging process and standalone loopback server per stream
prevent a high-water mark from an earlier stream from being counted twice.
The usual page size is 9,973. The client hashes every decoded body. Wall
time includes response consumption and client verification. Server CPU
excludes the client and includes binding the listener. Stage time includes
CSV processing or cache lookup. Both timers exclude Python startup and
imports. Peak RSS includes imports and is the largest individual process
reading. Network counts measure response bodies before decompression, with
no headers or TLS overhead. `--close` also exercises clients that disconnect
after every page. The HTTPS test uses the local fixture CA and verifies the
certificate and exact bytes of each of 135 files. Run it with the Python 3.12
Environment interpreter.

In normal launches, `--rest-cache DIR` enables a persistent copy of the packed
pages. A full roster occupies about 179 MB in addition to the temporary
attempt data. Cache keys bind the uncompressed CSV bytes, page size, Python,
pandas, NumPy and the encoding recipe. Entries use atomic replacement and
validate inventory, metadata, ZIP CRC and page digests. Only use a directory
under your control. The cache has no automatic eviction. It can be removed
between runs, and the default skips persistent caching.

## Database staging

```bash
"$envpy" benchmarks/fixtures.py --mongo --stream retails/partsupp \
    --stream donor/projects > "$run/mongo.jsonl"
"$envpy" benchmarks/compare.py --reference benchmarks/results/mongo.json \
    "$run/mongo.jsonl" --cases 2 --max-ratio temporary_bytes=1
"$envpy" benchmarks/verify_fixtures.py
"$envpy" benchmarks/verify_fixtures.py --mongo
"$envpy" benchmarks/generated_csv.py --cases 4000 --seed 922337
"$envpy" benchmarks/imports.py --postgres-original --mongo-json --reference benchmarks/results/imports.json
"$envpy" benchmarks/imports.py --postgres-original --reference benchmarks/results/imports-binary.json
"$envpy" benchmarks/imports.py --reference benchmarks/results/imports-bulk.json
```

The [two-table JSON replay](results/mongo.json) uses a hashing sink
in place of Docker and checks all 908,514,384 bytes that would be sent to
`mongoimport`. It took 9.69 seconds, down from 34.27 seconds, and peak RSS
fell from 5,383 to 248 MB. The importer reads the staged document stream
directly. When missing values change integer columns to floats, the writer
can retry with a projection of at most eight columns and 2,097,152 numeric
cells. Using pandas to infer those columns preserves the original formatting.
Larger projections, mixed text and numeric columns, and further type changes
keep whole-table inference. The independent checks reconstruct every REST
page and all 163 MongoDB collections using the original whole-file rules.
They can need several GiB of RAM.

The generated CSV check needs no downloaded assets. It varies read sizes,
page sizes, Unicode, embedded newlines, integer limits and column types.
Each case checks both writers. A chunk containing only integers and nulls
can lose the sign of `-0` or interpret `-9223372036854775808` as missing,
even if pandas reports the same dtype throughout. Ambiguous inputs get a
check of the original tokens and can fall back to whole-file inference.

### PostgreSQL bulk loading

For recognized scripts and DEFLATE members at least 8 MiB in size, the
stager wraps the existing compressed data in a gzip stream. PostgreSQL's
client reads it once. A supported single primary key is restored after
the copy, inside a transaction with error checking. Unknown script shapes
and small inputs keep the original path. Use `--postgres-original` to
disable both changes. The implementation follows the PostgreSQL 16
[bulk loading guidance](https://www.postgresql.org/docs/16/populate.html)
and [psql copy semantics](https://www.postgresql.org/docs/16/app-psql.html).

```bash
envpy=.venv/bin/python
"$envpy" benchmarks/postgres_bulk.py --runs 3 --reference benchmarks/results/postgres-bulk.json
"$envpy" benchmarks/postgres_bulk.py --docker --runs 3 --reference benchmarks/results/postgres-bulk-service.json
"$envpy" benchmarks/postgres_bulk.py --all --docker --reference benchmarks/results/postgres-bulk-all.json
ELT_TEST_POSTGRES_BULK=1 .venv/bin/python -m unittest discover -s tests -p test_postgres_bulk.py
```

The first test stages `donor` and `retails` locally. The Docker runs use
disposable PostgreSQL containers and compare full dumps. The
[roster check](results/postgres-bulk-all.json) compared 215 CSVs across
94 tasks, 32 compressed files and 18 deferred primary keys. It restored
all 25 changed scripts and verified 335,681,157 rows in 47 tables.
Verification and container startup are outside the restore timers.
Combined staging and restore took 312.68 → 203.29 seconds in one pair.
Peak container memory, including verification and the file cache, stayed
near 1.47 GB. The [regression suite](../tests/test_postgres_bulk.py)
also covers archive errors, quoting and rollback.

### MongoDB binary imports

The default loader prepares flat [BSON documents](https://bsonspec.org/spec.html)
in a gzip stream and uses [mongorestore](https://www.mongodb.com/docs/database-tools/mongorestore/)
on the read-only mount. Boolean, UTF-8, signed integer widths and double
values are preserved. The original importer omits missing fields. Invalid
names, explicit `_id`, empty sources, out-of-range values, oversized
documents and unsupported layouts use the existing JSON Lines path.
`--mongo-json` forces that path for an entire launch.

```bash
"$envpy" benchmarks/mongo_binary.py --runs 3 --reference benchmarks/results/mongo-binary.json
"$envpy" benchmarks/mongo_cache.py --runs 3 --reference benchmarks/results/mongo-cache.json
"$envpy" benchmarks/mongo_cache.py --all --runs 1 --reference benchmarks/results/mongo-cache-all.json
# The next two commands require the optional PyMongo package in this interpreter.
"$envpy" benchmarks/mongo_binary.py --all --oracle --reference benchmarks/results/mongo-binary-all.json
"$envpy" benchmarks/generated_csv.py --cases 4000 --seed 922337 --bson-oracle
# A local, digest-pinned MongoDB image is needed for read-back.
"$envpy" benchmarks/mongo_binary.py --docker --runs 3 --reference benchmarks/results/mongo-binary-service.json
"$envpy" benchmarks/mongo_binary.py --all --docker --reference benchmarks/results/mongo-binary-docker.json
```

The [independent encoder](results/mongo-binary-all.json) compared every
decompressed document to PyMongo 4.20.3 applied to its JSON record.
PyMongo is only a test dependency. The Docker check loads both formats,
checks collection names and counts and hashes sorted canonical exports.
It removes only the generated ObjectId at the start of each row, retaining
types and repeated records. The import timer excludes server setup, resets
and verification. Staging, client CPU and container CPU have separate timers.

For [two collections](results/mongo-binary-service.json) with 1,464,098
documents the median import fell from 52.87 to 10.25 seconds across three
pairs. Staging took 8.91 to 14.20 seconds, with temporary files falling from
908.51 to 180.65 MB. The [offline staging replay](results/mongo-binary.json)
also measured a cost for compression, including a small increase in peak
RSS. Use the paired service timings to evaluate the complete loader.

With `--mongo-cache DIR`, the [full 163-collection replay](results/mongo-cache-all.json)
took 105.52 seconds without caching, 113.92 seconds populating an empty
cache and 6.03 seconds on reuse. That single pass used an extra 1.31 GB.
Entries bind the source bytes, parser and serializer settings. Reads
validate the stored payload and its checksum. Replacements are atomic.
Use a trusted directory outside solver workspaces and remove obsolete
entries between runs. There is no automatic eviction. Omit this flag
when using `--mongo-json`.

### Optional macOS memory experiment

The macOS allocator kept some freed CSV buffers resident across chunks.
On macOS 26.4.1, a [four-stream replay](results/mongo-macos.json) of the
updated importer measured 800 MB peak RSS with default settings and
207 MB with `MallocLargeCache=0`. Median time increased from 48.02 to 49.36
seconds and CPU time increased 3.8%. Both configurations produced identical
5,339,426,356-byte imports across three runs each. These are measurements
of one allocator and OS version. The launcher leaves the defaults intact.

```bash
MallocLargeCache=0 "$envpy" benchmarks/fixtures.py --mongo \
    --stream retails/partsupp --stream donor/projects \
    --stream codebase_comments/Method --stream donor/donations > "$run/mongo-mac.jsonl"
"$envpy" benchmarks/compare.py --reference benchmarks/results/mongo-macos.json \
    "$run/mongo-mac.jsonl" --cases 4 --max-ratio temporary_bytes=0
```

### Private import files

The import retention check stages each of the 100 tasks, checks PostgreSQL
and S3 files against their archive sizes and CRCs, then compares the exact
HTTP assets before and after cleanup. It never starts the services. Across
all tasks, [JSON staging](results/imports.json) used 20.50 GB with a 3.64 GB
largest task. [Binary staging](results/imports-binary.json) used 14.99 GB
with a 2.56 GB largest task. The [current default](results/imports-bulk.json)
used 4.94 GB with a largest task of 865 MB. All three paths retained the
same 211 MB after cleanup.
The launcher releases these private import inputs
only after successful seeding. Persistent fixture archives and reusable
taskgen source environments are unaffected.

## Agent startup and reward isolation

See the [operator guide](../docs/AGENT_STARTUP.md) for worker environments,
the four local solver images, suite layout and the separate Airbyte smoke
check. None of these benchmarks requests inference or uses cloud warehouses.

```bash
envpy=.venv/bin/python
"$envpy" benchmarks/agent_inputs.py --stage-sources --reference benchmarks/results/agent-inputs.json
"$envpy" benchmarks/agent_session.py --reference benchmarks/results/agent-session.json
"$envpy" benchmarks/agent_session.py --agent-feedback --reference benchmarks/results/agent-feedback.json
"$envpy" benchmarks/warehouse_mounts.py --compare --reads 64
"$envpy" benchmarks/reward_isolation.py --reference benchmarks/results/reward-isolation.json
"$envpy" benchmarks/rex_session.py --runs 3 --reference benchmarks/results/rex-session.json
```

The first command stages the source archives locally. Omit `--stage-sources`
for the faster check of all solver workspaces with a synthetic registry.
The [input record](results/agent-inputs.json) binds the common instructions,
published documents, model declarations, schemas and helpers. It excludes
the per-installation credentials. The 150 tasks have 1,458 streams and
412 requested models. The check compares the task text with each release
after accounting for the fixed DuckDB index and destination, the output
schema correction and the removal of catalog row counts. It rejects
unrelated changes to the task title, source descriptions or requirements.

The client tests run a loopback model service, a synthetic Airbyte
workspace endpoint, Docker and the real clients. The model issues a single
scripted tool action. The test checks the shared task wording in messages,
scans the initial messages and tool schemas for fixture identifiers or
credentials, exercises Terraform and dbt and checks the submitted files
and output. Use `--agent swe` to restrict a run. The client references
bind the guide, instruction digest, feedback setting and request counts.
Startup timings are diagnostic. SWE-ReX timing uses 50 shell and state
pairs in fresh containers. The output and final state must match.

The [warehouse rotation test](results/warehouse-mounts.json) writes a
different integer to each new DuckDB file, starts a read-only Docker
reader immediately and checks the value. On Docker Desktop, a bind at
the reused path returned 30 current values, 29 previous values and five
missing-file errors in 64 rapid rotations. Using a unique directory for
each offline mount returned all 64 current values. Median read time was
510 ms and 518 ms respectively. A separate 128-read stress run also
returned all current values. This probes filesystem visibility under
rapid replacement. It cannot estimate error rates in historical runs.
The optional `--compare` control only operates on temporary synthetic
data. `verify.py --agents` checks 12 current values and fails on any
misread. The replay moves the entire directory on one filesystem and
restores it after the container exits. No database copy is needed.

The [scoring controls](results/reward-isolation.json) use synthetic
sources, offline Docker dbt and the generated-task replay path. They
replace the external source and control services. They hold the output
contract fixed while varying input data across four populations. The
separate [Airbyte check](results/agent-live-isolation.json) used a real
local workspace and the published task's grader. No private solutions are
needed in the client or synthetic test.

For the historical audit below, keep retired attempts local and read-only.
These checks need the original archive with the indicated cutoff. They
emit aggregate counts. The Terraform audit parses HCL without running
Terraform and cannot reconstruct historical service registries. The
[summary audit](results/score-history.json) checks model, renderer, task
and single-reward consistency under known model directories. It never
converts an old result into a resumable score.

```bash
through=2026-12-10T00:00:00Z
.venv/bin/python benchmarks/agent_history.py --through "$through" --reference benchmarks/results/agent-history.json
.venv/bin/python benchmarks/terraform_history.py --through "$through" --reference benchmarks/results/terraform-history.json
.venv/bin/python benchmarks/score_history.py --through "$through" --reference benchmarks/results/score-history.json
```

## Grading and local model input

```bash
"$envpy" benchmarks/exports.py --runs 3 --reference benchmarks/results/exports.json \
    --max-memory-ratio 0.75
"$envpy" benchmarks/marts.py --duckdb-export elt-swe-duckdb > "$run/roundtrip.jsonl"
"$envpy" benchmarks/compare.py --reference benchmarks/results/roundtrip.json \
    "$run/roundtrip.jsonl" --cases 202 --max-ratio wall_s=1.5
"$envpy" benchmarks/marts.py --scenario shuffled --scenario short \
    --scenario mutated > "$run/marts.jsonl"
"$envpy" benchmarks/compare.py --reference benchmarks/results/marts.json \
    "$run/marts.jsonl" --cases 606 --max-ratio wall_s=1.5
"$envpy" benchmarks/prompts.py --runs 3 --limit 20 --max-ratio 0.25 \
    --reference benchmarks/results/prompts.json
"$envpy" benchmarks/prompts.py --runs 1 --limit 5 --trace-heap
"$envpy" benchmarks/trajectories.py results/harness-tax/runs --limit 200
```

The [export replay](results/exports.json) uses a resident `elt-swe-duckdb`
image and disposable networkless containers. It infers DuckDB table types
from the gold CSVs, then runs the actual grading SELECTs in one schema per
task. These types approximate dbt output. The timed export includes Python
imports and CSV creation. Setup, container startup and hashing are outside
the inner timer. Container wall time is reported separately.

Eight additional queries exercise empty outputs, missing tables, a late
conversion failure, duplicate names, temporal and numeric formatting and
CSV quoting. Every repetition checks the two expected errors and all 208
CSV files byte for byte. Median peak RSS in the 2 GB sandbox fell from
1,457 to 668 MB. Simple result types export in batches. Other types and
repeated labels keep whole-frame formatting. Only complete CSVs are graded.

The [round trip](results/roundtrip.json) grades 202 newly exported CSVs
against the v5 references. It hashes both inputs and the full diagnostics.
Only parsing, sorting and comparison are timed. All three runs returned
the same 191 matches and 11 mismatches involving dates or timestamps after
type inference. These counts describe an offline replay. They do not
measure agent accuracy.

The [mutation check](results/marts.json) reads two independent copies of
each of 202 v5 gold CSVs. It compares the complete result dictionaries
after shuffling rows, dropping a row, or changing a value and reversing
the rows. One copy of the tables contains 5,094,182 rows.

Both references use the [original Stage 2 evaluator](https://github.com/wlu03/ELT-Bench/blob/55dcefcca9e51173c7871aca84c54b09f0137091/evaluation/eva_stage2.py).
Each report includes the evaluator revision and file digest. The `before`
column records the historical baseline. The `after` column is the median
of three new runs with that public evaluator. The round trip took 54.76
seconds at 2,302 MB peak RSS. The 606 mutations took 152.15 seconds at
2,297 MB. Treat these as reproducibility checks. Differences across
these runs include machine load, and the comparator itself is unchanged.
Use `--evaluation /path/to/ELT-Bench/evaluation` to test another checkout.
Apply timing limits only when the comparator and host are comparable.

The default prompt benchmark requires locally cached Qwen tokenizer files and
the recorded SWE-agent histories in `.state/agent-attempts`. It rebuilds the
history before each assistant turn, excluding tool declarations that were
absent from the logs. Only rendering is timed. It checks the token IDs and
chunk boundaries before and after reuse, retaining observations for one
episode at a time. The separate Python heap check excludes imported libraries
and tokenizer initialization. There is no model request. The message cache
is specific to deterministic Qwen renderers. Its 8 MiB budget estimates
retained inputs, encoded chunks and overhead and is also capped at 1,024
entries per bridge.

The same replay works with the optional [Inkling packages](../README.md#inkling-on-elt-bench).
The local launcher uses Tinker 0.38.0, Cookbook 0.7.1 and tml-renderers
0.4.2 for Mini. The [Eval replay](https://github.com/wlu03/ELT-Eval/blob/38fb16bd47abdf47a4b71cabc8b3ccdc90b38f53/benchmarks/README.md)
also checks Cookbook 0.6.0 with its original tools and tokenizer alias.
The native renderer extends the previous text prompt when the
messages match exactly, including tool definitions and argument ordering.
For SWE's sliding observation window it can rebuild one assistant/tool
turn after confirming the precise omission marker and all unchanged bytes.
Other edits and non-default generation options fall back to full rendering.
Only the last prefix is cached. The limits are 512 KiB of serialized input,
1,024 messages and 131,072 tokens. Other SDK versions keep their own renderer.

```bash
mini=thinkingmachines/Inkling-2-Mini:peft:65536:free
inkling="$PWD/.state/inkling-mini-evaluation/tinker"
PYTHONPATH="$inkling" "$envpy" -m unittest discover -s tests -p test_inkling_cache.py
PYTHONPATH="$inkling" "$envpy" benchmarks/prompts.py --model "$mini" --runs 3 --limit 20 \
    --max-ratio 0.5 --reference benchmarks/results/inkling-prompts.json
PYTHONPATH="$inkling" "$envpy" benchmarks/prompts.py --model "$mini" --runs 1 --limit 5 --trace-heap
```

Trajectory output uses atomic compact JSON by default. Set
`compress_trajectories=True` on `elt_environment.probe` to emit `.json.gz`.
`elt_environment.trajectory.read_trajectory(path)` accepts either format.
The probe records `trajectory_format` in its summary. Keep the default for
external tools that only read filenames ending in `.json`. The benchmark
round-trips the first 200 completed files by modification time and compares
every decoded value. The [saved run](results/trajectories.json) used plain
JSON as input.

### Cold imports and task discovery

Each trial imports the CLI in a fresh Python process. The clock starts
after interpreter startup. The roster replay compares task IDs, families,
destinations and agent images. The first-prompt replays compare exact token
IDs using the locally installed SDK and cached tokenizer files. The check
also fails if a non-training operation imports the trainer. Use `--before`
with a previous `ELT-Environment/src` directory to alternate the two trees.

```bash
"$envpy" benchmarks/startup.py roster --reference benchmarks/results/startup-roster.json
"$envpy" benchmarks/startup.py prompt --model Qwen/Qwen3.8-27B \
    --reference benchmarks/results/startup-qwen.json
PYTHONPATH="$inkling" "$envpy" benchmarks/startup.py prompt --model "$mini" \
    --reference benchmarks/results/startup-mini.json
```

The roster median fell from 1.88 to 0.233 seconds over five trials. Deferring
training imports also saved 81 MB on the first Qwen prompt and 94 MB on Mini.
After that change the [full prompt replay](results/prompt-recheck.json)
still matched both token digests across 1,352 prompts per model.

## SWE-agent checkpoints

```bash
"$envpy" benchmarks/checkpoints.py --before --temp-root "$run" > "$run/before.json"
"$envpy" benchmarks/checkpoints.py --temp-root "$run" --reference "$run/before.json"
```

The two commands need only Python and Pydantic Core. The
[saved replay](results/checkpoints.json) used the agent's Python 3.14.5.
It covers 1,399 checkpoints from the earliest 20 completed local SWE
trajectories. The replay uses each recorded step and its processed messages,
the corresponding history prefix, and the final saved metadata. Unchanged
messages share objects with history as they do in the runner. An independent
process reads and hashes every decoded snapshot before the next write.
Validation is excluded from the writer's timing and peak RSS.

The writer always publishes complete JSON at the existing `.traj` path.
Each save serializes shared messages once. On a filesystem supporting APFS
clones or Linux reflinks, the writer compares the previous file's bytes and
replaces the modified suffix in a private clone. Other filesystems get a
complete atomic rewrite. The measurement counts bytes passed to the write
calls, excluding filesystem metadata and internal disk traffic. The sum
of bytes written fell from 6.68 GB to 444 MB on APFS. The 20 final files
totaled 169 MB, down from 188 MB.

## Disposable Docker checks

### Source services

Use local Docker with cgroup v2, Compose and the resident digest-pinned
source images from the sibling taskgen checkout. These checks do not pull
images. The transfer replays use disposable networkless containers with
read-only mounts. The readiness check uses a new internal Compose network
and requires [Docker's startup interval](https://docs.docker.com/reference/dockerfile/#healthcheck)
in both Engine (25+) and Compose. On older installations the runtime keeps
the default startup schedule. It only changes probes on known images.

```bash
"$envpy" benchmarks/seed_services.py s3
"$envpy" benchmarks/seed_services.py mongodb
"$envpy" benchmarks/seed_services.py replica
"$envpy" benchmarks/generated_services.py
"$envpy" benchmarks/generated_services.py --docker
"$envpy" benchmarks/generated_postgres.py
"$envpy" benchmarks/generated_postgres.py --docker
"$envpy" benchmarks/service_health.py --outage
```

The [S3 replay](results/localstack.json) checks 129 objects on 75 tasks.
The [standalone MongoDB run](results/mongo-service.json) uses 800,000 rows.
The [replica run](results/mongo-replica.json) alternates both transports on
one writable node and adds a second collection of 664,098 text-heavy rows.
Timings cover `docker exec` operations with staged inputs. Setup, Compose
parsing and verification are separate. Container CPU is the cgroup delta.
Client CPU counts the host Docker processes. The mounted input was slower
on a fresh standalone MongoDB and faster on the ready replica.
The recorded `memory_replay` measurements include verification and the
container filesystem cache. Peak usage increased from 853 to 1,024 MB for
the standalone JSON loader and from 620 to 631 MB for S3. For the separate
[allocator comparison](results/mongo-stock.json) add `--stock-allocator`
to the standalone MongoDB command.

Repeated bulk loads exposed a TCMalloc crash on a LinuxKit 7.0.12 arm64
VM using the pinned MongoDB 8.2.12 image. For the pinned image on LinuxKit
kernels 6.19.0 through 7.0.13 the launcher sets `GLIBC_TUNABLES=glibc.pthread.rseq=1`
inside that container only. Explicit Compose settings take precedence.
This local workaround follows the [image discussion](https://github.com/docker-library/mongo/discussions/748).
MongoDB's [production notes](https://www.mongodb.com/docs/manual/administration/production-notes/)
discuss related issues for certain releases. The change here is based on
the local crash and repeated successful loads on that VM. It does not
change the host kernel or guarantee stability on other systems.

The [generated plan](results/generated-inputs.json) checks service selection
for all 50 development tasks. It compares S3 contents across development
and four hidden populations for each of the 47 S3 tasks. The optional
[Docker replay](results/generated-localstack.json) reads back the keys,
metadata and bytes from LocalStack for both upload methods. The summed
command time fell from 515.55 to 66.34 seconds in one full replay.

The [PostgreSQL plan](results/postgres-inputs.json) checks the script order
and content for all 245 populations with that backend. Its optional
[Docker replay](results/generated-postgres.json) alternates transports
and compares complete database dumps after each load. A constant psql
restrict key makes the dumps reproducible. Only the checksums leave the
container. Each script still runs in a separate session with
`ON_ERROR_STOP`. A failed script stops the batch.

The [readiness replay](results/health.json) times Compose startup through
`up --wait` and checks that all five services remain healthy. It sums their
CPU seconds over a 65-second idle window. Memory is a snapshot of anonymous
pages at the end of the window. The optional outage check removes a marker
in a separate pair of containers and restores it once both are unhealthy.
This measures failure and recovery scheduling separately from probe cost.

### Destination and provider

The connector test compares the default v4 patch with v5 in new containers
using the already installed pinned DuckDB destination. It verifies data,
checkpoint ordering, IDs and interrupted-write recovery. Network access is
disabled. The [runtime setup](../README.md#inkling-on-elt-bench) describes
the separate opt-in build and launch flag.

```bash
"$envpy" benchmarks/destination.py --runs 5
```

The provider benchmark requires the original packed `elt-swe-duckdb` image.
It measures Terraform initialization in a fresh directory and verifies lock
files, provider schema and validation. No infrastructure is applied.

```bash
mkdir "$run/provider"
docker run --pull=never --rm -i --network none --read-only --cap-drop=ALL \
    --tmpfs /tmp:exec,size=256m --memory=700m --cpus=1 \
    --volume "$run/provider:/bench" --entrypoint=python elt-swe-duckdb \
    - < benchmarks/provider.py
```

Rebuild the DuckDB solver base and derived images to use its unpacked mirror.
Each new provider installation links to the image's immutable copy. The link
length depends on the mirror path. Existing workspaces and images are unchanged.

### Historical provider copies

On a local APFS volume, run the following read-only audit from
`ELT-Environment`. It hashes the providers under `.state/agent-attempts`.

```bash
.venv/bin/python runtime/provider_storage.py
```

The [audit](results/provider-storage.json) found 837 independent copies of
one Airbyte 0.6.5 Linux ARM64 binary. The estimate subtracts one copy to
keep the shared contents. APFS reports zero private bytes for fully shared
files. The shared blocks, directory entries, snapshots and metadata still
use space. The test used four disposable copies of the same binary and
verified digests, file metadata and independence after a write.

Use `--attempts PATH` to choose a different tree. Adding `--apply`
changes historical files. Only do so with exclusive access to an idle
tree. This mode checks open files and running Docker mounts, skips recent
attempts, and stages and verifies a clone before swapping each file.
It skips links, custom permissions, ACLs, flags and unexpected extended
attributes. Each replacement has a new inode and change time. macOS can
add its provenance attribute when creating a file. Existing provenance,
ownership, mode, modification time and creation time must match.
Replacement is atomic per file. A later failure leaves prior swaps in
place. Rerun the audit to see remaining eligible copies.

## Comparing changes

For direct pairs, replace `--reference benchmarks/results/rest.json` with a
raw prior JSONL log from the same command. `fixtures.py --code-root DIR`
takes a parent containing two matching checkouts named `ELT-Environment` and
`ELT-taskgen`. Use the current benchmark script for both sides. For three
repeats, add `--pair old2.jsonl new2.jsonl --pair old3.jsonl new3.jsonl`.
The comparison rejects missing, duplicate or changed cases. It calculates
medians of complete runs after checking the output digests. A ratio limit
is the largest allowed new value divided by the baseline. A zero baseline
requires zero. With `--reference` the baseline is the saved **after** result.

The task generator uses the same log checker. See the sibling repositories'
`ELT-taskgen/benchmarks/README.md` and `ELT-Eval/benchmarks/README.md` for
population, reward and workspace replay instructions.
