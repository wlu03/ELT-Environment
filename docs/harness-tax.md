# Paired harness evaluation

| Branch | What it runs |
| --- | --- |
| `harness-tax/original-elt-bench` | The five original runtimes, copied from the committed sibling `ELT-Bench/` at `55dcefcca9e51173c7871aca84c54b09f0137091`. |
| `harness-tax/fixed-and-new` | The corrected five and five additional DuckDB clients. |

The control retains the original bodies, configs, wrappers, and requirement
files in the five runner directories. It does not include cached Python
files, logs, or unrelated demonstration traces from ELT-Bench. The
ELT-Environment glue in both branches provides the same model bridge endpoint
structure, isolation, seeded task staging, artifact collection, and grader.
The original arm keeps historical harness behavior, including its tool-call
IDs and prompts. OpenHands pins the original `1.19.1` SDK and compatible
ACP and `lmnr` versions outside the imported runner files. The fixed arm uses
`1.66.0`, so its paired delta includes the SDK and transport change.

Namespace reset failures are treated as infrastructure failures in both arms
when using the ELT-Environment coordinator. Do not use standalone legacy
cloud entrypoints for the paired evaluation.

## Setup and run

Use the existing worktrees or check out both branches in a fresh clone. Use
one immutable ELT-Bench source and one asset directory for both. The starting
benchmark snapshot is the ELT-Bench commit in the table plus the shared
task-input patch below. Use ELT-taskgen at `8f6fd26688ea99336d833027aa95000229ffacf0`
and ELT-Eval at `c485a2e715bbb2557babb80b4500bd7d8baee1a4`. Pin the same
Airbyte/connector versions and DuckDB toolchain for all paired runs.

From either environment checkout, apply the patch once to a dedicated
ELT-Bench worktree at the pinned commit. This corrects an invalid YAML
description in `world_development_indicators` and the database name in
`works_cycles`. It is identical in both arms and does not change scoring.
The prepared local benchmark snapshot already has it applied.

```bash
git -C "$BENCH" apply --unidiff-zero "$PWD/docs/elt-bench-study-inputs.patch"
```

Set up the ordinary coordinator and worker environments for each checkout as
described in the root README. Reuse the same SWE-agent, Codex SDK, and Claude
SDK worker versions across arms. Keep per-arm OpenHands host and server
versions paired. From the **original** checkout, after building the common
`elt-swe-duckdb` image:

```bash
uv venv --python 3.12 .state/openhands-1.19.1
uv pip install --python .state/openhands-1.19.1/bin/python \
  -r agents/openhands/requirements.txt -c agents/openhands/constraints-1.19.1.txt
docker build -t elt-swe-openhands:1.19.1-upstream agents/openhands/elt-swe-openhands
docker build -t elt-swe-openhands:1.19.1 \
  -f agents/openhands/elt-swe-openhands/Compatibility.Dockerfile agents/openhands
docker build -t elt-openhands-duckdb:1.19.1 \
  -f agents/openhands/elt-swe-openhands/DuckDB.Dockerfile agents/openhands/elt-swe-openhands
```

On the **fixed** checkout, follow the OpenHands 1.66.0 instructions in
`agents/openhands/README.md`. The versioned images can coexist. The same
checkout has the shortlist build and smoke instructions in
`agents/harnesses/README.md`.

For the built-in DuckDB evaluator, compare `swe`, `claude`, or `openhands`
to the same agent ID on the other branch. For example, after setup, run this
from each worktree with the same `BENCH`, `ASSETS`, and task list. Set
`ARM` to `original` or `fixed` and use a fresh output directory per repeat.

```bash
../ELT-taskgen/.venv/bin/python runtime/elt_bench_evaluation.py \
  --bench "$BENCH" --assets "$ASSETS" --agent swe --model inkling-mini \
  --task-id trains --output "$RESULTS/$ARM/swe/repeat-01"
```

Spider is Snowflake-only. The original Codex SDK runner is a cloud-target
runner. A paired comparison for either requires a separate identical grader
and warehouse setup across arms. Codex CLI is a different harness from the
Codex SDK. The five treatment-only clients are comparisons against other
harnesses, not estimates of a paired fix effect.

## Report the effect

- Freeze the task roster, model checkpoint, renderer, sampling settings,
  token and turn limits, and retry rules before collecting scores. Alternate
  arms or randomize their order across matched tasks and repeat if inference is
  stochastic.
- Record both environment commits, the benchmark and taskgen commits, asset
  digests, worker versions, actual container image IDs, and each command.
  Never reuse a previous arm's attempt or output directory.
- Report fixed minus original reward within each matched task. Show EL pass
  rate, transformation score, model calls, and elapsed time separately when
  available. Pair only like-for-like attempts. Report unmatched tasks and
  unscored outcomes with their reasons, separately from graded failures.
- Describe the result as the effect of the whole harness change. Isolate
  individual bugs with a one-change ablation if claiming their separate effects.
