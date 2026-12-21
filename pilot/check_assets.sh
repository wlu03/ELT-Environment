#!/bin/bash
set -eu
mapfile -t ids < <(python -c 'import json;print("\n".join(r["task_id"] for r in json.load(open("results/harness-tax-wosum/pilot/task_selection.json"))["selected"]))')
test "${#ids[@]}" -eq 10
flags=()
for task in "${ids[@]}"; do flags+=(--task-id "$task"); done
python runtime/elt_bench_evaluation.py --check --bench .state/study/ELT-Bench "${flags[@]}"
