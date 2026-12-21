"""Freeze the roster before sampling any model. Run from checkout root."""

import csv, hashlib, json, random, subprocess
from pathlib import Path
import yaml

root = Path("results/harness-tax-wosum/pilot")
bench = Path(".state/study/ELT-Bench/elt-bench")
assets = Path("/mydata/ELT-Environment/.state/elt-bench-100/assets")
agents = "spider swe openhands codex claude pi mini-swe opencode codex-cli deep-agents minimax-code".split()


def save(name, obj):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        json.dump(obj, f, indent=2)
        f.write("\n")


def measure(path):
    schema = sorted((bench / "schemas" / path.name).glob("*.csv"))
    columns = 0
    for file in schema:
        with file.open(encoding="utf-8-sig") as f:
            columns += max(0, sum(1 for _ in csv.reader(f)) - 1)
    models = yaml.safe_load((path / "data_model.yaml").read_text())["models"]
    config = yaml.safe_load((path / "config.yaml").read_text())
    outputs = list((assets / "gt_snowflake" / path.name).glob("*.csv"))
    assert schema and outputs
    return dict(
        task_id=path.name,
        sources=sorted(k for k in config if k != "Airbyte" and config[k]),
        tables=len(schema),
        columns=columns,
        models=len(models),
        target_columns=sum(len(m.get("columns") or []) for m in models),
        output_bytes=sum(f.stat().st_size for f in outputs),
        schema_bytes=sum(f.stat().st_size for f in schema),
    )


def main():
    rows = [measure(p) for p in sorted((bench / "snowflake").iterdir()) if p.is_dir()]
    assert len(rows) == 100
    keys = ["tables", "columns", "models", "target_columns", "output_bytes", "schema_bytes"]
    for r in rows:
        r["complexity"] = sum(sum(s[k] < r[k] for s in rows) for k in keys)
    rows.sort(key=lambda r: r["complexity"])
    rng = random.Random(42)
    chosen = []
    for label, group, n in [
        ("easy", rows[:30], 3),
        ("medium", rows[30:70], 4),
        ("hard", rows[70:], 3),
    ]:
        for r in group:
            r["difficulty"] = label
        for j in range(n):
            block = group[j * 10 : j * 10 + 10]
            seen = {tuple(r["sources"]) for r in chosen}
            options = [r for r in block if tuple(r["sources"]) not in seen] or block
            chosen.append(rng.choice(options))
    matrix = [(a, r["task_id"]) for a in agents for r in chosen]
    rng = random.Random(42)
    rng.shuffle(matrix)
    first = []
    rest = []
    seen = set()
    for a, t in matrix:
        (rest if a in seen else first).append([a, t])
        seen.add(a)
    assert len(first) == 11 and len(set(matrix)) == 110
    save(
        "task_selection.json",
        dict(
            seed=42,
            selected=chosen,
            roster=rows,
            method="No matched prior traces found. Sum strict lower ranks for "
            + ", ".join(keys)
            + ". Sort ties by task ID. One seeded draw per decile, preferring unseen source combinations. "
            "Schemas proxy exploration and tool output, target sizes proxy data volume, model counts proxy transformation work. "
            "Output bytes use file metadata only. Hardest decile stresses context. Difficulty is estimated.",
        ),
    )
    save(
        "manifest.json",
        dict(
            base=subprocess.check_output(
                ["git", "rev-parse", "origin/harness-tax/fixed-and-new"], text=True
            ).strip(),
            branch="harness-tax-wosum",
            execution_commit=None,
            seed=42,
            repeat=1,
            order="Independent Python Random(42) shuffle, stable first occurrence per harness promoted to preflight",
            harnesses=agents,
            preflight=first,
            remaining=rest,
            selection_sha256=hashlib.sha256(
                (root / "task_selection.json").read_bytes()
            ).hexdigest(),
        ),
    )
    save(
        "experiment_status.json",
        dict(
            planned=110,
            pending=110,
            running=0,
            completed=0,
            successful=0,
            failed=0,
            context_overflows=0,
            unexpected_summarizations=0,
            current_concurrency=0,
            current_ram_gib=None,
            peak_ram_gib=None,
            elapsed_seconds=0,
            estimated_remaining_seconds=None,
            state="blocked_before_preflight",
        ),
    )
    for row in chosen:
        print(row["difficulty"], row["task_id"], row["sources"], row["output_bytes"])


if __name__ == "__main__":
    main()
