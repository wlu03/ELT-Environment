"""Compare Terraform declarations with local retired states. Never run a provider."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from elt_environment.runner import SubmissionViolation, collect_artifact
from elt_environment.terraform_evidence import active_connections, connection_labels

from workload import through_time


def audit(root, through):
    totals = Counter()
    for attempt in sorted(root.glob("agent-*")):
        workspace = attempt / "workspace"
        state = workspace / "elt/terraform.tfstate"
        if any(p.is_symlink() for p in (attempt, workspace, state.parent, state)):
            continue
        if not state.is_file() or state.stat().st_mtime > through.timestamp():
            continue
        evidence = active_connections(state)
        if not evidence:
            totals["other_states"] += 1
            continue
        totals["states"] += 1
        totals["connection_ids"] += len(evidence)
        try:
            files = collect_artifact(workspace)
        except SubmissionViolation:
            totals["rejected_artifact"] += 1
            continue
        names = {item["name"] for item in evidence.values()}
        labels = connection_labels(files, wanted=names)
        totals["declared_all_labels"] += names <= labels
        totals["declared_ids"] += sum(row["name"] in labels for row in evidence.values())
        totals["multiple_tf_files"] += sum(k.endswith(".tf") for k in files) > 1
        original = list((attempt / "inputs").glob("*/elt/main.tf"))
        if len(original) == 1 and not any(
            p.is_symlink() for p in (original[0], *original[0].parents[:3])
        ):
            before = original[0].read_text().strip()
            after = files.get("elt/main.tf", "").strip()
            totals["with_provider_copy"] += 1
            totals["declaration_unchanged"] += before == after
            totals["appended"] += before != after and after.startswith(before)
    return {"through_utc": through.isoformat(), **totals}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[1] / ".state/agent-attempts"
    )
    cli.add_argument("--through", required=True, type=through_time)
    cli.add_argument("--reference", type=Path)
    args = cli.parse_args()
    result = audit(args.root, args.through)
    if not result.get("states"):
        cli.error("no state with applied connections found")
    if args.reference and result != json.loads(args.reference.read_bytes()):
        cli.error("historical evidence counts changed")
    print(json.dumps(result, sort_keys=True, indent=2))
