"""Compare REST, Mongo, mart or population JSONL logs. Reject any changed result.

Example: python benchmarks/compare.py before.jsonl after.jsonl --cases 193
         --max-ratio replay_wall_s=0.01 --max-ratio response_body_bytes=0.25
Thresholds bound after / before. A zero baseline requires an exact zero.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from statistics import median


def load(path: Path) -> dict:
    records = {}
    for number, line in enumerate(path.read_text().splitlines(), 1):
        record = json.loads(line)
        if "population" in record:
            kind = "reference" if "reference_wall_s" in record else "population"
            key = (kind, record["task"], record["population"])
        elif "scenario" in record:
            key = ("mart", record["table"], record["scenario"])
        else:
            key = ("rest" if "replay" in record else "mongo", record["stream"])
        if key in records:
            raise ValueError(f"{path}:{number} repeats {key}")
        records[key] = record
    if len({key[0] for key in records}) != 1:
        raise ValueError(f"{path} must contain one nonempty benchmark")
    return records


def number(record, field):
    value = record[field]
    if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
        raise ValueError(f"invalid metric {field}={value!r}")
    return value


def signature(key, record):
    """Only measurements may vary. Order of records in the file is irrelevant."""
    if key[0] in ("population", "reference"):
        hashes = [record[k + "_sha256"] for k in ("fixtures", "inputs", "outputs")]
        if not all(re.fullmatch("[0-9a-f]{64}", digest) for digest in hashes):
            raise ValueError(f"{key} lacks a valid digest")
        result = (hashes, *(number(record, k) for k in ("tables", "marts", "rows", "output_rows")))
    elif key[0] == "mart":
        result = (number(record, "rows"), record["result"])
        if record["scenario"] == "export":
            hashes = [record[k + "_sha256"] for k in ("gold", "candidate")]
            if not all(re.fullmatch("[0-9a-f]{64}", digest) for digest in hashes):
                raise ValueError(f"{key} lacks a valid export digest")
            result += (hashes,)
    else:
        rest = key[0] == "rest"
        step = record["replay" if rest else "seed"]
        if not re.fullmatch("[0-9a-f]{64}", step["sha256"]):
            raise ValueError(f"{key} lacks a valid digest")
        if rest:
            request = record.get("request")
            if (
                not isinstance(request, dict)
                or request.get("encoding") not in ("gzip", "identity")
                or type(request.get("close")) is not bool
                or type(request.get("page_size")) is not int
                or request["page_size"] < 1
            ):
                raise ValueError(f"{key} lacks the REST request settings")
            # The replay fetches one final empty page for exact multiples.
            if (
                type(step["rows"]) is not int
                or type(step["requests"]) is not int
                or step["requests"] != step["rows"] // request["page_size"] + 1
            ):
                raise ValueError(f"{key} has incomplete pagination")
        fields = ("rows", "requests", "decoded_bytes") if rest else ("import_bytes",)
        result = (record.get("request"), step["sha256"], *(number(step, k) for k in fields))
    return json.dumps([key, result], sort_keys=True, allow_nan=False)


def summarize(kind, rows):
    def total(data, field):
        return sum(number(row, field) for row in data)

    def peak(data):
        return max(number(row, "peak_rss_bytes") for row in data)

    if kind in ("population", "reference"):
        result = {"staged_bytes": total(rows, "staged_bytes"), "peak_rss_bytes": peak(rows)}
        steps = (
            ("generate", "render", "load", "query")
            if kind == "population"
            else ("materialize", "verify", "reference")
        )
        for unit in ("wall_s", "cpu_s"):
            for step in steps:
                key = f"{step}_{unit}"
                result[key] = total(rows, key)
            result[unit] = sum(result[f"{step}_{unit}"] for step in steps)
        return result

    if kind == "mart":
        result = {k: total(rows, k) for k in ("wall_s", "cpu_s", "read_s", "compare_s")}
        result["peak_rss_bytes"] = peak(rows)
        return result

    step = "replay" if kind == "rest" else "seed"
    first = [row["stage"] for row in rows]
    second = [row[step] for row in rows]
    result = {
        "stage_wall_s": total(first, "wall_s"),
        "stage_cpu_s": total(first, "cpu_s"),
        "stage_peak_rss_bytes": peak(first),
        "staged_bytes": total(first, "staged_bytes"),
        f"{step}_wall_s": total(second, "http_wall_s" if kind == "rest" else "wall_s"),
        f"{step}_cpu_s": total(second, "cpu_s"),
        f"{step}_peak_rss_bytes": peak(second),
    }
    result["wall_s"] = result["stage_wall_s"] + result[f"{step}_wall_s"]
    result["cpu_s"] = result["stage_cpu_s"] + result[f"{step}_cpu_s"]
    result["peak_rss_bytes"] = max(peak(first), peak(second))
    if kind == "rest":
        result["response_body_bytes"] = total(second, "response_body_bytes")
        result["connections"] = total(second, "connections")
    else:
        result["temporary_bytes"] = total(second, "temporary_bytes")
    return result


def compare(before, after, cases=None):
    if before.keys() != after.keys():
        changed = sorted(before.keys() ^ after.keys())
        raise ValueError(f"case roster differs for {len(changed)} cases, starting at {changed[0]}")
    if cases is not None and cases != len(before):
        raise ValueError(f"expected {cases} cases, found {len(before)}")
    digest = hashlib.sha256()
    for key in sorted(before):
        expected = signature(key, before[key])
        if expected != signature(key, after[key]):
            raise ValueError(f"workload or output changed for {key}")
        digest.update((expected + "\n").encode())
    kind = next(iter(before))[0]
    left, right = (summarize(kind, records.values()) for records in (before, after))
    summary = {"benchmark": kind, "cases": len(before), "verified_sha256": digest.hexdigest()}
    if kind == "rest":
        for field in ("rows", "requests", "decoded_bytes"):
            summary[field] = sum(r["replay"][field] for r in before.values())
        scopes = {r.get("scope", "isolated") for run in (before, after) for r in run.values()}
        if scopes == {"shared"}:
            # The writer, HTTP client and server share one high-water mark.
            # Only the bytes and request counts are comparable across modes.
            summary["scope"] = "shared"
            fields = ("staged_bytes", "response_body_bytes", "connections")
            left, right = ({key: row[key] for key in fields} for row in (left, right))
        elif scopes != {"isolated"}:
            raise ValueError("mixed or unknown REST measurement scopes")
    elif kind == "mongo":
        summary["import_bytes"] = sum(r["seed"]["import_bytes"] for r in before.values())
    elif kind in ("population", "reference"):
        summary["tasks"] = len({r["task"] for r in before.values()})
        for field in ("tables", "marts", "rows", "output_rows"):
            summary[field] = sum(r[field] for r in before.values())
    else:
        tables = {r["table"]: r["rows"] for r in before.values()}
        summary.update(tables=len(tables), rows=sum(tables.values()))
        if all(r["scenario"] == "export" for r in before.values()):
            summary["matched"] = sum(r["result"]["match"] is True for r in before.values())
    summary["metrics"] = deltas(left, right)
    return summary


def deltas(left, right):
    return {
        k: {
            "before": v,
            "after": right[k],
            "factor": v / right[k] if right[k] else None,
            "reduction_pct": 100 * (1 - right[k] / v) if v else None,
        }
        for k, v in left.items()
    }


def median_report(reports):
    """Take the median of full-run measurements after checking every repeat."""
    first = reports[0]
    if any(r.get("scope") != first.get("scope") for r in reports[1:]):
        raise ValueError("inconsistent measurement scope across repeated runs")
    if any(r["verified_sha256"] != first["verified_sha256"] for r in reports[1:]):
        raise ValueError("case roster or outputs differ across repeated runs")
    left, right = (
        {key: median(r["metrics"][key][side] for r in reports) for key in first["metrics"]}
        for side in ("before", "after")
    )
    return {**first, "runs": len(reports), "metrics": deltas(left, right)}


def compare_reference(reference, after, cases=None):
    """Use a checked report's after measurements for future regression tests."""
    current = compare(after, after, cases)
    for key in ("benchmark", "cases", "verified_sha256"):
        if current[key] != reference[key]:
            raise ValueError(f"{key} differs from the saved workload or its outputs")
    baseline = {k: number(reference["metrics"][k], "after") for k in current["metrics"]}
    current["metrics"] = deltas(baseline, {k: v["after"] for k, v in current["metrics"].items()})
    return current


def check_limits(report, limits):
    for limit in limits:
        key, _, raw = limit.partition("=")
        maximum = float(raw)
        if not math.isfinite(maximum) or maximum < 0 or key not in report["metrics"]:
            raise ValueError(f"invalid maximum ratio {limit!r}")
        metric = report["metrics"][key]
        if metric["after"] > maximum * metric["before"]:
            raise ValueError(f"{key} exceeds {maximum:g} times its baseline")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument(
        "--pair",
        action="append",
        type=Path,
        nargs=2,
        default=[],
        metavar=("BEFORE", "AFTER"),
        help="Include another run in the median",
    )
    parser.add_argument(
        "--reference",
        action="store_true",
        help="Use the after measurements and output digest of a saved report as baseline",
    )
    parser.add_argument(
        "--cases", type=int, help="Require an exact roster size, even for matching logs"
    )
    parser.add_argument("--max-ratio", action="append", default=[], metavar="METRIC=LIMIT")
    args = parser.parse_args()
    try:
        if args.reference:
            if args.pair:
                parser.error("--pair cannot be used with --reference")
            report = compare_reference(
                json.loads(args.before.read_text()), load(args.after), args.cases
            )
        else:
            pairs = [(args.before, args.after), *args.pair]
            report = median_report([compare(load(a), load(b), args.cases) for a, b in pairs])
        print(json.dumps(report, indent=2, allow_nan=False))
        check_limits(report, args.max_ratio)
    except (KeyError, ValueError, TypeError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
