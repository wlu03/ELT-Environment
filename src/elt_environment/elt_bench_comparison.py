"""Compare ELT-Bench mart CSVs with exact keys and unordered rows."""

import re
from decimal import Decimal, InvalidOperation
from pathlib import Path

import numpy as np
import pandas as pd

IDENTIFIER = re.compile(r"(?:^|_)(?:id|ids|key|code|guid|uuid|sku|isbn|upc|ean|zip)(?:_|$)")
UNPADDED_NUMBER = re.compile(r"[+-]?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?")


def exact_key(value: str) -> tuple:
    # Warehouses may serialize an integer key as a decimal. Preserve text IDs
    # with leading zeroes, and avoid converting large IDs through a float.
    if UNPADDED_NUMBER.fullmatch(value):
        try:
            return (0, Decimal(value))
        except InvalidOperation:
            pass
    return (1, value)


def compare_csv(reference: Path, candidate: Path, keys: list[str]) -> dict:
    # The published CSVs use empty fields for NULL. Values such as "NA" and
    # "NULL" are ordinary strings in both the reference and candidate.
    expected = pd.read_csv(reference, dtype=str, keep_default_na=False)
    actual = pd.read_csv(candidate, dtype=str, keep_default_na=False)
    exact = {name.casefold() for name in keys}
    exact.update(
        name.casefold()
        for name in expected.columns
        if IDENTIFIER.search(re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name).casefold())
    )
    labels = dict(zip(expected.columns.str.casefold(), expected.columns))
    expected.columns = expected.columns.str.casefold()
    actual.columns = actual.columns.str.casefold()
    if not expected.columns.is_unique or not actual.columns.is_unique:
        return {"match": False, "status": "ambiguous_columns"}
    missed = [labels[name] for name in expected if name not in actual]
    if missed or len(expected) != len(actual):
        status = "missing_columns" if missed else "row_count"
        return {"match": False, "status": status, "missed": missed, "unmatched": []}

    # Use the reference's column order on both sides. Exact columns identify
    # rows before approximate measures break ties, including duplicate keys.
    actual = actual.loc[:, expected.columns]
    numeric = set()
    for name in expected:
        if name in exact:
            expected[name] = expected[name].map(exact_key)
            actual[name] = actual[name].map(exact_key)
            continue
        left = pd.to_numeric(expected[name], errors="coerce")
        right = pd.to_numeric(actual[name], errors="coerce")
        if left.isna().equals(expected[name].eq("")) and right.isna().equals(actual[name].eq("")):
            numeric.add(name)
            expected[name], actual[name] = left, right
        else:
            expected[name] = expected[name].str.strip().str.casefold()
            actual[name] = actual[name].str.strip().str.casefold()

    order = [name for name in expected if name not in numeric]
    order.extend(name for name in expected if name in numeric)
    expected = expected.sort_values(order).reset_index(drop=True)
    actual = actual.sort_values(order).reset_index(drop=True)
    matched, unmatched = [], []
    for name in expected:
        if name in numeric:
            same = np.isclose(expected[name], actual[name], rtol=1e-2, atol=1e-9, equal_nan=True).all()
        else:
            same = expected[name].equals(actual[name])
        (matched if same else unmatched).append(labels[name])
    return {"match": not unmatched, "status": "ok", "matched": matched,
            "unmatched": unmatched, "missed": []}
