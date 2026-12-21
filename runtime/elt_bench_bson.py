"""Encode flat scalar records for the pinned MongoDB restore tool.

The fixture source is a CSV. Only the BSON 1.1 types needed for its JSON
representation are supported here. Unusual columns use the JSON importer.
https://bsonspec.org/spec.html
"""

from __future__ import annotations

import math
from struct import Struct

_INT = Struct("<i").pack
_LONG = Struct("<q").pack
_DOUBLE = Struct("<d").pack


class UseJSON(ValueError):
    """A value requires the original importer's parsing or error handling."""


def _prefixes(key: str) -> tuple[bytes, ...]:
    # Leave explicit identifiers and Extended JSON keys to mongoimport.
    if (
        type(key) is not str
        or not key
        or key == "_id"
        or key.startswith("$")
        or "." in key
        or "\0" in key
    ):
        raise UseJSON
    name = key.encode() + b"\0"
    return tuple(tag + name for tag in (b"\x02", b"\x10", b"\x12", b"\x01", b"\x08"))


def encode_documents(columns, rows, *, stringify_loyalty=False):
    """Emit one length-prefixed document per row, omitting absent fields."""
    fields = tuple(map(_prefixes, columns))
    if not fields or len(fields) != len(set(columns)):
        raise UseJSON
    loyalty = columns.index("loyalty") if stringify_loyalty and "loyalty" in columns else None
    for row in rows:
        values = []
        if loyalty is not None and isinstance(row[loyalty], (int, float)):
            row = (*row[:loyalty], str(row[loyalty]), *row[loyalty + 1 :])
        for value, (text, integer, long, double, boolean) in zip(row, fields, strict=True):
            if value is None:
                continue
            if type(value) is int:
                if -(1 << 31) <= value < (1 << 31):
                    values.append(integer + _INT(value))
                elif -(1 << 63) <= value < (1 << 63):
                    values.append(long + _LONG(value))
                else:
                    raise UseJSON
            elif type(value) is str:
                data = value.encode()
                if len(data) > 16 << 20:
                    raise UseJSON
                values.append(text + _INT(len(data) + 1) + data + b"\0")
            elif type(value) is float and math.isfinite(value):
                values.append(double + _DOUBLE(value))
            elif type(value) is bool:
                values.append(boolean + (b"\1" if value else b"\0"))
            else:
                raise UseJSON
        body = b"".join(values)
        if len(body) + 5 > 16 << 20:
            raise UseJSON
        yield _INT(len(body) + 5) + body + b"\0"
