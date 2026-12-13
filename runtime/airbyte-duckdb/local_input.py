"""Decode the common local Airbyte record without constructing two Pydantic models.

This is specific to the pinned destination and its three raw columns. Control
messages, type coercions, extra fields, and malformed lines all belong to the
CDK. Only local writes opt into the projection. Iterating the wrapper normally
still yields the CDK's complete AirbyteMessage objects.
"""

import json
from collections.abc import Iterator
from types import SimpleNamespace

_FIELDS = frozenset(("stream", "namespace", "data", "emitted_at"))


def _record(line):
    try:
        message = json.loads(line)
    except (ValueError, TypeError, RecursionError):
        return None
    if type(message) is not dict or len(message) != 2 or message.get("type") != "RECORD":
        return None
    record = message.get("record")
    # Exact schema of AirbyteRecordMessage in destination-duckdb 0.6.0.
    # JSON object keys are strings. All nested data values are unconstrained.
    if (
        type(record) is dict
        and record.keys() <= _FIELDS
        and type(record.get("stream")) is str
        and type(record.get("emitted_at")) is int
        and type(record.get("data")) is dict
        and (record.get("namespace") is None or type(record["namespace"]) is str)
    ):
        return record
    return None


class LocalInput(Iterator):
    def __init__(self, lines, parse):
        self.lines = iter(lines)
        self.parse = parse
        self.messages = parse(self.lines)

    def __next__(self):
        return next(self.messages)

    def for_write(self, record_type):
        for line in self.lines:
            record = _record(line)
            if record is None:
                yield from self.parse((line,))
            else:
                # write() reads only type, record.stream and record.data.
                # Record messages are consumed locally and never emitted.
                yield SimpleNamespace(type=record_type, record=SimpleNamespace(**record))
