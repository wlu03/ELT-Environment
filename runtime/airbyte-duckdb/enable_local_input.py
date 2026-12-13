"""Enable a checked shortcut for local RECORD messages in the v5 image."""

import shutil
from pathlib import Path

import destination_duckdb.destination
from airbyte_cdk.models import AirbyteRecordMessage


def install():
    if set(AirbyteRecordMessage.__fields__) != {"namespace", "stream", "data", "emitted_at"}:
        raise RuntimeError("unexpected Airbyte record schema")
    if AirbyteRecordMessage.__validators__:
        raise RuntimeError("unexpected Airbyte record validators")
    path = Path(destination_duckdb.destination.__file__)
    source = path.read_text()
    destination = "class DestinationDuckdb(Destination):"
    local = '        local_job = bool(job_id) and path.startswith("/local/")'
    if source.count(destination) != 1 or source.count(local) != 1:
        raise RuntimeError("expected the pinned, bounded DuckDB connector")
    source = source.replace(
        destination,
        f"""from ._elt_input import LocalInput


{destination}
    def _parse_input_stream(self, input_stream):
        return LocalInput(input_stream, super()._parse_input_stream)
""",
        1,
    )
    source = source.replace(
        local,
        local
        + """
        if local_job and isinstance(input_messages, LocalInput):
            input_messages = input_messages.for_write(Type.RECORD)""",
        1,
    )
    shutil.copyfile(Path(__file__).with_name("local_input.py"), path.with_name("_elt_input.py"))
    path.write_text(source)


if __name__ == "__main__":
    install()
