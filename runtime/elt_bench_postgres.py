"""Prepare large CSV loads for the disposable ELT-Bench PostgreSQL 16 image."""

from __future__ import annotations

import os
import re
import struct
from pathlib import Path
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile, ZipInfo

# Smaller inputs use the original script. At this threshold 32 of 215 files
# account for more than 99% of the CSV bytes in the local benchmark.
_MIN_BYTES = 8 << 20
_NAME = r"[A-Za-z_][A-Za-z_0-9]*"
_REFERENCE = rf"(?:{_NAME}|\$TABLE_NAME[0-9]*)"
_PSQL = "PGPASSWORD=$DB_PASSWORD psql -h $HOST -U $DB_USER -p $DB_PORT -d $DB_NAME"
_CSV = "DELIMITER ',' CSV HEADER"
_EXPLICIT_CSV = r"""WITH (FORMAT csv, HEADER true, QUOTE '\"', ESCAPE '\"')"""
_COPY = re.compile(
    rf'^{re.escape(_PSQL)} -c "\\(?:COPY|copy) (?P<table>{_REFERENCE}) '
    rf"FROM '\$1/data/\$DB_NAME/(?P<file>{_REFERENCE})\.csv' "
    rf'(?P<options>{re.escape(_CSV)}|{re.escape(_EXPLICIT_CSV)});"[ \t]*$',
    re.M,
)
_CREATE = re.compile(
    rf' -c "\s*CREATE TABLE\s+(?P<table>{_REFERENCE})\s*\((?P<columns>[^";]+)\)\s*;?\s*"'
)


def _gzip_member(archive: ZipFile, info: ZipInfo, path: Path) -> bool:
    """Wrap the existing raw DEFLATE payload in a gzip header and trailer.

    ZipFile.open validates the local name, member boundaries and flags.
    pread leaves the archive's shared file position alone. gzip checks the
    original uncompressed length and CRC while PostgreSQL consumes the CSV.
    """
    if info.compress_type != ZIP_DEFLATED or not hasattr(os, "pread"):
        return False
    try:
        fd = archive.fp.fileno()
    except (AttributeError, OSError):
        return False
    with archive.open(info):
        header = os.pread(fd, 30, info.header_offset)
        if len(header) != 30 or header[:4] != b"PK\x03\x04":
            raise BadZipFile("invalid local ZIP header")
        name, extra = struct.unpack_from("<HH", header, 26)
        offset = info.header_offset + 30 + name + extra
        remaining = info.compress_size
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as out:
            out.write(b"\x1f\x8b\x08\x00\x00\x00\x00\x00\x00\xff")
            while remaining:
                block = os.pread(fd, min(1 << 20, remaining), offset)
                if not block:
                    raise BadZipFile("truncated DEFLATE payload")
                out.write(block)
                remaining -= len(block)
                offset += len(block)
            out.write(struct.pack("<II", info.CRC, info.file_size & 0xFFFFFFFF))
    return True


def _primary_key(script, match):
    """Only defer an ordinary primary key on the table just created here."""
    previous = script[: match.start()].rstrip().rsplit(_PSQL, 1)
    if len(previous) != 2:
        return False
    create = _CREATE.fullmatch(previous[1])
    if not create or create["table"] != match["table"]:
        return False
    columns = create["columns"].upper()
    return "PRIMARY KEY" in columns and not any(
        word in columns
        for word in ("UNIQUE", "REFERENCES", "CONSTRAINT", "DEFERRABLE", "USING", "--")
    )


def _load(table, path, options, defer):
    # The path and table consist of checked identifiers and fixed literals.
    # Keep the command on the psql client, never in a server-side shell.
    copy = rf"\COPY {table} FROM PROGRAM 'gzip -dc {path}' {options}"
    psql = f"{_PSQL} -1 -v ON_ERROR_STOP=1"
    if not defer:
        return f'{psql} -c "{copy};"'
    # Use the actual key name and declaration from the newly created table.
    # One transaction rolls back both the COPY and the key change on errors.
    return rf"""{psql} -f - <<'ELT_LOAD'
SELECT conname AS key_name, pg_get_constraintdef(oid) AS key_def
FROM pg_constraint WHERE contype = 'p' AND conrelid = '{table}'::regclass
\gset
ALTER TABLE {table} DROP CONSTRAINT :"key_name";
{copy}
ALTER TABLE {table} ADD CONSTRAINT :"key_name" :key_def;
ELT_LOAD"""


def prepare_postgres(script: str, database: str, archive: ZipFile, members, root: Path):
    """Return the generated script and the members that no longer need extraction."""
    if not re.fullmatch(_NAME, database) or len(_COPY.findall(script)) != script.count(".csv"):
        return script, set()
    files = {Path(name).name: name for name in members}
    variables = dict(re.findall(rf'^(TABLE_NAME[0-9]*)="({_NAME})"', script, re.M))
    if len(variables) != len(re.findall(r"^\s*TABLE_NAME[0-9]*=", script, re.M)):
        return script, set()
    packed = set()

    def resolve(name):
        return variables.get(name[1:]) if name.startswith("$") else name

    def replace(match):
        table, stem = resolve(match["table"]), resolve(match["file"])
        if table is None or table != stem:
            return match[0]
        filename = f"{stem}.csv"
        member = files.get(filename)
        if not member:
            return match[0]
        info = archive.getinfo(member)
        if info.file_size < _MIN_BYTES:
            return match[0]
        relative = Path("data") / database / f"{filename}.gz"
        if member not in packed and not _gzip_member(archive, info, root / relative):
            return match[0]
        packed.add(member)
        return _load(
            table,
            f"/original/{relative.as_posix()}",
            match["options"],
            match["options"] == _CSV and _primary_key(script, match),
        )

    return _COPY.sub(replace, script), packed
