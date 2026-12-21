"""Stage the source data and task files from the original ELT-Bench checkout."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
from urllib.parse import parse_qs, urlsplit
from zipfile import ZIP_STORED, BadZipFile, ZipFile

import yaml

from elt_bench_bson import UseJSON, encode_documents
from elt_bench_postgres import prepare_postgres
from elt_taskgen.runtime import source_server


def read_yaml(path: Path):
    """Use LibYAML's safe loader where available for the benchmark manifests."""
    return yaml.load(path.read_text(), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))


@dataclass(frozen=True)
class BenchmarkTask:
    name: str
    bench: Path
    assets: Path
    config: dict
    rest: dict | None

    @property
    def original(self):
        return self.bench / "elt-bench" / "snowflake" / self.name

    @property
    def gold(self):
        return self.assets / "gt_snowflake" / self.name

    @property
    def postgres_script(self):
        return self.bench / "setup" / "sources" / self.name / "postgres.sh"

    @property
    def dbt_utils(self) -> Path | None:
        specification = (self.original / "data_model.yaml").read_text()
        if re.search(r"\bdbt[ _-]utils\b", specification, re.IGNORECASE):
            return self.assets / "dbt_utils"
        return None

    def files(self):
        for entry in self.config.get("flat_files", []):
            table, extension = entry["table"], entry["format"]
            url = urlsplit(entry["path"])
            key, = parse_qs(url.query)["id"]
            if (url.hostname != "drive.google.com" or not re.fullmatch(r"[\w-]+", key)
                    or extension not in {"csv", "jsonl", "parquet"}):
                raise ValueError(f"{self.name}.{table}: unsupported flat-file link")
            yield entry, self.assets / "flat_files" / f"{key}.{extension}"

    def database_files(self):
        for backend in ("postgres", "mongodb"):
            for table in self.config.get(backend, {}).get("config", {}).get("tables", []):
                yield backend, table, f"{table}.csv"
        for entry in self.config.get("aws_s3", {}).get("data", []):
            url = urlsplit(entry["path"])
            yield "s3", entry["table"], url.path.lstrip("/")


def load_task(bench: Path, assets: Path, name: str, upstream_rest: dict, hosts: dict) -> BenchmarkTask:
    original = bench / "elt-bench" / "snowflake" / name
    config = read_yaml(original / "config.yaml")
    rest = None
    if "custom_api" in config:
        names = config["custom_api"]["config"]["tables"]
        rest = {key: deepcopy(upstream_rest[key]) for key in ("version", "type", "spec")}
        rest["check"] = {"type": "CheckStream", "stream_names": names[:1]}
        rest["definitions"] = {
            "base_requester": {
                "type": "HttpRequester", "url_base": f"http://{hosts['elt-api']}:5005",
            },
            "streams": {table: upstream_rest["definitions"]["streams"][table] for table in names},
        }
        rest["streams"] = [{"$ref": f"#/definitions/streams/{table}"} for table in names]
        rest["schemas"] = {table: upstream_rest["schemas"][table] for table in names}
    return BenchmarkTask(name, bench, assets, config, rest)


def check_task(task: BenchmarkTask, counts: dict, database_names: dict, api: ZipFile) -> None:
    specification = read_yaml(task.original / "data_model.yaml")
    models = {model["name"].casefold() for model in specification["models"]}
    gold = {path.stem.casefold() for path in task.gold.glob("*.csv") if path.stat().st_size}
    if not models or models != gold:
        raise ValueError(f"{task.name}: missing or mismatched v5 ground truth")
    sources = []
    for _, table, filename in task.database_files():
        sources.append(table)
        if f"data/{task.name}/{filename}".casefold() not in database_names:
            raise FileNotFoundError(f"{task.name}: database fixture {filename} is missing")
    if "postgres" in task.config and not task.postgres_script.is_file():
        raise FileNotFoundError(f"{task.name}: PostgreSQL setup script is missing")
    for entry, file in task.files():
        sources.append(entry["table"])
        if not file.is_file() or not file.stat().st_size:
            raise FileNotFoundError(f"{task.name}: flat-file fixture {file.name} is missing")
    if task.rest:
        for table, stream in task.rest["definitions"]["streams"].items():
            sources.append(table)
            route = stream["retriever"]["requester"]["path"]
            api.getinfo(f"data{route}.csv")
    if sorted(s.casefold() for s in sources) != sorted(s.casefold() for s in counts):
        raise ValueError(f"{task.name}: configured source streams do not match Stage 1")
    if task.dbt_utils and not (task.dbt_utils / "dbt_project.yml").is_file():
        raise FileNotFoundError(f"{task.name}: the offline dbt_utils package is missing")


def copy_member(archive: ZipFile, member: str, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with archive.open(member) as source, output.open("wb") as handle:
        shutil.copyfileobj(source, handle, length=1024 * 1024)


def discard_imports(seed: Path) -> None:
    """Release only one-shot inputs under a newly created benchmark seed directory.

    Call after successful seeding in run_task. REST and file handlers still
    need their routes throughout the attempt. A reusable SourceEnvironment
    must keep its inputs for subsequent loads.
    """
    rendered = seed / "rendered"
    if seed.is_symlink() or rendered.is_symlink():
        raise ValueError("expected a private benchmark seed directory")
    if (seed / "data").is_dir():
        shutil.rmtree(seed / "data")
    # Docker keeps a read-only mount on each directory until compose down.
    # Keep the mount points in place while removing their one-shot payloads.
    for path in (rendered / "mongodb", rendered / "s3"):
        if path.is_symlink():
            raise ValueError("expected a private benchmark input directory")
        if path.is_dir():
            for item in path.iterdir():
                if item.is_symlink() or not item.is_dir():
                    item.unlink()
                else:
                    shutil.rmtree(item)
    (seed / "postgres.sh").unlink(missing_ok=True)


def _validate_mongo_table(table: str) -> None:
    if not re.fullmatch("[a-zA-Z_][a-zA-Z0-9_]*", table):
        raise ValueError("invalid MongoDB table")


def stage_mongo_member(database: ZipFile, member: str, folder: Path, table: str, *,
                       stringify_loyalty=False, binary=True, cache: Path | None = None) -> Path:
    """Optionally reuse just the compressed BSON between repeated local evaluations."""
    def render():
        with database.open(member) as csv:
            return stage_mongo(csv, folder, table, stringify_loyalty=stringify_loyalty,
                               binary=binary)

    if cache is None or not binary:
        return render()
    _validate_mongo_table(table)
    import numpy as np
    import pandas as pd

    # Hash the actual CSV and all parser choices, independent of ZIP metadata.
    with database.open(member) as data:
        digest = hashlib.file_digest(data, "sha256")
    recipe = ("bson-v1", stringify_loyalty, sys.implementation.cache_tag, pd.__version__,
              np.__version__, pd.options.mode.string_storage,
              getattr(pd.options.future, "infer_string", None))
    digest.update(json.dumps(recipe).encode())
    cache.mkdir(parents=True, exist_ok=True, mode=0o700)
    archive = cache / f"{digest.hexdigest()}.mongo.zip"
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"{table}.bson.gz"
    name = "collection.bson.gz"

    def copy_hashed(source, out):
        checksum = hashlib.sha256()
        while block := source.read(1024 * 1024):
            checksum.update(block)
            out.write(block)
        return checksum.hexdigest().encode()

    try:
        with ZipFile(archive) as stored:
            if stored.comment[:64] != digest.hexdigest().encode() or stored.namelist() != [name]:
                raise BadZipFile("different source, format or contents")
            info = stored.getinfo(name)
            if info.compress_type != ZIP_STORED or info.flag_bits & 1 or not info.file_size:
                raise BadZipFile("unsupported MongoDB cache entry")
            with stored.open(info) as source, target.open("wb") as out:
                if copy_hashed(source, out) != stored.comment[64:]:
                    raise BadZipFile("damaged MongoDB cache entry")
            return target
    except (FileNotFoundError, BadZipFile, EOFError, ValueError):
        target.unlink(missing_ok=True)

    result = render()
    if result == target:
        # Publish only complete entries, even if two lanes miss the same key.
        with tempfile.TemporaryDirectory(dir=cache) as temp:
            packed = Path(temp) / "collection.zip"
            with ZipFile(packed, "w") as stored:
                with result.open("rb") as source, stored.open(name, "w", force_zip64=True) as out:
                    stored.comment = digest.hexdigest().encode() + copy_hashed(source, out)
            packed.chmod(0o600)
            os.replace(packed, archive)
    return result


def stage_mongo(csv_file, directory: Path, table: str, *, stringify_loyalty=False,
                binary=True) -> Path:
    """Stage a complete import, retrying unusual CSVs with the original JSON writer."""
    _validate_mongo_table(table)
    if binary and getattr(csv_file, "seekable", lambda: False)():
        start = csv_file.tell()
        target = directory / f"{table}.bson.gz"
        try:
            write_records(csv_file, target, for_mongo=True, binary=True,
                          stringify_loyalty=stringify_loyalty)
            return target
        except UseJSON:
            target.unlink(missing_ok=True)
            csv_file.seek(start)
    target = directory / f"{table}.jsonl"
    write_records(csv_file, target, for_mongo=True, stringify_loyalty=stringify_loyalty)
    return target


def write_records(csv_file, output: Path, *, for_mongo: bool = False, stringify_loyalty=False,
                  page_size: int = 9973, binary=False):
    """Preserve the upstream pandas CSV interpretation for REST and MongoDB."""
    import pandas as pd

    if type(page_size) is not int or page_size < 1:
        raise ValueError("REST page size must be a positive integer")

    def write(frames):
        if for_mongo:
            output.parent.mkdir(parents=True, exist_ok=True)
            if binary:
                with output.open("wb") as raw, gzip.GzipFile(
                    fileobj=raw, filename="", mode="wb", mtime=0, compresslevel=1,
                ) as handle:
                    for frame in frames:
                        frame = frame.sort_index(axis=1)
                        columns = tuple(frame.columns)
                        for start in range(0, len(frame), page_size):
                            rows = _document_values(frame.iloc[start:start + page_size])
                            handle.write(b"".join(encode_documents(
                                columns, rows, stringify_loyalty=stringify_loyalty,
                            )))
                        del frame
                    if not handle.tell():
                        # Empty collections use an empty file and an explicit create.
                        raise UseJSON
                return
            with output.open("wb") as handle:
                for frame in frames:
                    _write_documents(frame, handle, page_size, stringify_loyalty)
                    del frame
        else:
            batches = _rest_batches(frames, page_size)
            if hasattr(source_server, "write_rest_pages"):
                source_server.write_rest_pages(output.parent, batches)
            else:
                # The pilot's original source server reads JSON pages by filename.
                directory = output.parent
                directory.mkdir(parents=True, exist_ok=True)
                names, count = [], 0
                for index, (size, data) in enumerate(batches):
                    name = f"page-{index}.json"
                    (directory / name).write_bytes(b'{"data":' + data + b'}')
                    names.append(name)
                    count += size
                (directory / "index.json").write_text(json.dumps({"pages": names, "row_count": count}))

    if getattr(csv_file, "seekable", lambda: False)():
        start = csv_file.tell()
        chunk = min(_READ_ROWS, 32_768) if for_mongo else _READ_ROWS
        try:
            with pd.read_csv(csv_file, chunksize=chunk) as frames:
                write(_uniform_frames(frames, csv_file, start))
            return
        except _MixedTypes as mismatch:
            columns = mismatch.columns
            csv_file.seek(start)

        if for_mongo and columns:
            # A few missing ZIP codes can change the type of an otherwise
            # integral column. Infer those columns together, without keeping
            # all the text fields of the original file resident.
            projection = _numeric_projection(csv_file, columns)
            csv_file.seek(start)
            if projection is not None:
                try:
                    with pd.read_csv(csv_file, chunksize=chunk) as frames:
                        write(_uniform_frames(frames, csv_file, start, projection))
                    return
                except _MixedTypes:
                    # Another change outside the projection needs full inference.
                    csv_file.seek(start)
                del projection
    write((pd.read_csv(csv_file),))


_READ_ROWS = 65_536
_PROJECTION_CELLS = 2_097_152  # 16 MiB of int64 or float64 values


class _MixedTypes(Exception):
    def __init__(self, columns=()):
        super().__init__("inconsistent CSV column types")
        self.columns = columns


def _numeric_projection(csv_file, columns):
    import pandas as pd

    limit = _PROJECTION_CELLS // len(columns)
    try:
        fixed = pd.read_csv(csv_file, usecols=columns, nrows=limit + 1)
    except ValueError:
        return None
    if (len(fixed) > limit or not isinstance(fixed.index, pd.RangeIndex)
            or set(fixed.columns) != set(columns)
            or any(dtype not in ("float64", "int64") for dtype in fixed.dtypes)):
        return None
    return fixed


# When pandas sees only integers and missing values in a chunk, it parses
# integers first, then casts to float. That drops the sign of -0 and turns
# -2**63 into NA. The same tokens next to a fraction use the float parser.
# Check the original bytes only if a multi-chunk input can hit this ambiguity.
_SENTINEL = re.compile(rb'-(?:0{32}|0{0,31}9223372036854775808|0{1,31}[,\s\x00"])')


def _has_sentinel(stream):
    # 32 leading zeroes alone are enough to request full inference. Each
    # possible match fits in a 64-byte overlap. Keep the preceding byte
    # to avoid treating ordinary hyphens in dates and codes as minus signs.
    tail = b""
    while True:
        block = stream.read(1024 * 1024)
        if isinstance(block, str):
            block = block.encode()
        data = tail + (block or b",")
        for match in _SENTINEL.finditer(data):
            if not match.start() or data[match.start() - 1] in b' \t\r\n\v\f",':
                return True
        if not block:
            return False
        tail = data[-64:]


def _nullable_integer(series):
    """Flag a possible conversion, forcing full inference for large integers."""
    import numpy as np

    values = series.to_numpy()
    missing = np.isnan(values)
    if not missing.any():
        return False
    valid = values[~missing]
    if not np.all(np.trunc(valid) == valid):
        return False
    if np.any(np.abs(valid) >= 2**53):
        raise _MixedTypes
    return True


def _uniform_frames(frames, source, start, projection=None):
    import pandas as pd

    types = None
    nullable = False
    offset = 0
    chunks = 0
    for frame in frames:
        chunks += 1
        if projection is not None:
            stop = offset + len(frame)
            if (stop > len(projection) or not isinstance(frame.index, pd.RangeIndex)
                    or frame.index.start != offset):
                raise _MixedTypes
            for name in projection:
                frame[name] = projection[name].iloc[offset:stop].to_numpy()
            offset = stop
        if types is None:
            types = frame.dtypes
            if any(t.kind == "O" and not isinstance(t, pd.StringDtype) for t in types):
                raise _MixedTypes
        elif not types.equals(frame.dtypes):
            if (projection is None and isinstance(frame.index, pd.RangeIndex)
                    and types.index.equals(frame.columns)):
                changed = [name for name in frame if types[name] != frame[name].dtype]
                if all({str(types[c]), str(frame[c].dtype)} == {"int64", "float64"}
                       for c in changed):
                    # Remaining integer columns could also contain late nulls.
                    names = [c for c in frame if types[c] == "int64" or c in changed]
                    if 0 < len(names) <= 8 and len(names) * frame.index.stop <= _PROJECTION_CELLS:
                        raise _MixedTypes(names)
            raise _MixedTypes
        for col, dtype in types.items():
            if dtype.kind == "f" and (projection is None or col not in projection):
                nullable |= _nullable_integer(frame[col])
        yield frame
        del frame
    if chunks > 1 and nullable:
        source.seek(start)
        if _has_sentinel(source):
            raise _MixedTypes
    if projection is not None and offset != len(projection):
        raise _MixedTypes


def _native_rest(frame):
    import pandas as pd
    import numpy as np

    if not all(re.fullmatch(r"[a-zA-Z0-9_]+", col) for col in frame.columns):
        return False
    for col, dtype in frame.dtypes.items():
        if dtype.kind in "ib" or isinstance(dtype, pd.StringDtype):
            continue
        if dtype.kind != "f":
            return False
        # pandas can round fractions, use exponent notation, discard
        # negative zero or encode infinities as null. Use its native path
        # only for small integral floats and missing values.
        data = frame[col].to_numpy()
        valid = data[~np.isnan(data)]
        if (np.any(np.abs(valid) > 999_999_999)
                or np.any(np.trunc(valid) != valid)
                or np.any((valid == 0) & np.signbit(valid))):
            return False
    return True


def _rest_batches(frames, page_size):
    import pandas as pd

    tail = None
    for frame in frames:
        if tail is not None:
            frame = pd.concat([tail, frame], ignore_index=True)
            tail = None
        if len(frame) >= _READ_ROWS and (remainder := len(frame) % page_size):
            tail = frame.iloc[-remainder:].copy()
            frame = frame.iloc[:-remainder]
        yield from _encode_pages(frame, page_size)
    if tail is not None:
        yield from _encode_pages(tail, page_size)


def _encode_pages(frame, page_size):
    frame = frame.sort_index(axis=1)
    fast = _native_rest(frame)
    columns = tuple(frame.columns)
    for start in range(0, len(frame), page_size):
        page = frame.iloc[start:start + page_size]
        if fast:
            # Match json.dumps(ensure_ascii=True) for slashes and U+007F.
            text = page.to_json(orient="records").replace("\\/", "/").replace("\x7f", r"\u007f")
        else:
            # Preserve int64 IDs next to floats and convert missing values to None.
            values = page.to_numpy(dtype=object, na_value=None)
            rows = [dict(zip(columns, row)) for row in values.tolist()]
            text = json.dumps(rows, separators=(",", ":"), default=str)
        yield len(page), (text + "\n").encode()


def _document_values(page):
    # Avoid a transposed object array between pandas and the two encoders.
    arrays = (col.to_numpy(dtype=object, na_value=None).tolist() for _, col in page.items())
    return zip(*arrays)


def _write_documents(frame, handle, page_size, stringify_loyalty):
    import pandas as pd
    from pydantic_core import to_json

    frame = frame.sort_index(axis=1)
    columns = tuple(frame.columns)

    # Mongo imports strip null-valued fields. Language-specific encoders can
    # spell the same float differently (e.g. 0.00001 vs 1e-05). Check each
    # page's actual floating-point vocabulary before using the native encoder.
    # Mixed object columns retain the original stdlib conversion.
    native = all(
        dtype.kind in "iubf" or isinstance(dtype, pd.StringDtype) for dtype in frame.dtypes
    )
    floats = [col for col, dtype in frame.dtypes.items() if dtype.kind == "f"]
    encode = json.JSONEncoder(ensure_ascii=False, separators=(",", ":"), default=str).encode

    def documents(page):
        for values in _document_values(page):
            if None in values:
                row = {key: value for key, value in zip(columns, values) if value is not None}
            else:
                row = dict(zip(columns, values))
            if stringify_loyalty and isinstance(row.get("loyalty"), (int, float)):
                row["loyalty"] = str(row["loyalty"])
            yield row

    def exact_floats(page):
        for col in floats:
            values = page[col].dropna().unique().tolist()
            if to_json(values) != encode(values).encode():
                return False
        return True

    for start in range(0, len(frame), page_size):
        page = frame.iloc[start:start + page_size]
        if native and exact_floats(page):
            handle.write(b"\n".join(map(to_json, documents(page))))
        else:
            handle.write("\n".join(map(encode, documents(page))).encode())
        handle.write(b"\n")


def stage_rest(api: ZipFile, member: str, directory: Path, page_size: int,
               cache: Path | None = None) -> None:
    """Optionally reuse packed pages between attempts, never between different inputs."""
    if cache is not None and not hasattr(source_server, "validate_packed_index"):
        raise ValueError("--rest-cache requires a taskgen source server with packed pages")
    if cache is None:
        with api.open(member) as data:
            write_records(data, directory / "page.json", page_size=page_size)
        return

    import numpy as np
    import pandas as pd

    # Hash the actual CSV, not a filename, timestamp or ZIP CRC. Include the
    # parser versions and bump the recipe when the wire representation changes.
    with api.open(member) as data:
        digest = hashlib.file_digest(data, "sha256")
    recipe = ("rest-v3", page_size, sys.implementation.cache_tag, pd.__version__, np.__version__)
    digest.update(json.dumps(recipe).encode())
    cache.mkdir(parents=True, exist_ok=True, mode=0o700)
    archive = cache / f"{digest.hexdigest()}.zip"
    directory.mkdir(parents=True, exist_ok=True)
    try:
        with ZipFile(archive) as stored:
            if stored.comment != digest.digest():
                raise BadZipFile("different source or recipe")
            # Read only the file names we generate, validating every ZIP CRC.
            # A cache entry must never choose a path in the staging workspace.
            for info in stored.infolist():
                if info.compress_type != ZIP_STORED or info.flag_bits & 1:
                    raise BadZipFile("unexpected cache member format")
            index = stored.read("index.json")
            pages = source_server.validate_packed_index(json.loads(index))
            if len(stored.infolist()) != len(pages) + 1:
                raise BadZipFile("unexpected cache inventory")
            for number, entry in enumerate(pages, start=1):
                name = f"page_{number:04d}.json.gz"
                payload = stored.read(name)
                if entry["file"] != name or hashlib.sha256(payload).hexdigest() != entry["sha256"]:
                    raise BadZipFile("damaged packed page")
                (directory / name).write_bytes(payload)
            (directory / "index.json").write_bytes(index)
            return
    except (FileNotFoundError, BadZipFile, KeyError, TypeError, ValueError):
        # Cache misses and corrupt entries both rebuild from the authoritative CSV.
        pass

    with api.open(member) as data:
        write_records(data, directory / "page.json", page_size=page_size)
    # Publish atomically so parallel lanes can share a directory. The individual
    # pages are already gzip members, so the outer ZIP just stores their bytes.
    with tempfile.TemporaryDirectory(dir=cache) as temp:
        target = Path(temp) / "pages.zip"
        with ZipFile(target, "w") as stored:
            stored.comment = digest.digest()
            index = (directory / "index.json").read_bytes()
            stored.writestr("index.json", index)
            for entry in json.loads(index)["pages"]:
                stored.write(directory / entry["file"], entry["file"])
        target.chmod(0o600)
        os.replace(target, archive)


def stage_postgres(task, database, database_names, root, *, bulk=True):
    script = task.postgres_script.read_text()
    database_name = re.search(r'^DB_NAME="([\w]+)"', script, re.MULTILINE)
    if not database_name or "DB_PORT=5433" not in script:
        raise ValueError(f"{task.name}: unsupported PostgreSQL setup layout")
    pg_database = database_name.group(1)
    script = re.sub(r"^DB_PORT=5433\b", "DB_PORT=5432", script, flags=re.M)
    members = [
        database_names[f"data/{task.name}/{filename}".casefold()]
        for backend, _, filename in task.database_files() if backend == "postgres"
    ]
    packed = set()
    if bulk:
        script, packed = prepare_postgres(script, pg_database, database, members, root)
    for member in members:
        if member not in packed:
            copy_member(database, member, root / "data" / pg_database / Path(member).name)
    (root / "postgres.sh").write_text(script)
    return pg_database


def stage_sources(task: BenchmarkTask, database: ZipFile, database_names: dict, api: ZipFile,
                  root: Path, hosts: dict, *, rest_cache: Path | None = None,
                  binary_mongo=True, mongo_cache: Path | None = None,
                  bulk_postgres=True) -> tuple[dict, dict]:
    config = deepcopy(task.config)
    config.pop("snowflake")
    config["Airbyte"]["config"].pop("snowflake_definition_id", None)
    tables = {}
    postgres = config.get("postgres", {}).get("config")
    if postgres:
        pg_database = stage_postgres(task, database, database_names, root, bulk=bulk_postgres)
        postgres.update(host=hosts["elt-postgres"], database=pg_database)

    mongo = config.get("mongodb", {}).get("config")
    if mongo:
        mongo["connection_string"] = mongo["connection_string"].replace(
            "elt-mongodb", hosts["elt-mongodb"],
        )
    s3 = config.get("aws_s3")
    if s3:
        s3["AWS_ENDPOINT_URL"] = f"http://{hosts['elt-localstack']}:4566"
    object_paths = {entry["table"]: urlsplit(entry["path"]) for entry in (s3 or {}).get("data", [])}

    rendered = root / "rendered"
    for backend, table, filename in task.database_files():
        if backend == "postgres":
            continue
        member = database_names[f"data/{task.name}/{filename}".casefold()]
        if backend == "mongodb":
            output = stage_mongo_member(
                database, member, rendered / "mongodb", table, binary=binary_mongo, cache=mongo_cache,
                stringify_loyalty=(task.name, table) == ("card_games", "cards"),
            )
            relative = output.relative_to(rendered)
            tables[table] = {"backend": backend, "collection": table, "rendered_file": str(relative)}
        else:
            relative = Path("s3") / table
            object_path = object_paths[table]
            copy_member(database, member, rendered / relative / Path(member).name)
            tables[table] = {
                "backend": "s3", "bucket": object_path.hostname, "object_key": filename,
                "rendered_dir": str(relative), "rendered_parts_glob": Path(member).name,
            }

    if task.rest:
        for table, stream in task.rest["definitions"]["streams"].items():
            route = stream["retriever"]["requester"]["path"]
            relative = Path("rest") / table
            strategy = stream["retriever"]["paginator"]["pagination_strategy"]
            stage_rest(api, f"data{route}.csv", rendered / relative, strategy["page_size"], rest_cache)
            tables[table] = {"backend": "rest", "route": route, "rendered_dir": str(relative)}

    for entry, (_, original) in zip(config.get("flat_files", []), task.files(), strict=True):
        table = entry["table"]
        relative = Path("files") / f"{table}.{entry['format']}"
        (rendered / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(original, rendered / relative)
        entry["path"] = f"https://{hosts['elt-files']}:8443/{relative.as_posix()}"
        tables[table] = {"backend": "files", "url": entry["path"], "rendered_file": str(relative)}

    rendered.mkdir(exist_ok=True)
    return config, {"database": mongo["database"] if mongo else task.name, "tables": tables}
