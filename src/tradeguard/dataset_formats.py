"""Streaming adapters for common on-disk ML dataset formats.

The registry is intentionally independent of model frameworks. Built-in formats
use the Python standard library where possible; Apache Arrow support is optional.
Custom adapters can be registered without changing TrainingRun or the manifest
schema.
"""
from __future__ import annotations

import csv
import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Protocol, Sequence


class DatasetFormatError(RuntimeError):
    """Raised when a dataset format cannot be inspected or streamed safely."""


@dataclass(frozen=True)
class DatasetFileInfo:
    format: str
    columns: tuple[str, ...]
    row_count: int


class DatasetFormatAdapter(Protocol):
    """Contract implemented by a TradeGuard dataset source adapter."""

    format_name: str
    extensions: tuple[str, ...]

    def inspect(
        self, path: Path, *, options: Mapping[str, Any] | None = None
    ) -> DatasetFileInfo:
        ...

    def iter_records(
        self,
        path: Path,
        *,
        columns: Sequence[str] | None = None,
        options: Mapping[str, Any] | None = None,
    ) -> Iterator[dict[str, Any]]:
        ...


_ADAPTERS: dict[str, DatasetFormatAdapter] = {}
_EXTENSION_FORMATS: dict[str, str] = {}
_FORMAT_ALIASES = {
    "ndjson": "jsonl",
    "pq": "parquet",
    "ipc": "arrow",
}


def _select_columns(
    record: Mapping[str, Any], columns: Sequence[str] | None
) -> dict[str, Any]:
    if columns is None:
        return dict(record)
    missing = [column for column in columns if column not in record]
    if missing:
        raise DatasetFormatError(f"Dataset is missing requested columns: {missing}")
    return {column: record[column] for column in columns}


class CsvDatasetAdapter:
    format_name = "csv"
    extensions = (".csv",)

    def inspect(self, path: Path, *, options: Mapping[str, Any] | None = None) -> DatasetFileInfo:
        opts = dict(options or {})
        encoding = str(opts.get("encoding", "utf-8-sig"))
        delimiter = str(opts.get("delimiter", ","))
        with path.open("r", encoding=encoding, newline="") as handle:
            reader = csv.DictReader(handle, delimiter=delimiter)
            columns = tuple(reader.fieldnames or ())
            if not columns:
                raise DatasetFormatError(f"CSV dataset has no header: {path.name}")
            row_count = sum(1 for _ in reader)
        return DatasetFileInfo(self.format_name, columns, row_count)

    def iter_records(
        self,
        path: Path,
        *,
        columns: Sequence[str] | None = None,
        options: Mapping[str, Any] | None = None,
    ) -> Iterator[dict[str, Any]]:
        opts = dict(options or {})
        encoding = str(opts.get("encoding", "utf-8-sig"))
        delimiter = str(opts.get("delimiter", ","))
        with path.open("r", encoding=encoding, newline="") as handle:
            reader = csv.DictReader(handle, delimiter=delimiter)
            available = tuple(reader.fieldnames or ())
            if not available:
                raise DatasetFormatError(f"CSV dataset has no header: {path.name}")
            selected = tuple(columns) if columns is not None else available
            missing = [column for column in selected if column not in available]
            if missing:
                raise DatasetFormatError(f"CSV dataset is missing requested columns: {missing}")
            for row_number, row in enumerate(reader, start=2):
                if None in row:
                    raise DatasetFormatError(
                        f"CSV row {row_number} has more fields than its header"
                    )
                yield {column: row.get(column) for column in selected}


class JsonLinesDatasetAdapter:
    format_name = "jsonl"
    extensions = (".jsonl", ".ndjson")

    def iter_records(
        self,
        path: Path,
        *,
        columns: Sequence[str] | None = None,
        options: Mapping[str, Any] | None = None,
    ) -> Iterator[dict[str, Any]]:
        encoding = str(dict(options or {}).get("encoding", "utf-8-sig"))
        with path.open("r", encoding=encoding) as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise DatasetFormatError(
                        f"Invalid JSON Lines record at line {line_number}: {exc.msg}"
                    ) from exc
                if not isinstance(record, Mapping):
                    raise DatasetFormatError(
                        f"JSON Lines record at line {line_number} must be an object"
                    )
                try:
                    yield _select_columns(record, columns)
                except DatasetFormatError as exc:
                    raise DatasetFormatError(
                        f"Invalid JSON Lines record at line {line_number}: {exc}"
                    ) from exc

    def inspect(self, path: Path, *, options: Mapping[str, Any] | None = None) -> DatasetFileInfo:
        columns: list[str] = []
        row_count = 0
        for record in self.iter_records(path, options=options):
            row_count += 1
            if not columns:
                columns = list(record)
        if row_count == 0:
            raise DatasetFormatError(f"JSON Lines dataset is empty: {path.name}")
        return DatasetFileInfo(self.format_name, tuple(columns), row_count)


class SQLiteDatasetAdapter:
    """Read-only, batched adapter for a table or view in a SQLite database."""

    format_name = "sqlite"
    extensions = (".sqlite", ".sqlite3", ".db")

    @staticmethod
    def _quote_identifier(value: str) -> str:
        return '"' + str(value).replace('"', '""') + '"'

    @staticmethod
    def _connect(path: Path) -> Any:
        uri = path.resolve().as_uri() + "?mode=ro"
        return sqlite3.connect(uri, uri=True)

    def _table(self, connection: Any, options: Mapping[str, Any] | None) -> str:
        opts = dict(options or {})
        requested = opts.get("table")
        available = [
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%' "
                "ORDER BY name"
            )
        ]
        if requested is None:
            if len(available) != 1:
                raise DatasetFormatError(
                    "SQLite source must specify format_options={'table': '...'} "
                    f"when it contains {len(available)} tables/views."
                )
            return str(available[0])
        table = str(requested)
        if table not in available:
            raise DatasetFormatError(
                f"SQLite table/view {table!r} does not exist. Available: {available}"
            )
        return table

    def inspect(
        self, path: Path, *, options: Mapping[str, Any] | None = None
    ) -> DatasetFileInfo:
        try:
            with self._connect(path) as connection:
                table = self._table(connection, options)
                quoted = self._quote_identifier(table)
                columns = tuple(
                    row[1]
                    for row in connection.execute(f"PRAGMA table_info({quoted})")
                )
                if not columns:
                    raise DatasetFormatError(
                        f"SQLite table/view {table!r} has no inspectable columns."
                    )
                row_count = int(
                    connection.execute(f"SELECT COUNT(*) FROM {quoted}").fetchone()[0]
                )
        except sqlite3.Error as exc:
            raise DatasetFormatError(f"Could not inspect SQLite source: {exc}") from exc
        return DatasetFileInfo(self.format_name, columns, row_count)

    def iter_records(
        self,
        path: Path,
        *,
        columns: Sequence[str] | None = None,
        options: Mapping[str, Any] | None = None,
    ) -> Iterator[dict[str, Any]]:
        opts = dict(options or {})
        batch_size = int(opts.get("batch_size", 8192))
        if batch_size < 1 or batch_size > 1_000_000:
            raise ValueError("SQLite batch_size must be between 1 and 1,000,000")
        try:
            with self._connect(path) as connection:
                table = self._table(connection, opts)
                quoted_table = self._quote_identifier(table)
                available = tuple(
                    row[1]
                    for row in connection.execute(f"PRAGMA table_info({quoted_table})")
                )
                selected = tuple(columns) if columns is not None else available
                missing = [column for column in selected if column not in available]
                if missing:
                    raise DatasetFormatError(
                        f"SQLite table {table!r} is missing requested columns: {missing}"
                    )
                if not selected:
                    raise DatasetFormatError("SQLite source has no selected columns.")
                projection = ", ".join(self._quote_identifier(item) for item in selected)
                cursor = connection.execute(
                    f"SELECT {projection} FROM {quoted_table}"
                )
                while True:
                    rows = cursor.fetchmany(batch_size)
                    if not rows:
                        break
                    for row in rows:
                        yield dict(zip(selected, row))
        except sqlite3.Error as exc:
            raise DatasetFormatError(f"Could not stream SQLite source: {exc}") from exc


class HDF5DatasetAdapter:
    """Batched adapter for columnar HDF5 groups with a shared first dimension."""

    format_name = "hdf5"
    extensions = (".h5", ".hdf5")

    @staticmethod
    def _module() -> Any:
        try:
            import h5py
        except ImportError as exc:
            raise ImportError(
                "HDF5 dataset support requires the optional dependency: "
                "pip install tradeguard-toolkit[hdf5]"
            ) from exc
        return h5py

    @staticmethod
    def _group_name(options: Mapping[str, Any] | None) -> str:
        value = str(dict(options or {}).get("group", "/"))
        if not value.startswith("/"):
            value = "/" + value
        return value

    @classmethod
    def _describe_group(
        cls, handle: Any, options: Mapping[str, Any] | None
    ) -> tuple[Any, tuple[str, ...], int]:
        h5py = cls._module()
        group_name = cls._group_name(options)
        if group_name not in handle:
            raise DatasetFormatError(f"HDF5 group {group_name!r} does not exist.")
        group = handle[group_name]
        if not isinstance(group, h5py.Group):
            raise DatasetFormatError(f"HDF5 path {group_name!r} is not a group.")
        datasets = {
            name: item
            for name, item in group.items()
            if isinstance(item, h5py.Dataset)
        }
        if not datasets:
            raise DatasetFormatError(
                f"HDF5 group {group_name!r} has no direct column datasets."
            )
        row_counts = set()
        for name, dataset in datasets.items():
            if dataset.ndim < 1:
                raise DatasetFormatError(
                    f"HDF5 column {name!r} is scalar; a row dimension is required."
                )
            row_counts.add(int(dataset.shape[0]))
        if len(row_counts) != 1:
            raise DatasetFormatError(
                f"HDF5 columns in group {group_name!r} have different row counts: "
                f"{sorted(row_counts)}"
            )
        return group, tuple(datasets), row_counts.pop()

    @staticmethod
    def _python_value(value: Any) -> Any:
        if isinstance(value, bytes):
            try:
                return value.decode("utf-8")
            except UnicodeDecodeError:
                return value
        if hasattr(value, "tolist"):
            return HDF5DatasetAdapter._python_value(value.tolist())
        if hasattr(value, "item"):
            try:
                return HDF5DatasetAdapter._python_value(value.item())
            except (ValueError, TypeError):
                pass
        if isinstance(value, list):
            return [HDF5DatasetAdapter._python_value(item) for item in value]
        if isinstance(value, tuple):
            return [HDF5DatasetAdapter._python_value(item) for item in value]
        return value

    def inspect(
        self, path: Path, *, options: Mapping[str, Any] | None = None
    ) -> DatasetFileInfo:
        h5py = self._module()
        try:
            with h5py.File(path, "r") as handle:
                _, columns, row_count = self._describe_group(handle, options)
        except OSError as exc:
            raise DatasetFormatError(f"Could not inspect HDF5 source: {exc}") from exc
        return DatasetFileInfo(self.format_name, columns, row_count)

    def iter_records(
        self,
        path: Path,
        *,
        columns: Sequence[str] | None = None,
        options: Mapping[str, Any] | None = None,
    ) -> Iterator[dict[str, Any]]:
        h5py = self._module()
        opts = dict(options or {})
        batch_size = int(opts.get("batch_size", 8192))
        if batch_size < 1 or batch_size > 1_000_000:
            raise ValueError("HDF5 batch_size must be between 1 and 1,000,000")
        try:
            with h5py.File(path, "r") as handle:
                group, available, row_count = self._describe_group(handle, opts)
                selected = tuple(columns) if columns is not None else available
                missing = [column for column in selected if column not in available]
                if missing:
                    raise DatasetFormatError(
                        f"HDF5 group is missing requested columns: {missing}"
                    )
                if not selected:
                    raise DatasetFormatError("HDF5 source has no selected columns.")
                for start in range(0, row_count, batch_size):
                    stop = min(start + batch_size, row_count)
                    batch_columns = {
                        name: group[name][start:stop]
                        for name in selected
                    }
                    for row_index in range(stop - start):
                        yield {
                            name: self._python_value(values[row_index])
                            for name, values in batch_columns.items()
                        }
        except OSError as exc:
            raise DatasetFormatError(f"Could not stream HDF5 source: {exc}") from exc


class PyArrowDatasetAdapter:
    """Parquet, Feather and Arrow IPC adapter with bounded record-batch reads."""

    def __init__(self, format_name: str, extensions: Sequence[str]) -> None:
        self.format_name = format_name
        self.extensions = tuple(extensions)

    @staticmethod
    def _modules() -> tuple[Any, Any, Any, Any]:
        try:
            import pyarrow as pa
            import pyarrow.feather as feather
            import pyarrow.ipc as ipc
            import pyarrow.parquet as parquet
        except ImportError as exc:
            raise ImportError(
                "Parquet/Feather/Arrow dataset support requires the optional dependency: "
                "pip install tradeguard-toolkit[arrow]"
            ) from exc
        return pa, feather, ipc, parquet

    @staticmethod
    def _batch_size(options: Mapping[str, Any] | None) -> int:
        value = int(dict(options or {}).get("batch_size", 8192))
        if value < 1 or value > 1_000_000:
            raise ValueError("Arrow batch_size must be between 1 and 1,000,000")
        return value

    def inspect(self, path: Path, *, options: Mapping[str, Any] | None = None) -> DatasetFileInfo:
        pa, feather, ipc, parquet = self._modules()
        if self.format_name == "parquet":
            reader = parquet.ParquetFile(path)
            metadata = reader.metadata
            return DatasetFileInfo(
                self.format_name,
                tuple(reader.schema_arrow.names),
                int(metadata.num_rows),
            )

        columns: tuple[str, ...] = ()
        rows = 0
        if self.format_name == "feather":
            try:
                with pa.memory_map(str(path), "r") as source:
                    reader = ipc.open_file(source)
                    columns = tuple(reader.schema.names)
                    for index in range(reader.num_record_batches):
                        rows += int(reader.get_batch(index).num_rows)
            except (pa.ArrowInvalid, pa.ArrowIOError):
                table = feather.read_table(path)
                columns = tuple(table.column_names)
                rows = int(table.num_rows)
        else:
            with pa.memory_map(str(path), "r") as source:
                try:
                    reader = ipc.open_file(source)
                    columns = tuple(reader.schema.names)
                    for index in range(reader.num_record_batches):
                        rows += int(reader.get_batch(index).num_rows)
                except (pa.ArrowInvalid, pa.ArrowIOError):
                    source.seek(0)
                    reader = ipc.open_stream(source)
                    columns = tuple(reader.schema.names)
                    rows = sum(int(batch.num_rows) for batch in reader)
        return DatasetFileInfo(self.format_name, columns, rows)

    def iter_records(
        self,
        path: Path,
        *,
        columns: Sequence[str] | None = None,
        options: Mapping[str, Any] | None = None,
    ) -> Iterator[dict[str, Any]]:
        pa, feather, ipc, parquet = self._modules()
        batch_size = self._batch_size(options)
        selected = list(columns) if columns is not None else None

        if self.format_name == "parquet":
            reader = parquet.ParquetFile(path)
            for batch in reader.iter_batches(batch_size=batch_size, columns=selected):
                yield from batch.to_pylist()
            return

        if self.format_name == "feather":
            try:
                with pa.memory_map(str(path), "r") as source:
                    reader = ipc.open_file(source)
                    if selected is not None:
                        missing = [name for name in selected if name not in reader.schema.names]
                        if missing:
                            raise DatasetFormatError(f"Feather file is missing columns: {missing}")
                    for index in range(reader.num_record_batches):
                        batch = reader.get_batch(index)
                        if selected is not None:
                            batch = batch.select(selected)
                        yield from batch.to_pylist()
                return
            except (pa.ArrowInvalid, pa.ArrowIOError):
                table = feather.read_table(path, columns=selected)
                for batch in table.to_batches(max_chunksize=batch_size):
                    yield from batch.to_pylist()
                return

        with pa.memory_map(str(path), "r") as source:
            try:
                reader = ipc.open_file(source)
                if selected is not None:
                    missing = [name for name in selected if name not in reader.schema.names]
                    if missing:
                        raise DatasetFormatError(f"Arrow IPC file is missing columns: {missing}")
                for index in range(reader.num_record_batches):
                    batch = reader.get_batch(index)
                    if selected is not None:
                        batch = batch.select(selected)
                    yield from batch.to_pylist()
            except (pa.ArrowInvalid, pa.ArrowIOError):
                source.seek(0)
                reader = ipc.open_stream(source)
                if selected is not None:
                    missing = [name for name in selected if name not in reader.schema.names]
                    if missing:
                        raise DatasetFormatError(f"Arrow stream is missing columns: {missing}")
                for batch in reader:
                    if selected is not None:
                        batch = batch.select(selected)
                    yield from batch.to_pylist()


def register_dataset_format_adapter(
    adapter: DatasetFormatAdapter,
    *,
    replace: bool = False,
) -> None:
    """Register an adapter for a format name and its file extensions."""
    name = str(adapter.format_name).strip().lower()
    if not name or not callable(getattr(adapter, "inspect", None)) or not callable(
        getattr(adapter, "iter_records", None)
    ):
        raise TypeError("A dataset adapter must define format_name, inspect and iter_records")
    if name in _ADAPTERS and not replace:
        raise ValueError(f"A dataset adapter is already registered for format {name!r}")
    extensions = tuple(str(ext).lower() for ext in getattr(adapter, "extensions", ()))
    if not extensions or any(not ext.startswith(".") for ext in extensions):
        raise ValueError("A dataset adapter must declare one or more dot-prefixed extensions")
    if not replace:
        conflicts = {
            extension: _EXTENSION_FORMATS[extension]
            for extension in extensions
            if extension in _EXTENSION_FORMATS and _EXTENSION_FORMATS[extension] != name
        }
        if conflicts:
            raise ValueError(f"Dataset extensions are already registered: {conflicts}")
    _ADAPTERS[name] = adapter
    for extension in extensions:
        _EXTENSION_FORMATS[extension] = name


def normalize_dataset_format(format_name: str | None, path: str | Path | None = None) -> str:
    raw = format_name
    if raw is None and path is not None:
        suffix = Path(path).suffix.lower()
        raw = _EXTENSION_FORMATS.get(suffix, suffix)
    value = str(raw or "unknown").strip().lower()
    if value.startswith("."):
        value = value[1:]
    return _FORMAT_ALIASES.get(value, value)


def get_dataset_format_adapter(format_name: str | None = None, path: str | Path | None = None) -> DatasetFormatAdapter:
    if format_name is None and path is not None:
        suffix = Path(path).suffix.lower()
        name = _EXTENSION_FORMATS.get(suffix, suffix.lstrip(".") or "unknown")
        name = _FORMAT_ALIASES.get(name, name)
    else:
        name = normalize_dataset_format(format_name, path)
    if name not in _ADAPTERS:
        raise DatasetFormatError(
            f"Unsupported dataset format {name!r}. Built-in formats: {', '.join(sorted(_ADAPTERS))}."
        )
    return _ADAPTERS[name]


def inspect_dataset_file(
    path: str | Path,
    *,
    format_name: str | None = None,
    options: Mapping[str, Any] | None = None,
) -> DatasetFileInfo:
    source = Path(path)
    adapter = get_dataset_format_adapter(format_name, source)
    return adapter.inspect(source, options=options)


def iter_dataset_records(
    path: str | Path,
    *,
    format_name: str | None = None,
    columns: Sequence[str] | None = None,
    options: Mapping[str, Any] | None = None,
) -> Iterator[dict[str, Any]]:
    source = Path(path)
    adapter = get_dataset_format_adapter(format_name, source)
    yield from adapter.iter_records(source, columns=columns, options=options)


def available_dataset_formats() -> tuple[str, ...]:
    """Return currently registered source formats."""
    return tuple(sorted(_ADAPTERS))


def registered_dataset_extensions() -> tuple[str, ...]:
    """Return all registered file suffixes, including custom adapter extensions."""
    return tuple(sorted(_EXTENSION_FORMATS))


register_dataset_format_adapter(CsvDatasetAdapter())
register_dataset_format_adapter(JsonLinesDatasetAdapter())
for _format_name, _extensions in (
    ("parquet", (".parquet", ".pq")),
    ("feather", (".feather",)),
    ("arrow", (".arrow", ".ipc")),
):
    register_dataset_format_adapter(PyArrowDatasetAdapter(_format_name, _extensions))
register_dataset_format_adapter(SQLiteDatasetAdapter())
register_dataset_format_adapter(HDF5DatasetAdapter())
