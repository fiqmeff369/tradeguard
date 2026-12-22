import importlib.util
import json
from pathlib import Path

import pytest

from tradeguard.dataset_formats import (
    DatasetFormatError,
    available_dataset_formats,
    inspect_dataset_file,
    iter_dataset_records,
    register_dataset_format_adapter,
)
from tradeguard.project_audit import run_quick_audit, scan_project
from tradeguard.training import TrainingProvenanceError, TrainingRun, audit_training_manifest


def _project(root: Path) -> None:
    (root / ".git").mkdir(exist_ok=True)
    (root / ".git" / "HEAD").write_text("b" * 40, encoding="utf-8")
    (root / "train.py").write_text("# source entrypoint\n", encoding="utf-8")
    (root / "pyproject.toml").write_text("[project]\nname='format-fixture'\n", encoding="utf-8")
    (root / "artifacts").mkdir(exist_ok=True)
    (root / "artifacts" / "model.bin").write_bytes(b"test-model")


def _jsonl(path: Path) -> None:
    rows = [
        {"sample_id": "row-1", "split": "train", "feature": 1.5},
        {"sample_id": "row-2", "split": "train", "feature": 2.5},
        {"sample_id": "row-3", "split": "validation", "feature": 3.5},
    ]
    path.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n",
        encoding="utf-8",
    )


def _record_source_partitions(root: Path, source_name: str, format_name: str | None = None) -> Path:
    source = root / source_name
    with TrainingRun(
        root,
        run_id=f"format-{source.suffix.lstrip('.')}",
        framework="custom",
        training_entrypoint="train.py",
    ) as run:
        dataset_id = run.register_dataset(source_name, format=format_name)
        result = run.record_partitions_from_source(
            dataset_id,
            split_column="split",
            row_id_column="sample_id",
            split_values={"train": "train", "validation": "validation"},
        )
        assert result["train"]["row_count"] == 2
        assert result["validation"]["row_count"] == 1
        run.record_fit_operation(
            "model.fit",
            dataset_id=dataset_id,
            row_ids=["row-1", "row-2"],
            expected_split="train",
            stage="model_training",
        )
        run.record_feature_schema(["feature"], dtypes={"feature": "float32"})
        run.record_model_artifact("artifacts/model.bin")
    return root / "artifacts" / "tradeguard_training_manifest.json"


def test_builtin_registry_contains_standard_formats():
    formats = available_dataset_formats()
    assert {"csv", "jsonl", "sqlite", "parquet", "feather", "arrow", "hdf5"}.issubset(set(formats))


def test_jsonl_inspection_and_column_projection(tmp_path):
    source = tmp_path / "rows.jsonl"
    _jsonl(source)
    info = inspect_dataset_file(source)
    assert info.format == "jsonl"
    assert info.columns == ("sample_id", "split", "feature")
    assert info.row_count == 3
    rows = list(iter_dataset_records(source, columns=["sample_id", "split"]))
    assert rows == [
        {"sample_id": "row-1", "split": "train"},
        {"sample_id": "row-2", "split": "train"},
        {"sample_id": "row-3", "split": "validation"},
    ]


def test_jsonl_rejects_non_object_and_invalid_records(tmp_path):
    source = tmp_path / "bad.jsonl"
    source.write_text('{"sample_id":"x"}\n[1,2,3]\n', encoding="utf-8")
    with pytest.raises(DatasetFormatError, match="must be an object"):
        list(iter_dataset_records(source))
    source.write_text('{"sample_id":"x"}\n{bad json}\n', encoding="utf-8")
    with pytest.raises(DatasetFormatError, match="line 2"):
        inspect_dataset_file(source)


def test_jsonl_source_split_manifest_can_be_reaudited(tmp_path):
    _project(tmp_path)
    _jsonl(tmp_path / "rows.jsonl")
    manifest = _record_source_partitions(tmp_path, "rows.jsonl")
    report = audit_training_manifest(tmp_path, manifest_json=manifest.relative_to(tmp_path).as_posix())
    assert report["checks"]["dataset_rows.jsonl_source_split_identity"] == "PASS"
    assert report["checks"]["dataset_rows.jsonl_sha256"] == "PASS"


def test_jsonl_audit_detects_changed_sample_identity(tmp_path):
    _project(tmp_path)
    _jsonl(tmp_path / "rows.jsonl")
    _record_source_partitions(tmp_path, "rows.jsonl")
    changed = [
        {"sample_id": "substituted", "split": "train", "feature": 1.5},
        {"sample_id": "row-2", "split": "train", "feature": 2.5},
        {"sample_id": "row-3", "split": "validation", "feature": 3.5},
    ]
    (tmp_path / "rows.jsonl").write_text(
        "\n".join(json.dumps(row) for row in changed) + "\n",
        encoding="utf-8",
    )
    report = audit_training_manifest(tmp_path)
    assert report["status"] == "FAIL"
    assert report["checks"]["dataset_rows.jsonl_source_split_identity"] == "FAIL"


@pytest.mark.skipif(importlib.util.find_spec("pyarrow") is None, reason="pyarrow optional extra is not installed")
@pytest.mark.parametrize("format_name", ["parquet", "feather", "arrow", "arrow_stream"])
def test_pyarrow_formats_are_streamed_and_audited(tmp_path, format_name):
    import pyarrow as pa
    import pyarrow.feather as feather
    import pyarrow.ipc as ipc
    import pyarrow.parquet as parquet

    _project(tmp_path)
    table = pa.table({
        "sample_id": ["row-1", "row-2", "row-3"],
        "split": ["train", "train", "validation"],
        "feature": [1.5, 2.5, 3.5],
    })
    path = tmp_path / {
        "parquet": "rows.parquet",
        "feather": "rows.feather",
        "arrow": "rows.arrow",
        "arrow_stream": "rows-stream.arrow",
    }[format_name]
    if format_name == "parquet":
        parquet.write_table(table, path, row_group_size=2)
    elif format_name == "feather":
        feather.write_feather(table, path, version=2)
    elif format_name == "arrow":
        with pa.OSFile(str(path), "wb") as sink:
            with ipc.new_file(sink, table.schema) as writer:
                writer.write_table(table, max_chunksize=2)
    else:
        with pa.OSFile(str(path), "wb") as sink:
            with ipc.new_stream(sink, table.schema) as writer:
                writer.write_table(table, max_chunksize=2)

    info = inspect_dataset_file(path)
    assert info.row_count == 3
    assert info.columns == ("sample_id", "split", "feature")
    projected = list(iter_dataset_records(path, columns=["sample_id", "split"]))
    assert len(projected) == 3
    manifest = _record_source_partitions(tmp_path, path.name)
    report = audit_training_manifest(
        tmp_path,
        manifest_json=manifest.relative_to(tmp_path).as_posix(),
    )
    assert report["checks"][f"dataset_{path.name}_source_split_identity"] == "PASS"
    assert report["checks"][f"dataset_{path.name}_sha256"] == "PASS"

    quick_audit = run_quick_audit(tmp_path)
    inspection = next(
        result for result in quick_audit["results"]
        if result["file"] == path.name
        and result["check"] == "Dataset source-format inspection"
    )
    assert inspection["status"] == "PASS"
    assert inspection["details"]["row_count"] == 3


def test_register_dataset_validates_declared_parsed_metadata(tmp_path):
    source = tmp_path / "rows.jsonl"
    _jsonl(source)
    with TrainingRun(tmp_path) as run:
        with pytest.raises(TrainingProvenanceError, match="differs from inspected"):
            run.register_dataset("rows.jsonl", row_count=999)


def test_custom_dataset_format_adapter_can_be_registered(tmp_path):
    class InMemoryTestAdapter:
        format_name = "tradeguard-test-format"
        extensions = (".tgdata",)

        def inspect(self, path, *, options=None):
            from tradeguard.dataset_formats import DatasetFileInfo
            rows = json.loads(path.read_text(encoding="utf-8"))
            return DatasetFileInfo(self.format_name, ("sample_id", "split"), len(rows))

        def iter_records(self, path, *, columns=None, options=None):
            for row in json.loads(path.read_text(encoding="utf-8")):
                yield {key: row[key] for key in (columns or row.keys())}

    register_dataset_format_adapter(InMemoryTestAdapter())
    source = tmp_path / "rows.tgdata"
    source.write_text(
        json.dumps([
            {"sample_id": "one", "split": "train"},
            {"sample_id": "two", "split": "validation"},
        ]),
        encoding="utf-8",
    )
    assert inspect_dataset_file(source).format == "tradeguard-test-format"
    assert len(list(iter_dataset_records(source))) == 2
    with TrainingRun(tmp_path) as run:
        dataset_id = run.register_dataset("rows.tgdata")
        assert run.datasets[dataset_id]["format"] == "tradeguard-test-format"
        assert run.datasets[dataset_id]["format_adapter_status"] == "INSPECTED"

    discovered = scan_project(tmp_path)
    item = next(entry for entry in discovered["files"] if entry["relative_path"] == "rows.tgdata")
    assert item["kind"] == "tradeguard-test-format dataset"
    report = run_quick_audit(tmp_path)
    result = next(
        entry for entry in report["results"]
        if entry["file"] == "rows.tgdata"
        and entry["check"] == "Dataset source-format inspection"
    )
    assert result["status"] == "PASS"


def test_quick_audit_discovers_and_inspects_jsonl_dataset(tmp_path):
    (tmp_path / "rows.jsonl").write_text(
        '{"sample_id":"a","split":"train"}\n'
        '{"sample_id":"b","split":"validation"}\n',
        encoding="utf-8",
    )
    discovered = scan_project(tmp_path)
    item = next(entry for entry in discovered["files"] if entry["relative_path"] == "rows.jsonl")
    assert item["kind"] == "JSON Lines dataset"

    report = run_quick_audit(tmp_path)
    result = next(
        entry for entry in report["results"]
        if entry["file"] == "rows.jsonl"
        and entry["check"] == "Dataset source-format inspection"
    )
    assert result["status"] == "PASS"
    assert result["details"]["format"] == "jsonl"
    assert result["details"]["row_count"] == 2


def _sqlite_rows(path: Path, *, extra_table: bool = False) -> None:
    import sqlite3

    with sqlite3.connect(path) as connection:
        connection.execute(
            "CREATE TABLE training_rows "
            "(sample_id TEXT NOT NULL, split TEXT NOT NULL, feature REAL NOT NULL)"
        )
        connection.executemany(
            "INSERT INTO training_rows VALUES (?, ?, ?)",
            [
                ("row-1", "train", 1.5),
                ("row-2", "train", 2.5),
                ("row-3", "validation", 3.5),
            ],
        )
        if extra_table:
            connection.execute("CREATE TABLE metadata (key TEXT, value TEXT)")
            connection.execute("INSERT INTO metadata VALUES ('source', 'fixture')")


def test_sqlite_format_adapter_inspects_and_streams_table(tmp_path):
    import sqlite3

    source = tmp_path / "training.sqlite"
    _sqlite_rows(source)
    info = inspect_dataset_file(source)
    assert info.format == "sqlite"
    assert info.columns == ("sample_id", "split", "feature")
    assert info.row_count == 3
    rows = list(
        iter_dataset_records(
            source,
            columns=["sample_id", "split"],
            options={"batch_size": 2},
        )
    )
    assert rows == [
        {"sample_id": "row-1", "split": "train"},
        {"sample_id": "row-2", "split": "train"},
        {"sample_id": "row-3", "split": "validation"},
    ]
    # The adapter must open SQLite read-only.
    with pytest.raises(sqlite3.OperationalError):
        with sqlite3.connect(f"file:{source}?mode=ro", uri=True) as connection:
            connection.execute("INSERT INTO training_rows VALUES ('x', 'train', 4.0)")


def test_sqlite_requires_table_selection_when_database_is_ambiguous(tmp_path):
    from tradeguard.dataset_formats import DatasetFormatError

    source = tmp_path / "multiple.db"
    _sqlite_rows(source, extra_table=True)
    with pytest.raises(DatasetFormatError, match="must specify format_options"):
        inspect_dataset_file(source)
    info = inspect_dataset_file(source, options={"table": "training_rows"})
    assert info.row_count == 3
    assert info.columns == ("sample_id", "split", "feature")


def test_sqlite_source_split_manifest_can_be_reaudited_and_discovered(tmp_path):
    _project(tmp_path)
    _sqlite_rows(tmp_path / "training.sqlite")
    with TrainingRun(
        tmp_path,
        run_id="sqlite-source-run",
        framework="custom",
        training_entrypoint="train.py",
    ) as run:
        dataset_id = run.register_dataset(
            "training.sqlite",
            format_options={"table": "training_rows", "batch_size": 2},
        )
        run.record_partitions_from_source(
            dataset_id,
            split_column="split",
            row_id_column="sample_id",
            split_values={"train": "train", "validation": "validation"},
        )
        run.record_model_artifact("artifacts/model.bin")
    manifest = tmp_path / "artifacts" / "tradeguard_training_manifest.json"
    report = audit_training_manifest(tmp_path, manifest_json=manifest.relative_to(tmp_path).as_posix())
    assert report["checks"]["dataset_training.sqlite_source_split_identity"] == "PASS"

    discovered = scan_project(tmp_path)
    item = next(entry for entry in discovered["files"] if entry["relative_path"] == "training.sqlite")
    assert item["kind"] == "sqlite dataset"
    quick_audit = run_quick_audit(tmp_path)
    result = next(
        entry for entry in quick_audit["results"]
        if entry["file"] == "training.sqlite"
        and entry["check"] == "Dataset source-format inspection"
    )
    # Quick Audit uses default adapter options; a single-table DB is required for this check.
    assert result["status"] == "PASS"


def test_quick_audit_uses_explicit_sqlite_table_options(tmp_path):
    _sqlite_rows(tmp_path / "multiple.db", extra_table=True)
    (tmp_path / "tradeguard_audit.json").write_text(
        json.dumps({
            "dataset_format_options": {
                "multiple.db": {"table": "training_rows", "batch_size": 2}
            }
        }),
        encoding="utf-8",
    )
    report = run_quick_audit(tmp_path)
    result = next(
        entry for entry in report["results"]
        if entry["file"] == "multiple.db"
        and entry["check"] == "Dataset source-format inspection"
    )
    assert result["status"] == "PASS"
    assert result["details"]["row_count"] == 3


def test_quick_audit_rejects_non_object_dataset_format_options(tmp_path):
    _sqlite_rows(tmp_path / "training.sqlite")
    (tmp_path / "tradeguard_audit.json").write_text(
        json.dumps({"dataset_format_options": {"training.sqlite": "not-an-object"}}),
        encoding="utf-8",
    )
    report = run_quick_audit(tmp_path)
    result = next(
        entry for entry in report["results"]
        if entry["file"] == "training.sqlite"
        and entry["check"] == "Dataset source-format inspection"
    )
    assert result["status"] == "FAIL"
    assert "must be a JSON object" in result["details"]["error"]


@pytest.mark.skipif(importlib.util.find_spec("h5py") is None, reason="h5py optional extra is not installed")
def test_hdf5_format_adapter_streams_grouped_columns_and_reaudits(tmp_path):
    import h5py
    import numpy as np

    _project(tmp_path)
    source = tmp_path / "rows.h5"
    with h5py.File(source, "w") as handle:
        group = handle.create_group("training")
        group.create_dataset("sample_id", data=np.asarray([b"row-1", b"row-2", b"row-3"]))
        group.create_dataset("split", data=np.asarray([b"train", b"train", b"validation"]))
        group.create_dataset("feature", data=np.asarray([1.5, 2.5, 3.5], dtype=np.float32))

    info = inspect_dataset_file(source, options={"group": "/training"})
    assert info.format == "hdf5"
    assert set(info.columns) == {"sample_id", "split", "feature"}
    assert info.row_count == 3
    rows = list(
        iter_dataset_records(
            source,
            columns=["sample_id", "split"],
            options={"group": "training", "batch_size": 2},
        )
    )
    assert rows == [
        {"sample_id": "row-1", "split": "train"},
        {"sample_id": "row-2", "split": "train"},
        {"sample_id": "row-3", "split": "validation"},
    ]

    with TrainingRun(
        tmp_path,
        run_id="hdf5-source-run",
        framework="custom",
        training_entrypoint="train.py",
    ) as run:
        dataset_id = run.register_dataset(
            "rows.h5",
            format_options={"group": "/training", "batch_size": 2},
        )
        run.record_partitions_from_source(
            dataset_id,
            split_column="split",
            row_id_column="sample_id",
            split_values={"train": "train", "validation": "validation"},
        )
        run.record_model_artifact("artifacts/model.bin")
    report = audit_training_manifest(tmp_path)
    assert report["checks"]["dataset_rows.h5_source_split_identity"] == "PASS"

    (tmp_path / "tradeguard_audit.json").write_text(
        json.dumps({
            "dataset_format_options": {
                "rows.h5": {"group": "/training", "batch_size": 2}
            }
        }),
        encoding="utf-8",
    )
    quick_report = run_quick_audit(tmp_path)
    source_result = next(
        item for item in quick_report["results"]
        if item["file"] == "rows.h5"
        and item["check"] == "Dataset source-format inspection"
    )
    assert source_result["status"] == "PASS"
    assert source_result["details"]["row_count"] == 3

