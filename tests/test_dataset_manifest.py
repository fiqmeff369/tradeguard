import json
from pathlib import Path

import pandas as pd
import pytest

from tradeguard.dataset_manifest import audit_dataset_manifest, export_dataset_manifest
from tradeguard.row_level_audit import audit_row_level_temporal_splits


def _frame():
    return pd.DataFrame({
        "sample_id": ["tr-1", "tr-2", "va-1", "va-2", "te-1", "te-2"],
        "decision_time": [
            "2026-01-01T00:00:00Z", "2026-01-01T00:01:00Z",
            "2026-01-01T00:04:00Z", "2026-01-01T00:05:00Z",
            "2026-01-01T00:08:00Z", "2026-01-01T00:09:00Z",
        ],
        "split": ["train", "train", "val", "val", "test", "test"],
        "label_end": [
            "2026-01-01T00:00:30Z", "2026-01-01T00:01:30Z",
            "2026-01-01T00:04:30Z", "2026-01-01T00:05:30Z",
            "2026-01-01T00:08:30Z", "2026-01-01T00:09:30Z",
        ],
        "horizon_m": [0.5] * 6,
        "close": [100, 101, 102, 103, 104, 105],
    })


def _row_config():
    return {
        "dataset_csv": "data/training_rows.csv",
        "timestamp_column": "decision_time",
        "split_column": "split",
        "split_values": {"train": "train", "validation": "val", "test": "test"},
        "row_id_column": "sample_id",
        "label_end_time_column": "label_end",
        "label_horizon_minutes_column": "horizon_m",
        "purge_minutes": 1,
        "embargo_minutes": 1,
        "embargo_after_splits": ["train", "validation"],
    }


def _export_and_audit(tmp_path: Path):
    dataset = tmp_path / "data" / "training_rows.csv"
    dataset.parent.mkdir(parents=True)
    _frame().to_csv(dataset, index=False)
    config = _row_config()
    export = export_dataset_manifest(
        tmp_path,
        dataset_csv=config["dataset_csv"],
        manifest_json="artifacts/training_manifest.json",
        timestamp_column=config["timestamp_column"],
        split_column=config["split_column"],
        split_values=config["split_values"],
        row_id_column=config["row_id_column"],
        pipeline_run_id="deepfusion-run-2026-12-22-001",
        training_entrypoint="train.py",
        model_artifacts=["artifacts/model.onnx"],
        chunksize=2,
    )
    row_audit = audit_row_level_temporal_splits(
        tmp_path, {"row_level_temporal_audit": config}, chunksize=2, include_file_hash=True
    )
    manifest_audit = audit_dataset_manifest(
        tmp_path,
        row_audit=row_audit,
        row_config=config,
        manifest_config={"manifest_json": "artifacts/training_manifest.json"},
    )
    return dataset, config, export, row_audit, manifest_audit


def test_exported_manifest_binds_exact_dataset_hash_counts_and_row_ids(tmp_path: Path):
    _, _, export, row_audit, manifest_audit = _export_and_audit(tmp_path)

    assert export["status"] == "PASS"
    assert row_audit["status"] == "PASS"
    assert manifest_audit["status"] == "PASS"
    assert manifest_audit["checks"]["dataset_sha256"] == "PASS"
    assert manifest_audit["checks"]["split_row_counts"] == "PASS"
    assert manifest_audit["checks"]["row_identity_digests"] == "PASS"
    assert manifest_audit["pipeline_run_id"] == "deepfusion-run-2026-12-22-001"


def test_manifest_detects_dataset_byte_change_even_when_row_assignments_match(tmp_path: Path):
    dataset, config, _, _, _ = _export_and_audit(tmp_path)
    frame = pd.read_csv(dataset)
    frame["close"] = frame["close"].astype("float64")
    frame.loc[0, "close"] += 0.25
    frame.to_csv(dataset, index=False)

    row_audit = audit_row_level_temporal_splits(
        tmp_path, {"row_level_temporal_audit": config}, chunksize=1
    )
    manifest_audit = audit_dataset_manifest(
        tmp_path,
        row_audit=row_audit,
        row_config=config,
        manifest_config={"manifest_json": "artifacts/training_manifest.json"},
    )

    assert manifest_audit["status"] == "FAIL"
    assert manifest_audit["checks"]["dataset_sha256"] == "FAIL"
    assert manifest_audit["checks"]["row_identity_digests"] == "PASS"


def test_manifest_detects_row_identity_substitution_with_same_split_counts(tmp_path: Path):
    dataset, config, _, _, _ = _export_and_audit(tmp_path)
    frame = pd.read_csv(dataset)
    frame.loc[0, "sample_id"] = "replaced-training-row"
    frame.to_csv(dataset, index=False)

    row_audit = audit_row_level_temporal_splits(
        tmp_path, {"row_level_temporal_audit": config}, chunksize=2
    )
    manifest_audit = audit_dataset_manifest(
        tmp_path,
        row_audit=row_audit,
        row_config=config,
        manifest_config={"manifest_json": "artifacts/training_manifest.json"},
    )

    assert manifest_audit["status"] == "FAIL"
    assert manifest_audit["checks"]["split_row_counts"] == "PASS"
    assert manifest_audit["checks"]["row_identity_digests"] == "FAIL"


def test_manifest_requires_unique_pipeline_run_id(tmp_path: Path):
    dataset = tmp_path / "training_rows.csv"
    _frame().to_csv(dataset, index=False)
    with pytest.raises(ValueError, match="pipeline_run_id"):
        export_dataset_manifest(
            tmp_path,
            dataset_csv="training_rows.csv",
            manifest_json="manifest.json",
            timestamp_column="decision_time",
            split_column="split",
            split_values={"train": "train", "validation": "val", "test": "test"},
            row_id_column="sample_id",
            pipeline_run_id="",
        )


def test_manifest_export_rejects_path_traversal(tmp_path: Path):
    outside = tmp_path.parent / "outside.csv"
    _frame().to_csv(outside, index=False)
    with pytest.raises(ValueError, match="inside the selected project folder"):
        export_dataset_manifest(
            tmp_path,
            dataset_csv="../outside.csv",
            timestamp_column="decision_time",
            split_column="split",
            split_values={"train": "train", "validation": "val", "test": "test"},
            row_id_column="sample_id",
            pipeline_run_id="run-1",
        )


def test_manifest_audit_does_not_pass_without_row_level_audit(tmp_path: Path):
    result = audit_dataset_manifest(
        tmp_path,
        row_audit=None,
        row_config=None,
        manifest_config={"manifest_json": "missing.json"},
    )

    assert result["status"] == "NOT RUN"

def test_manifest_binds_to_the_same_file_snapshot_seen_by_row_audit(tmp_path: Path):
    dataset, config, _, row_audit, _ = _export_and_audit(tmp_path)
    frame = pd.read_csv(dataset)
    frame["close"] = frame["close"].astype("float64")
    frame.loc[0, "close"] += 1.0
    frame.to_csv(dataset, index=False)

    # Re-export now-current bytes with unchanged row identities. The old row audit
    # must not be allowed to pass merely because the split IDs still match.
    export_dataset_manifest(
        tmp_path,
        dataset_csv=config["dataset_csv"],
        manifest_json="artifacts/training_manifest.json",
        timestamp_column=config["timestamp_column"],
        split_column=config["split_column"],
        split_values=config["split_values"],
        row_id_column=config["row_id_column"],
        pipeline_run_id="deepfusion-run-2026-12-22-002",
    )
    manifest_audit = audit_dataset_manifest(
        tmp_path,
        row_audit=row_audit,
        row_config=config,
        manifest_config={"manifest_json": "artifacts/training_manifest.json"},
    )

    assert manifest_audit["status"] == "FAIL"
    assert manifest_audit["checks"]["dataset_sha256"] == "PASS"
    assert manifest_audit["checks"]["row_audit_dataset_sha256"] == "FAIL"

