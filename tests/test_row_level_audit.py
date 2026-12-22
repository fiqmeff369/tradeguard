from pathlib import Path

import pandas as pd
import pytest

from tradeguard.row_level_audit import audit_row_level_temporal_splits


def _safe_rows() -> pd.DataFrame:
    return pd.DataFrame({
        "sample_id": ["tr-1", "tr-2", "va-1", "va-2", "te-1", "te-2"],
        "decision_time": [
            "2026-01-01T00:00:00Z",
            "2026-01-01T00:01:00Z",
            "2026-01-01T00:04:00Z",
            "2026-01-01T00:05:00Z",
            "2026-01-01T00:08:00Z",
            "2026-01-01T00:09:00Z",
        ],
        "split": ["train", "train", "val", "val", "test", "test"],
        "label_end": [
            "2026-01-01T00:00:30Z",
            "2026-01-01T00:01:30Z",
            "2026-01-01T00:04:30Z",
            "2026-01-01T00:05:30Z",
            "2026-01-01T00:08:30Z",
            "2026-01-01T00:09:30Z",
        ],
        "horizon_m": [0.5] * 6,
    })


def _config() -> dict:
    return {
        "row_level_temporal_audit": {
            "dataset_csv": "market_rows.csv",
            "timestamp_column": "decision_time",
            "split_column": "split",
            "split_values": {"train": "train", "validation": "val", "test": "test"},
            "row_id_column": "sample_id",
            "label_end_time_column": "label_end",
            "label_horizon_minutes_column": "horizon_m",
            "purge_minutes": 1.0,
            "embargo_minutes": 2.0,
            "embargo_after_splits": ["train", "validation"],
        }
    }


def test_row_level_actual_assignments_and_boundaries_pass_across_chunks(tmp_path: Path):
    _safe_rows().to_csv(tmp_path / "market_rows.csv", index=False)

    report = audit_row_level_temporal_splits(tmp_path, _config(), chunksize=1)

    assert report["status"] == "PASS"
    assert report["rows"] == 6
    assert report["checks"]["actual_row_assignment"] == "PASS"
    assert report["checks"]["chronological_row_ranges"] == "PASS"
    assert report["checks"]["label_horizon_and_boundary"] == "PASS"
    assert report["checks"]["purge_gap"] == "PASS"
    assert report["checks"]["embargo_gap"] == "PASS"
    assert report["checks"]["row_identity_overlap"] == "PASS"
    assert report["chunks"] == 6


def test_row_level_detects_duplicate_row_ids_and_timestamp_overlap(tmp_path: Path):
    frame = _safe_rows()
    frame.loc[2, "sample_id"] = "tr-2"
    frame.loc[2, "decision_time"] = "2026-01-01T00:01:00Z"
    frame.loc[2, "label_end"] = "2026-01-01T00:02:00Z"
    frame.to_csv(tmp_path / "market_rows.csv", index=False)

    report = audit_row_level_temporal_splits(tmp_path, _config(), chunksize=2)

    assert report["status"] == "FAIL"
    assert report["cross_split_row_id_values"] == 1
    assert report["timestamp_values_in_multiple_splits"] == 1
    assert any("row IDs occur in more than one split" in item for item in report["errors"])
    assert any("timestamp ranges overlap" in item for item in report["errors"])


def test_row_level_detects_label_horizon_crossing_into_next_split(tmp_path: Path):
    frame = _safe_rows()
    frame.loc[1, "label_end"] = "2026-01-01T00:04:00Z"
    frame.loc[1, "horizon_m"] = 3.0
    frame.to_csv(tmp_path / "market_rows.csv", index=False)

    report = audit_row_level_temporal_splits(tmp_path, _config(), chunksize=2)

    assert report["status"] == "FAIL"
    assert report["checks"]["label_horizon_and_boundary"] == "FAIL"
    assert any("reach or cross" in item for item in report["errors"])


def test_row_level_detects_bad_horizon_and_horizon_mismatch(tmp_path: Path):
    frame = _safe_rows()
    frame.loc[0, "horizon_m"] = -2.0
    frame.loc[1, "horizon_m"] = 15.0
    frame.to_csv(tmp_path / "market_rows.csv", index=False)

    report = audit_row_level_temporal_splits(tmp_path, _config(), chunksize=3)

    assert report["status"] == "FAIL"
    assert report["split_metrics"]["train"]["invalid_horizon"] == 1
    assert report["split_metrics"]["train"]["horizon_mismatch"] == 1


def test_row_level_detects_unknown_split_labels_and_invalid_timestamps(tmp_path: Path):
    frame = _safe_rows()
    frame.loc[0, "split"] = "holdout"
    frame.loc[1, "decision_time"] = "not-a-time"
    frame.to_csv(tmp_path / "market_rows.csv", index=False)

    report = audit_row_level_temporal_splits(tmp_path, _config(), chunksize=2)

    assert report["status"] == "FAIL"
    assert report["unknown_split_labels"] == {"holdout": 1}
    assert any("invalid timestamps" in item for item in report["errors"])
    assert any("unconfigured split labels" in item for item in report["errors"])


def test_row_level_without_label_or_identity_metadata_is_not_a_full_pass(tmp_path: Path):
    frame = _safe_rows()[["decision_time", "split"]]
    frame.to_csv(tmp_path / "market_rows.csv", index=False)
    config = {
        "row_level_temporal_audit": {
            "dataset_csv": "market_rows.csv",
            "timestamp_column": "decision_time",
            "split_column": "split",
            "split_values": {"train": "train", "validation": "val", "test": "test"},
        }
    }

    report = audit_row_level_temporal_splits(tmp_path, config, chunksize=2)

    assert report["status"] == "WARNING"
    assert report["checks"]["label_horizon_and_boundary"] == "NOT RUN"
    assert report["checks"]["row_identity_overlap"] == "NOT RUN"


def test_row_level_rejects_dataset_path_escape(tmp_path: Path):
    outside = tmp_path.parent / "outside.csv"
    pd.DataFrame({"time": [1]}).to_csv(outside, index=False)
    config = {
        "row_level_temporal_audit": {
            "dataset_csv": "../outside.csv",
            "timestamp_column": "time",
            "split_column": "split",
        }
    }

    with pytest.raises(ValueError, match="inside the selected project folder"):
        audit_row_level_temporal_splits(tmp_path, config)
