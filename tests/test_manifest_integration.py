import json

import pandas as pd

from tradeguard.dataset_manifest import export_dataset_manifest
from tradeguard.project_audit import run_quick_audit


def test_quick_audit_integrates_manifest_with_actual_row_level_checks(tmp_path):
    rows = pd.DataFrame({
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
    })
    rows.to_csv(tmp_path / "training_rows.csv", index=False)
    row_config = {
        "dataset_csv": "training_rows.csv",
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
    export_dataset_manifest(
        tmp_path,
        dataset_csv="training_rows.csv",
        manifest_json="artifacts/training_manifest.json",
        timestamp_column="decision_time",
        split_column="split",
        split_values=row_config["split_values"],
        row_id_column="sample_id",
        pipeline_run_id="training-run-abc-123",
    )
    (tmp_path / "tradeguard_audit.json").write_text(
        json.dumps({
            "row_level_temporal_audit": row_config,
            "dataset_manifest_audit": {
                "manifest_json": "artifacts/training_manifest.json",
            },
        }),
        encoding="utf-8",
    )

    result = run_quick_audit(tmp_path, csv_chunksize=2)

    row_result = next(
        item for item in result["results"]
        if item["check"] == "Actual row-level temporal integrity"
    )
    manifest_result = next(
        item for item in result["results"]
        if item["check"] == "Training dataset manifest binding"
    )
    assert row_result["status"] == "PASS"
    assert manifest_result["status"] == "PASS"
    assert manifest_result["details"]["checks"]["dataset_sha256"] == "PASS"
