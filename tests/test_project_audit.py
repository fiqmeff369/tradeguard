from pathlib import Path

import pandas as pd

from tradeguard.project_audit import run_quick_audit, scan_project


def test_scan_project_discovers_ohlcv_and_onnx(tmp_path: Path):
    csv = tmp_path / "XAUUSD_M1.csv"
    pd.DataFrame({
        "Time": ["2026-01-01T00:00:00Z", "2026-01-01T00:01:00Z"],
        "Open": [100.0, 101.0],
        "High": [102.0, 103.0],
        "Low": [99.0, 100.0],
        "Close": [101.0, 102.0],
        "Volume": [10, 12],
    }).to_csv(csv, index=False)
    (tmp_path / "model.onnx").write_bytes(b"placeholder")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "secret.csv").write_text("ignored", encoding="utf-8")

    result = scan_project(tmp_path)

    assert result["total_files"] == 2
    assert any(item["kind"] == "OHLCV market data" for item in result["files"])
    assert any(item["kind"] == "ONNX model" for item in result["files"])


def test_quick_audit_checks_ohlcv_and_labels_unsupported_files(tmp_path: Path):
    pd.DataFrame({
        "Time": ["2026-01-01T00:00:00Z", "2026-01-01T00:01:00Z"],
        "Open": [100.0, 101.0],
        "High": [102.0, 103.0],
        "Low": [99.0, 100.0],
        "Close": [101.0, 102.0],
        "Volume": [10, 12],
    }).to_csv(tmp_path / "XAUUSD_M1.csv", index=False)
    pd.DataFrame({"foo": [1, 2], "bar": [3, 4]}).to_csv(tmp_path / "notes.csv", index=False)

    result = run_quick_audit(tmp_path)

    assert result["discovery"]["ohlcv_files_checked"] == 1
    statuses = {item["check"]: item["status"] for item in result["results"]}
    assert statuses["OHLCV integrity"] in {"PASS", "WARNING"}
    assert statuses["CSV classification"] == "NOT RUN"
    assert result["summary"]["NOT RUN"] == 1
    assert result["overall_status"] == "REVIEW"


def test_quick_audit_passes_when_all_available_checks_pass(tmp_path: Path):
    pd.DataFrame({
        "Time": ["2026-01-01T00:00:00Z", "2026-01-01T00:01:00Z"],
        "Open": [100.0, 101.0],
        "High": [102.0, 103.0],
        "Low": [99.0, 100.0],
        "Close": [101.0, 102.0],
        "Volume": [10, 12],
    }).to_csv(tmp_path / "XAUUSD_M1.csv", index=False)

    result = run_quick_audit(tmp_path)

    assert result["overall_status"] == "PASS"
    assert result["summary"]["PASS"] == 2
    assert result["summary"]["NOT RUN"] == 0


def test_quick_audit_flags_mtf_future_timestamp(tmp_path: Path):
    pd.DataFrame({
        "decision_time": ["2026-01-01T00:01:00Z", "2026-01-01T00:02:00Z"],
        "m15_available_at": ["2026-01-01T00:00:00Z", "2026-01-01T00:15:00Z"],
    }).to_csv(tmp_path / "mtf_features.csv", index=False)

    result = run_quick_audit(tmp_path)

    mtf = next(item for item in result["results"] if item["check"] == "MTF timestamp availability")
    assert mtf["status"] == "FAIL"
    assert "after the decision time" in mtf["summary"]


def test_quick_audit_adds_dataset_profile_metrics(tmp_path: Path):
    pd.DataFrame({
        "Time": ["2026-01-01T00:00:00Z", "2026-01-01T00:01:00Z"],
        "Open": [100.0, 101.0],
        "High": [102.0, 103.0],
        "Low": [99.0, 100.0],
        "Close": [101.0, 102.0],
        "Volume": [10, 12],
        "Spread": [0.2, 0.3],
    }).to_csv(tmp_path / "XAUUSD_M1.csv", index=False)

    result = run_quick_audit(tmp_path)
    profile = next(item for item in result["results"] if item["check"] == "Dataset profile")
    assert profile["status"] == "PASS"
    assert profile["details"]["spread_stats"]["max"] == 0.3


def test_quick_audit_marks_clean_source_scan_not_run(tmp_path: Path):
    (tmp_path / "pipeline.py").write_text("features = frame[['open', 'close']]\n", encoding="utf-8")
    result = run_quick_audit(tmp_path)
    leakage = next(item for item in result["results"] if item["check"] == "Training pipeline leakage heuristics")
    assert leakage["status"] == "NOT RUN"
    assert result["overall_status"] == "REVIEW"


def test_quick_audit_flags_suspicious_pipeline_patterns(tmp_path: Path):
    (tmp_path / "pipeline.py").write_text("features = frame['close'].shift(-1)\n", encoding="utf-8")
    result = run_quick_audit(tmp_path)
    leakage = next(item for item in result["results"] if item["check"] == "Training pipeline leakage heuristics")
    assert leakage["status"] == "WARNING"
    assert leakage["details"]["findings"][0]["rule"] == "negative_shift"


def test_quick_audit_runs_explicit_execution_config(tmp_path: Path):
    import json

    config = {
        "execution_scenarios": [{
            "name": "long example", "side": "long",
            "entry_bid": 2000.0, "entry_ask": 2000.2,
            "exit_bid": 2001.0, "exit_ask": 2001.2,
            "lots": 0.01, "contract_size": 100,
        }]
    }
    (tmp_path / "tradeguard_audit.json").write_text(json.dumps(config), encoding="utf-8")
    result = run_quick_audit(tmp_path)
    execution = next(item for item in result["results"] if item["check"] == "Execution scenario validation")
    assert execution["status"] == "PASS"
    assert execution["details"]["results"][0]["pnl"]["net_pnl"] > 0


def test_quick_audit_validates_declared_temporal_splits(tmp_path: Path):
    import json

    config = {
        "temporal_splits": {
            "train": {"start": "2024-01-01", "end": "2025-01-01"},
            "validation": {"start": "2025-01-01T01:30:00Z", "end": "2025-07-01"},
            "test": {"start": "2025-07-01T01:30:00Z", "end": "2026-01-01"},
            "purge_minutes": 90,
        }
    }
    (tmp_path / "tradeguard_audit.json").write_text(json.dumps(config), encoding="utf-8")
    result = run_quick_audit(tmp_path)
    split = next(item for item in result["results"] if item["check"] == "Temporal train/validation/test split")
    assert split["status"] == "PASS"


def test_onnx_smoke_skips_dynamic_input_shapes(tmp_path: Path):
    from tradeguard.project_audit import _onnx_runtime_smoke

    report = _onnx_runtime_smoke(tmp_path / "model.onnx", {
        "inputs": [{"name": "features", "dtype": "FLOAT", "shape": [1, "sequence", 44]}]
    })
    assert report["status"] == "NOT RUN"


def test_onnx_smoke_checks_finite_runtime_outputs(tmp_path: Path, monkeypatch):
    import numpy as np
    import tradeguard.project_audit as audit_module

    monkeypatch.setattr(
        audit_module, "run_onnx",
        lambda path, feed: {"scores": np.array([[0.2, 0.8]], dtype=np.float32)},
    )
    report = audit_module._onnx_runtime_smoke(tmp_path / "model.onnx", {
        "inputs": [{"name": "features", "dtype": "FLOAT", "shape": [1, 2]}]
    })
    assert report["status"] == "PASS"


def test_onnx_smoke_fails_on_non_finite_output(tmp_path: Path, monkeypatch):
    import numpy as np
    import tradeguard.project_audit as audit_module

    monkeypatch.setattr(
        audit_module, "run_onnx",
        lambda path, feed: {"scores": np.array([[float("nan")]], dtype=np.float32)},
    )
    report = audit_module._onnx_runtime_smoke(tmp_path / "model.onnx", {
        "inputs": [{"name": "features", "dtype": "FLOAT", "shape": [1, 1]}]
    })
    assert report["status"] == "FAIL"


def test_quick_audit_records_run_metadata_evidence_and_progress(tmp_path: Path):
    pd.DataFrame({
        "time": ["2026-01-01T00:00:00Z", "2026-01-01T00:01:00Z"],
        "open": [100.0, 101.0],
        "high": [102.0, 103.0],
        "low": [99.0, 100.0],
        "close": [101.0, 102.0],
        "volume": [10, 12],
    }).to_csv(tmp_path / "XAUUSD_M1.csv", index=False)
    progress = []

    result = run_quick_audit(
        tmp_path,
        progress_callback=progress.append,
        csv_chunksize=1,
        quantile_sample_size=2,
    )

    assert result["audit_version"] == "0.5.0"
    assert result["run_id"]
    assert result["completed_at"]
    assert result["duration_seconds"] >= 0
    assert result["audit_settings"]["csv_chunksize"] == 1
    assert result["engine"]["pandas_version"] == pd.__version__
    profile = next(item for item in result["results"] if item["check"] == "Dataset profile")
    assert profile["evidence"]["source"]["relative_path"] == "XAUUSD_M1.csv"
    assert profile["evidence"]["source"]["size_bytes"] > 0
    assert profile["evidence"]["source"]["sha256"] is None
    assert progress[-1]["phase"] == "audit_complete"


def test_project_discovery_reports_when_file_limit_is_reached(tmp_path: Path):
    (tmp_path / "a.csv").write_text("time,open,high,low,close\\n", encoding="utf-8")
    (tmp_path / "b.onnx").write_bytes(b"not a real onnx")

    result = scan_project(tmp_path, max_files=1)

    assert result["total_files"] == 1
    assert result["scan_truncated"] is True


def test_quick_audit_warns_when_source_changes_after_discovery(tmp_path: Path):
    csv_path = tmp_path / "bars_M1.csv"
    pd.DataFrame({
        "time": ["2026-01-01T00:00:00Z", "2026-01-01T00:01:00Z"],
        "open": [100.0, 101.0],
        "high": [102.0, 103.0],
        "low": [99.0, 100.0],
        "close": [101.0, 102.0],
        "volume": [10, 12],
    }).to_csv(csv_path, index=False)

    def mutate_after_file(payload):
        if payload.get("phase") == "file_complete":
            csv_path.write_text(csv_path.read_text(encoding="utf-8") + "\\n", encoding="utf-8")

    result = run_quick_audit(tmp_path, progress_callback=mutate_after_file)
    stability = next(item for item in result["results"] if item["check"] == "Source file stability")
    assert stability["status"] == "WARNING"
    assert stability["evidence"]["source"]["source_changed_since_discovery"] is True


def test_quick_audit_rejects_invalid_runtime_limits(tmp_path: Path):
    import pytest

    with pytest.raises(ValueError, match="csv_chunksize"):
        run_quick_audit(tmp_path, csv_chunksize=0)


def test_quick_audit_integrates_ast_notebook_and_actual_row_level_audit(tmp_path: Path):
    import json

    pd.DataFrame({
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
    }).to_csv(tmp_path / "rows.csv", index=False)
    (tmp_path / "pipeline.py").write_text(
        "from sklearn.preprocessing import StandardScaler\\n"
        "scaler = StandardScaler()\\n"
        "scaled = scaler.fit_transform(X)\\n"
        "X_train, X_test = train_test_split(scaled)\\n",
        encoding="utf-8",
    )
    notebook = {
        "cells": [
            {"cell_type": "code", "source": ["features = frame['close'].shift(-1)\\n"]}
        ]
    }
    (tmp_path / "pipeline.ipynb").write_text(json.dumps(notebook), encoding="utf-8")
    config = {
        "pipeline_audit": {
            "target_column": "target",
            "feature_columns": ["open", "close"],
        },
        "row_level_temporal_audit": {
            "dataset_csv": "rows.csv",
            "timestamp_column": "decision_time",
            "split_column": "split",
            "split_values": {"train": "train", "validation": "val", "test": "test"},
            "row_id_column": "sample_id",
            "label_end_time_column": "label_end",
            "label_horizon_minutes_column": "horizon_m",
            "purge_minutes": 1,
            "embargo_minutes": 2,
            "embargo_after_splits": ["train", "validation"],
        },
    }
    (tmp_path / "tradeguard_audit.json").write_text(json.dumps(config), encoding="utf-8")

    result = run_quick_audit(tmp_path, csv_chunksize=2)
    ast_report = next(item for item in result["results"] if item["check"] == "AST data-flow and preprocessing analysis")
    row_report = next(item for item in result["results"] if item["check"] == "Actual row-level temporal integrity")

    assert ast_report["status"] == "WARNING"
    assert ast_report["details"]["notebooks_scanned"] == 1
    assert row_report["status"] == "PASS"
    assert row_report["details"]["rows"] == 6
