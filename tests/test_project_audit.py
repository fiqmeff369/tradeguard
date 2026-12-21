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
    assert result["summary"]["PASS"] == 1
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
