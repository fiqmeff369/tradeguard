from pathlib import Path

import pandas as pd

from tradeguard.streaming import audit_mtf_csv, audit_ohlcv_csv


def _write_ohlcv(path: Path) -> None:
    pd.DataFrame({
        "Time": [
            "2026-01-01T00:00:00Z",
            "2026-01-01T00:01:00Z",
            "2026-01-01T00:01:00Z",
            "2026-01-01T00:04:00Z",
            "2026-01-01T00:02:00Z",
        ],
        "Open": [100, 101, 101, 102, 103],
        "High": [102, 103, 103, 104, 105],
        "Low": [99, 100, 100, 101, 102],
        "Close": [101, 102, 102, 103, 104],
        "Volume": [10, 0, 12, 14, 16],
        "Spread": [0.2, 0.0, 0.3, 0.4, None],
    }).to_csv(path, index=False)


def test_chunked_ohlcv_audit_preserves_integrity_checks_across_chunks(tmp_path: Path):
    path = tmp_path / "XAUUSD_M1.csv"
    _write_ohlcv(path)

    report, profile = audit_ohlcv_csv(
        path,
        timestamp_col="Time",
        open_col="Open",
        high_col="High",
        low_col="Low",
        close_col="Close",
        volume_col="Volume",
        expected_interval="1min",
        chunksize=2,
        sample_size=3,
    )

    assert report.rows == 5
    assert report.metrics["duplicate_timestamps"] == 2
    assert report.metrics["duplicate_timestamp_values"] == 1
    assert report.metrics["out_of_order_timestamps"] == 1
    assert report.metrics["gap_steps"] == 1
    assert report.metrics["estimated_missing_intervals"] == 1
    assert profile["rows"] == 5
    assert profile["zero_volume_rows"] == 1
    assert profile["spread_column"] == "Spread"
    assert profile["spread_stats"]["zero_rows"] == 1
    assert profile["spread_stats"]["missing_rows"] == 1
    assert profile["spread_stats"]["negative_rows"] == 0


def test_chunked_profile_uses_bounded_quantile_sample_but_exact_mean(tmp_path: Path):
    path = tmp_path / "bars.csv"
    pd.DataFrame({
        "time": pd.date_range("2026-01-01", periods=10, freq="min", tz="UTC"),
        "open": range(10, 20),
        "high": range(12, 22),
        "low": range(9, 19),
        "close": range(11, 21),
        "volume": range(1, 11),
        "spread": range(10),
    }).to_csv(path, index=False)

    _, profile = audit_ohlcv_csv(
        path,
        timestamp_col="time",
        open_col="open",
        high_col="high",
        low_col="low",
        close_col="close",
        volume_col="volume",
        chunksize=3,
        sample_size=2,
    )

    assert profile["open_stats"]["mean"] == 14.5
    assert profile["open_stats"]["min"] == 10.0
    assert profile["open_stats"]["max"] == 19.0
    assert profile["quantiles_are_approximate"] is True
    assert profile["spread_stats"]["sample_count"] <= 2


def test_chunked_ohlcv_reports_invalid_rows_and_duplicate_counts(tmp_path: Path):
    path = tmp_path / "bars.csv"
    pd.DataFrame({
        "time": ["2026-01-01T00:00:00Z", "bad-time", "2026-01-01T00:00:00Z"],
        "open": [10, 11, 10],
        "high": [9, 12, 12],
        "low": [11, 10, 9],
        "close": [10, 11, 11],
        "volume": [1, -1, 2],
    }).to_csv(path, index=False)

    report, profile = audit_ohlcv_csv(
        path,
        timestamp_col="time",
        open_col="open",
        high_col="high",
        low_col="low",
        close_col="close",
        volume_col="volume",
        chunksize=1,
        sample_size=5,
    )

    assert report.metrics["invalid_timestamp_rows"] == 1
    assert report.metrics["duplicate_timestamps"] == 2
    assert report.metrics["invalid_ohlc_rows"] == 1
    assert report.metrics["negative_volume_rows"] == 1
    assert profile["valid_timestamp_rows"] == 2


def test_chunked_mtf_detects_future_timestamps_across_chunks(tmp_path: Path):
    path = tmp_path / "mtf.csv"
    pd.DataFrame({
        "decision_time": [
            "2026-01-01T00:01:00Z",
            "2026-01-01T00:02:00Z",
            "2026-01-01T00:03:00Z",
        ],
        "m15_available_at": [
            "2026-01-01T00:00:00Z",
            "2026-01-01T00:15:00Z",
            "bad-time",
        ],
    }).to_csv(path, index=False)

    report = audit_mtf_csv(
        path,
        decision_time_col="decision_time",
        source_time_cols=["m15_available_at"],
        chunksize=1,
    )

    assert report.rows == 3
    assert report.metrics["future_timestamp_violations"] == 1
    assert report.metrics["invalid_timestamps_m15_available_at"] == 1
    assert len(report.errors) == 2


def test_chunked_ohlcv_rejects_infinite_numeric_values(tmp_path: Path):
    path = tmp_path / "non_finite.csv"
    pd.DataFrame({
        "time": ["2026-01-01T00:00:00Z", "2026-01-01T00:01:00Z"],
        "open": [10.0, float("inf")],
        "high": [12.0, 13.0],
        "low": [9.0, 10.0],
        "close": [11.0, 12.0],
        "volume": [1, 2],
    }).to_csv(path, index=False)

    report, profile = audit_ohlcv_csv(
        path,
        timestamp_col="time",
        open_col="open",
        high_col="high",
        low_col="low",
        close_col="close",
        volume_col="volume",
        chunksize=1,
    )

    assert report.metrics["rows_with_invalid_numeric_values"] == 1
    assert profile["open_stats"]["max"] == 10.0


def test_chunked_ohlcv_fails_empty_market_data_file(tmp_path: Path):
    path = tmp_path / "empty.csv"
    pd.DataFrame(columns=["time", "open", "high", "low", "close", "volume"]).to_csv(path, index=False)

    report, profile = audit_ohlcv_csv(
        path,
        timestamp_col="time",
        open_col="open",
        high_col="high",
        low_col="low",
        close_col="close",
        volume_col="volume",
    )

    assert "CSV contains no data rows" in report.errors
    assert profile["rows"] == 0
