from pathlib import Path

import pandas as pd

from tradeguard.profiling import profile_ohlcv


def test_profile_reports_date_range_gaps_and_spread_distribution():
    frame = pd.DataFrame({
        "Time": ["2026-01-01T00:00:00Z", "2026-01-01T00:01:00Z", "2026-01-01T00:03:00Z"],
        "Open": [100, 101, 102],
        "High": [102, 103, 104],
        "Low": [99, 100, 101],
        "Close": [101, 102, 103],
        "Volume": [10, 0, 20],
        "Spread": [0.2, 0.0, 0.6],
    })
    report = profile_ohlcv(
        frame, timestamp_col="Time", open_col="Open", high_col="High",
        low_col="Low", close_col="Close", volume_col="Volume",
        expected_interval="1min",
    )
    assert report["rows"] == 3
    assert report["first_timestamp_utc"].startswith("2026-01-01T00:00")
    assert report["gap_steps"] == 1
    assert report["estimated_missing_intervals"] == 1
    assert report["spread_stats"]["p90"] > 0
    assert report["spread_stats"]["zero_rows"] == 1
    assert report["zero_volume_rows"] == 1


def test_profile_without_spread_does_not_invent_spread_metrics():
    frame = pd.DataFrame({
        "time": ["2026-01-01T00:00:00Z"],
        "open": [1], "high": [2], "low": [0.5], "close": [1.5],
    })
    report = profile_ohlcv(frame)
    assert report["spread_stats"] is None
    assert report["spread_column"] is None
