import pandas as pd
from tradeguard.data import align_asof_no_lookahead, validate_mtf_alignment, validate_ohlcv

def test_validate_ohlcv_passes_clean_data():
    frame = pd.DataFrame({"time": ["2026-01-01T00:00:00Z", "2026-01-01T00:01:00Z"], "open": [100, 101], "high": [102, 103], "low": [99, 100], "close": [101, 102], "volume": [10, 12]})
    report = validate_ohlcv(frame, expected_interval="1min")
    assert report.passed and report.metrics["invalid_ohlc_rows"] == 0

def test_validate_ohlcv_detects_bad_candle_and_duplicate_time():
    frame = pd.DataFrame({"time": ["2026-01-01T00:00:00Z", "2026-01-01T00:00:00Z"], "open": [100, 110], "high": [99, 111], "low": [101, 109], "close": [102, 110], "volume": [1, 2]})
    report = validate_ohlcv(frame)
    assert not report.passed
    assert report.metrics["duplicate_timestamps"] == 2
    assert report.metrics["invalid_ohlc_rows"] == 1

def test_mtf_alignment_detects_future_data():
    frame = pd.DataFrame({"decision_time": ["2026-01-01T00:01:00Z", "2026-01-01T00:02:00Z"], "h1_available_at": ["2026-01-01T00:00:00Z", "2026-01-01T01:00:00Z"]})
    report = validate_mtf_alignment(frame, source_time_cols=["h1_available_at"])
    assert not report.passed and report.metrics["future_timestamp_violations"] == 1

def test_asof_alignment_only_uses_past_source_rows():
    decisions = pd.DataFrame({"decision_time": pd.to_datetime(["2026-01-01T00:01:00Z", "2026-01-01T00:03:00Z"], utc=True)})
    source = pd.DataFrame({"available_at": pd.to_datetime(["2026-01-01T00:00:00Z", "2026-01-01T00:02:00Z"], utc=True), "feature": [10, 20]})
    merged = align_asof_no_lookahead(decisions, source, decision_time_col="decision_time", source_time_col="available_at", prefix="h1_")
    assert merged["h1_feature"].tolist() == [10, 20]
    assert (merged["h1_available_at"] <= merged["decision_time"]).all()
