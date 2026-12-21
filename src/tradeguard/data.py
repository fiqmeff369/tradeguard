"""Point-in-time and OHLCV data checks for trading datasets."""
from __future__ import annotations
from dataclasses import asdict, dataclass
from typing import Iterable
import pandas as pd

@dataclass(frozen=True)
class DataValidationReport:
    rows: int
    errors: tuple[str, ...]
    warnings: tuple[str, ...]
    metrics: dict[str, int | float | str | None]
    @property
    def passed(self) -> bool: return not self.errors
    def to_dict(self) -> dict:
        result = asdict(self); result["passed"] = self.passed; return result

def validate_ohlcv(frame: pd.DataFrame, *, timestamp_col: str = "time", open_col: str = "open", high_col: str = "high", low_col: str = "low", close_col: str = "close", volume_col: str | None = "volume", expected_interval: str | pd.Timedelta | None = None) -> DataValidationReport:
    """Validate OHLCV structure. Expected-interval gaps are warnings for market sessions."""
    required = [timestamp_col, open_col, high_col, low_col, close_col] + ([volume_col] if volume_col else [])
    missing = [c for c in required if c not in frame.columns]
    if missing: return DataValidationReport(len(frame), (f"Missing required columns: {', '.join(missing)}",), (), {"duplicate_timestamps": None, "out_of_order_timestamps": None})
    errors: list[str] = []; warnings: list[str] = []; metrics: dict[str, int | float | str | None] = {}
    timestamps = pd.to_datetime(frame[timestamp_col], errors="coerce", utc=True)
    invalid_ts = int(timestamps.isna().sum())
    if invalid_ts: errors.append(f"Found {invalid_ts} invalid or missing timestamps")
    duplicates = int(timestamps.duplicated(keep=False).sum()); out_of_order = int((timestamps.dropna().diff().dropna() < pd.Timedelta(0)).sum())
    metrics.update(duplicate_timestamps=duplicates, out_of_order_timestamps=out_of_order)
    if duplicates: errors.append(f"Found {duplicates} rows with duplicate timestamps")
    if out_of_order: errors.append(f"Found {out_of_order} timestamp steps that are not chronological")
    cols = [open_col, high_col, low_col, close_col] + ([volume_col] if volume_col else [])
    numeric = frame[cols].apply(pd.to_numeric, errors="coerce"); bad_numeric = int(numeric.isna().any(axis=1).sum())
    if bad_numeric: errors.append(f"Found {bad_numeric} rows with missing or non-numeric OHLCV values")
    valid = numeric.dropna()
    invalid = (valid[high_col] < valid[[open_col, close_col, low_col]].max(axis=1)) | (valid[low_col] > valid[[open_col, close_col, high_col]].min(axis=1)) | (valid[high_col] < valid[low_col])
    invalid_count = int(invalid.sum()); metrics["invalid_ohlc_rows"] = invalid_count
    if invalid_count: errors.append(f"Found {invalid_count} rows with inconsistent OHLC values")
    if volume_col:
        negative = int((valid[volume_col] < 0).sum()); metrics["negative_volume_rows"] = negative
        if negative: errors.append(f"Found {negative} rows with negative volume")
    if expected_interval is not None:
        interval = pd.Timedelta(expected_interval)
        if interval <= pd.Timedelta(0): errors.append("expected_interval must be a positive duration")
        else:
            deltas = timestamps.dropna().sort_values().diff().dropna(); gaps = int((deltas > interval).sum()); irregular = int((deltas != interval).sum())
            metrics.update(expected_interval=str(interval), gap_steps=gaps, irregular_steps=irregular)
            if gaps: warnings.append(f"Found {gaps} time gaps larger than {interval}; inspect market sessions and feed coverage")
            if irregular and not gaps: warnings.append(f"Found {irregular} intervals different from {interval}; check timestamp convention")
    metrics.update(invalid_timestamp_rows=invalid_ts, rows_with_invalid_numeric_values=bad_numeric)
    return DataValidationReport(len(frame), tuple(errors), tuple(warnings), metrics)

def validate_mtf_alignment(frame: pd.DataFrame, *, decision_time_col: str = "decision_time", source_time_cols: Iterable[str]) -> DataValidationReport:
    """Check source feature availability timestamps are not later than decision time."""
    source_cols = list(source_time_cols); missing = [c for c in [decision_time_col, *source_cols] if c not in frame.columns]
    if missing: return DataValidationReport(len(frame), (f"Missing timestamp columns: {', '.join(missing)}",), (), {"future_timestamp_violations": None})
    decisions = pd.to_datetime(frame[decision_time_col], errors="coerce", utc=True); errors: list[str] = []; metrics: dict[str, int | float | str | None] = {}
    invalid_decisions = int(decisions.isna().sum())
    if invalid_decisions: errors.append(f"Found {invalid_decisions} invalid decision timestamps")
    total = 0
    for col in source_cols:
        source = pd.to_datetime(frame[col], errors="coerce", utc=True); invalid = int(source.isna().sum())
        if invalid: errors.append(f"Found {invalid} invalid timestamps in {col}")
        violations = int((source.notna() & decisions.notna() & (source > decisions)).sum()); metrics[f"future_violations_{col}"] = violations; total += violations
        if violations: errors.append(f"{col}: {violations} rows use source data later than decision time")
    metrics["future_timestamp_violations"] = total
    return DataValidationReport(len(frame), tuple(errors), (), metrics)

def align_asof_no_lookahead(decisions: pd.DataFrame, source: pd.DataFrame, *, decision_time_col: str, source_time_col: str, prefix: str, tolerance: str | pd.Timedelta | None = None) -> pd.DataFrame:
    """Backward as-of join; attach only source rows available by each decision timestamp."""
    if decision_time_col not in decisions or source_time_col not in source: raise KeyError("The requested decision/source timestamp column does not exist")
    left, right = decisions.copy(), source.copy()
    left[decision_time_col] = pd.to_datetime(left[decision_time_col], utc=True, errors="raise"); right[source_time_col] = pd.to_datetime(right[source_time_col], utc=True, errors="raise")
    left["__tradeguard_order"] = range(len(left)); renamed = f"{prefix}{source_time_col}"
    right = right.rename(columns={col: f"{prefix}{col}" for col in right.columns})
    merged = pd.merge_asof(left.sort_values(decision_time_col), right.sort_values(renamed), left_on=decision_time_col, right_on=renamed, direction="backward", tolerance=pd.Timedelta(tolerance) if tolerance is not None else None, allow_exact_matches=True)
    merged = merged.sort_values("__tradeguard_order").drop(columns="__tradeguard_order"); merged.index = decisions.index
    return merged
