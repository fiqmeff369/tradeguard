"""Bounded-memory CSV auditing for large market datasets.

The exact duplicate-timestamp check uses a temporary SQLite index on disk. Numeric
quantiles are estimated from a bounded, deterministic sample; counts, extrema and
means are accumulated over every row. Temporary index files are removed on exit.
"""
from __future__ import annotations

import math
import sqlite3
import tempfile
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from tradeguard.data import DataValidationReport

DEFAULT_CHUNK_SIZE = 100_000
DEFAULT_SAMPLE_SIZE = 20_000
MAX_ERROR_MESSAGES = 100
SPREAD_ALIASES = ("spread", "spread_points", "spread_price", "spreadpoint", "spreadinpoints")


def _normalise(value: Any) -> str:
    return "".join(char for char in str(value).strip().lower() if char.isalnum())


def _find_spread_column(columns: Iterable[str]) -> str | None:
    lookup = {_normalise(column): str(column) for column in columns}
    for alias in SPREAD_ALIASES:
        if _normalise(alias) in lookup:
            return lookup[_normalise(alias)]
    return None


class _NumericAccumulator:
    """Exact count/min/max/mean plus a bounded deterministic sample for quantiles."""

    def __init__(self, sample_size: int, seed: int, chunk_size: int) -> None:
        self.sample_size = sample_size
        self.chunk_size = chunk_size
        self.rng = np.random.default_rng(seed)
        self.count = 0
        self.total = 0.0
        self.minimum: float | None = None
        self.maximum: float | None = None
        self.samples = np.empty(0, dtype=np.float64)
        self.missing_count = 0
        self.zero_count = 0
        self.negative_count = 0

    def add(self, values: pd.Series | np.ndarray) -> None:
        converted = pd.to_numeric(values, errors="coerce")
        if isinstance(converted, pd.Series):
            raw = converted.to_numpy(dtype=np.float64, copy=False)
            finite = np.isfinite(raw)
            self.missing_count += int((~finite).sum())
            valid = raw[finite]
        else:
            raw = np.asarray(converted, dtype=np.float64)
            finite = np.isfinite(raw)
            self.missing_count += int((~finite).sum())
            valid = raw[finite]
        if not len(valid):
            return
        self.count += int(len(valid))
        self.zero_count += int((valid == 0).sum())
        self.negative_count += int((valid < 0).sum())
        array = valid
        self.total += float(np.sum(array, dtype=np.float64))
        chunk_min = float(np.min(array))
        chunk_max = float(np.max(array))
        self.minimum = chunk_min if self.minimum is None else min(self.minimum, chunk_min)
        self.maximum = chunk_max if self.maximum is None else max(self.maximum, chunk_max)

        per_chunk_limit = min(self.sample_size, self.chunk_size)
        proportional_limit = max(1, int(round(per_chunk_limit * len(array) / self.chunk_size)))
        take = min(len(array), proportional_limit)
        if len(array) > take:
            selected = array[self.rng.choice(len(array), size=take, replace=False)]
        else:
            selected = array
        combined = np.concatenate((self.samples, selected))
        if len(combined) > self.sample_size:
            combined = combined[self.rng.choice(len(combined), size=self.sample_size, replace=False)]
        self.samples = combined

    def basic_stats(self) -> dict[str, float] | None:
        if not self.count:
            return None
        return {
            "min": float(self.minimum),
            "max": float(self.maximum),
            "mean": float(self.total / self.count),
            "median": float(np.quantile(self.samples, 0.50)),
        }

    def quantile(self, q: float) -> float | None:
        if not len(self.samples):
            return None
        return float(np.quantile(self.samples, q))


def audit_ohlcv_csv(
    path: str | Path,
    *,
    timestamp_col: str,
    open_col: str,
    high_col: str,
    low_col: str,
    close_col: str,
    volume_col: str | None = None,
    spread_col: str | None = None,
    expected_interval: str | pd.Timedelta | None = None,
    chunksize: int = DEFAULT_CHUNK_SIZE,
    sample_size: int = DEFAULT_SAMPLE_SIZE,
) -> tuple[DataValidationReport, dict[str, Any]]:
    """Validate and profile an OHLCV CSV without loading the full file into RAM.

    Duplicate timestamps are counted exactly with a disk-backed SQLite index.
    Quantiles/medians use a deterministic bounded sample; all other listed
    aggregates are computed over every valid value.
    """
    source = Path(path)
    if chunksize <= 0:
        raise ValueError("chunksize must be a positive integer")
    if sample_size <= 0:
        raise ValueError("sample_size must be a positive integer")

    columns = [timestamp_col, open_col, high_col, low_col, close_col]
    if volume_col:
        columns.append(volume_col)
    header = pd.read_csv(source, nrows=0)
    actual_spread = spread_col or _find_spread_column(header.columns)
    if actual_spread and actual_spread not in columns:
        columns.append(actual_spread)

    required = [timestamp_col, open_col, high_col, low_col, close_col]
    if volume_col:
        required.append(volume_col)
    missing = [name for name in required if name not in header.columns]
    if missing:
        report = DataValidationReport(
            rows=0,
            errors=(f"Missing required columns: {', '.join(missing)}",),
            warnings=(),
            metrics={"invalid_timestamp_rows": None},
        )
        return report, {
            "rows": 0,
            "spread_column": actual_spread,
            "spread_stats": None,
            "profile_method": "chunked",
        }

    numeric_names = [open_col, high_col, low_col, close_col]
    if volume_col:
        numeric_names.append(volume_col)
    accumulators = {
        name: _NumericAccumulator(sample_size, seed=100 + index, chunk_size=chunksize)
        for index, name in enumerate(numeric_names + ([actual_spread] if actual_spread else []))
    }

    row_count = 0
    invalid_timestamp_rows = 0
    out_of_order_steps = 0
    invalid_numeric_rows = 0
    invalid_ohlc_rows = 0
    negative_volume_rows = 0
    zero_volume_rows = 0
    previous_timestamp: pd.Timestamp | None = None
    chunk_count = 0

    interval = pd.Timedelta(expected_interval) if expected_interval is not None else None
    if interval is not None and interval <= pd.Timedelta(0):
        raise ValueError("expected_interval must be positive")

    with tempfile.TemporaryDirectory(prefix="tradeguard-audit-") as temp_dir:
        db_path = Path(temp_dir) / "timestamps.sqlite3"
        connection = sqlite3.connect(db_path)
        try:
            connection.execute("PRAGMA journal_mode=OFF")
            connection.execute("PRAGMA synchronous=OFF")
            connection.execute(
                "CREATE TABLE timestamps (time_ns INTEGER PRIMARY KEY, occurrences INTEGER NOT NULL)"
            )

            for chunk in pd.read_csv(
                source,
                usecols=columns,
                chunksize=chunksize,
                on_bad_lines="error",
            ):
                chunk_count += 1
                row_count += len(chunk)

                timestamps = pd.to_datetime(chunk[timestamp_col], errors="coerce", utc=True)
                invalid_timestamp_rows += int(timestamps.isna().sum())
                valid_timestamps = timestamps.dropna()
                if len(valid_timestamps):
                    if previous_timestamp is not None:
                        out_of_order_steps += int(valid_timestamps.iloc[0] < previous_timestamp)
                    if len(valid_timestamps) > 1:
                        out_of_order_steps += int(
                            (valid_timestamps.diff().dropna() < pd.Timedelta(0)).sum()
                        )
                    previous_timestamp = valid_timestamps.iloc[-1]
                    # Pandas 3.x may use microsecond datetime resolution by default.
                    # Normalize explicitly because the interval arithmetic below is in nanoseconds.
                    time_ns = valid_timestamps.astype("datetime64[ns, UTC]").astype("int64").to_numpy(dtype=np.int64)
                    unique_times, counts = np.unique(time_ns, return_counts=True)
                    connection.executemany(
                        "INSERT INTO timestamps(time_ns, occurrences) VALUES (?, ?) "
                        "ON CONFLICT(time_ns) DO UPDATE SET occurrences = occurrences + excluded.occurrences",
                        ((int(ts), int(count)) for ts, count in zip(unique_times, counts)),
                    )

                numeric = chunk[numeric_names].apply(pd.to_numeric, errors="coerce")
                finite_mask = pd.DataFrame(
                    np.isfinite(numeric.to_numpy(dtype=np.float64)),
                    columns=numeric.columns,
                    index=numeric.index,
                )
                invalid_numeric_rows += int((~finite_mask).any(axis=1).sum())
                numeric = numeric.where(finite_mask)
                valid_numeric = numeric.dropna()
                if len(valid_numeric):
                    invalid = (
                        (valid_numeric[high_col] < valid_numeric[[open_col, close_col, low_col]].max(axis=1))
                        | (valid_numeric[low_col] > valid_numeric[[open_col, close_col, high_col]].min(axis=1))
                        | (valid_numeric[high_col] < valid_numeric[low_col])
                    )
                    invalid_ohlc_rows += int(invalid.sum())
                    for name in numeric_names:
                        accumulators[name].add(numeric[name])
                if volume_col:
                    valid_volume = numeric[volume_col].dropna()
                    negative_volume_rows += int((valid_volume < 0).sum())
                    zero_volume_rows += int((valid_volume == 0).sum())
                if actual_spread:
                    accumulators[actual_spread].add(chunk[actual_spread])

            connection.commit()
            duplicate_rows, duplicate_timestamps, unique_timestamps, minimum_ns, maximum_ns = connection.execute(
                "SELECT "
                "COALESCE(SUM(CASE WHEN occurrences > 1 THEN occurrences ELSE 0 END), 0), "
                "COALESCE(SUM(CASE WHEN occurrences > 1 THEN 1 ELSE 0 END), 0), "
                "COUNT(*), MIN(time_ns), MAX(time_ns) FROM timestamps"
            ).fetchone()

            gap_steps = irregular_steps = estimated_missing = 0
            largest_gap_ns = 0
            if interval is not None:
                interval_ns = int(interval.value)
                gap_steps, irregular_unique, largest_gap_ns, estimated_missing = connection.execute(
                    "WITH ordered AS ("
                    " SELECT time_ns - LAG(time_ns) OVER (ORDER BY time_ns) AS delta "
                    " FROM timestamps"
                    ") "
                    "SELECT "
                    "COALESCE(SUM(CASE WHEN delta > ? THEN 1 ELSE 0 END), 0), "
                    "COALESCE(SUM(CASE WHEN delta != ? THEN 1 ELSE 0 END), 0), "
                    "COALESCE(MAX(delta), 0), "
                    "COALESCE(SUM(CASE WHEN delta > ? THEN CAST((delta + ? - 1) / ? AS INTEGER) - 1 ELSE 0 END), 0) "
                    "FROM ordered WHERE delta IS NOT NULL",
                    (interval_ns, interval_ns, interval_ns, interval_ns, interval_ns),
                ).fetchone()
                duplicate_extra_rows = int(duplicate_rows) - int(duplicate_timestamps)
                irregular_steps = int(irregular_unique) + duplicate_extra_rows

        finally:
            connection.close()

    errors: list[str] = []
    warnings: list[str] = []
    if row_count == 0:
        errors.append("CSV contains no data rows")
    if invalid_timestamp_rows:
        errors.append(f"Found {invalid_timestamp_rows} invalid or missing timestamps")
    if duplicate_rows:
        errors.append(f"Found {duplicate_rows} rows with duplicate timestamps")
    if out_of_order_steps:
        errors.append(f"Found {out_of_order_steps} timestamp steps that are not chronological")
    if invalid_numeric_rows:
        errors.append(f"Found {invalid_numeric_rows} rows with missing or non-numeric OHLCV values")
    if invalid_ohlc_rows:
        errors.append(f"Found {invalid_ohlc_rows} rows with inconsistent OHLC values")
    if negative_volume_rows:
        errors.append(f"Found {negative_volume_rows} rows with negative volume")
    if interval is not None:
        if gap_steps:
            warnings.append(
                f"Found {gap_steps} time gaps larger than {interval}; inspect market sessions and feed coverage"
            )
        if irregular_steps and not gap_steps:
            warnings.append(
                f"Found {irregular_steps} intervals different from {interval}; check timestamp convention"
            )

    metrics: dict[str, Any] = {
        "duplicate_timestamps": int(duplicate_rows),
        "duplicate_timestamp_values": int(duplicate_timestamps),
        "out_of_order_timestamps": int(out_of_order_steps),
        "invalid_timestamp_rows": int(invalid_timestamp_rows),
        "rows_with_invalid_numeric_values": int(invalid_numeric_rows),
        "invalid_ohlc_rows": int(invalid_ohlc_rows),
        "negative_volume_rows": int(negative_volume_rows) if volume_col else None,
    }
    if interval is not None:
        metrics.update(
            expected_interval=str(interval),
            gap_steps=int(gap_steps),
            irregular_steps=int(irregular_steps),
            estimated_missing_intervals=int(estimated_missing),
            largest_gap_seconds=float(largest_gap_ns / 1_000_000_000),
        )
    validation = DataValidationReport(
        rows=int(row_count),
        errors=tuple(errors[:MAX_ERROR_MESSAGES]),
        warnings=tuple(warnings[:MAX_ERROR_MESSAGES]),
        metrics=metrics,
    )

    def iso_utc(value: int | None) -> str | None:
        return pd.Timestamp(value, unit="ns", tz="UTC").isoformat() if value is not None else None

    profile: dict[str, Any] = {
        "rows": int(row_count),
        "valid_timestamp_rows": int(row_count - invalid_timestamp_rows),
        "invalid_timestamp_rows": int(invalid_timestamp_rows),
        "duplicate_timestamp_rows": int(duplicate_rows),
        "duplicate_timestamp_values": int(duplicate_timestamps),
        "out_of_order_steps": int(out_of_order_steps),
        "first_timestamp_utc": iso_utc(minimum_ns),
        "last_timestamp_utc": iso_utc(maximum_ns),
        "chunk_count": int(chunk_count),
        "chunk_size": int(chunksize),
        "profile_method": "chunked",
        "quantile_method": "bounded deterministic sample",
        "quantile_sample_size_limit": int(sample_size),
        "quantiles_are_approximate": any(
            accumulator.count > sample_size for accumulator in accumulators.values()
        ),
        "columns": list(header.columns),
    }

    for name in numeric_names:
        profile[f"{name}_stats"] = accumulators[name].basic_stats()
    if volume_col:
        profile["zero_volume_rows"] = int(zero_volume_rows)
        profile["negative_volume_rows"] = int(negative_volume_rows)

    if interval is not None:
        profile.update(
            expected_interval=str(interval),
            gap_steps=int(gap_steps),
            irregular_steps=int(irregular_steps),
            estimated_missing_intervals=int(estimated_missing),
            largest_gap_seconds=float(largest_gap_ns / 1_000_000_000),
        )

    if actual_spread:
        spread = accumulators[actual_spread]
        profile["spread_column"] = actual_spread
        profile["spread_stats"] = {
            "min": float(spread.minimum) if spread.count else None,
            "p50": spread.quantile(0.50),
            "p90": spread.quantile(0.90),
            "p95": spread.quantile(0.95),
            "p99": spread.quantile(0.99),
            "max": float(spread.maximum) if spread.count else None,
            "mean": float(spread.total / spread.count) if spread.count else None,
            "zero_rows": int(spread.zero_count),
            "negative_rows": int(spread.negative_count),
            "missing_rows": int(spread.missing_count),
            "quantiles_are_approximate": spread.count > sample_size,
            "sample_count": int(len(spread.samples)),
            "valid_values": int(spread.count),
        }
        if not spread.count:
            profile["spread_status"] = "COLUMN FOUND, BUT NO FINITE NUMERIC VALUES"
    else:
        profile["spread_column"] = None
        profile["spread_stats"] = None
        profile["spread_status"] = "NOT AVAILABLE — no recognized spread column"

    return validation, profile


def audit_mtf_csv(
    path: str | Path,
    *,
    decision_time_col: str,
    source_time_cols: Iterable[str],
    chunksize: int = DEFAULT_CHUNK_SIZE,
) -> DataValidationReport:
    """Check MTF availability timestamps in bounded-memory CSV chunks."""
    source_columns = list(source_time_cols)
    if chunksize <= 0:
        raise ValueError("chunksize must be a positive integer")
    required = [decision_time_col, *source_columns]
    header = pd.read_csv(path, nrows=0)
    missing = [name for name in required if name not in header.columns]
    if missing:
        return DataValidationReport(
            rows=0,
            errors=(f"Missing timestamp columns: {', '.join(missing)}",),
            warnings=(),
            metrics={"future_timestamp_violations": None},
        )

    rows = invalid_decisions = total_violations = 0
    invalid_sources: dict[str, int] = {name: 0 for name in source_columns}
    violations: dict[str, int] = {name: 0 for name in source_columns}
    for chunk in pd.read_csv(path, usecols=required, chunksize=chunksize, on_bad_lines="error"):
        rows += len(chunk)
        decisions = pd.to_datetime(chunk[decision_time_col], errors="coerce", utc=True)
        invalid_decisions += int(decisions.isna().sum())
        for column in source_columns:
            source = pd.to_datetime(chunk[column], errors="coerce", utc=True)
            invalid_sources[column] += int(source.isna().sum())
            count = int((source.notna() & decisions.notna() & (source > decisions)).sum())
            violations[column] += count
            total_violations += count

    errors: list[str] = []
    if rows == 0:
        errors.append("CSV contains no data rows")
    if invalid_decisions:
        errors.append(f"Found {invalid_decisions} invalid decision timestamps")
    for column in source_columns:
        if invalid_sources[column]:
            errors.append(f"Found {invalid_sources[column]} invalid timestamps in {column}")
        if violations[column]:
            errors.append(
                f"{column}: {violations[column]} rows use source data later than decision time"
            )

    metrics: dict[str, Any] = {
        f"invalid_timestamps_{decision_time_col}": int(invalid_decisions),
        "future_timestamp_violations": int(total_violations),
    }
    for column in source_columns:
        metrics[f"invalid_timestamps_{column}"] = int(invalid_sources[column])
        metrics[f"future_violations_{column}"] = int(violations[column])
    return DataValidationReport(
        rows=int(rows),
        errors=tuple(errors[:MAX_ERROR_MESSAGES]),
        warnings=(),
        metrics=metrics,
    )
