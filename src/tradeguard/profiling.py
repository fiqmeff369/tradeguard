"""Dataset profiling helpers. Metrics describe observed data; they do not certify feed quality."""

from __future__ import annotations

import math
from typing import Any

import pandas as pd


def _column(columns: list[str], aliases: tuple[str, ...]) -> str | None:
    normal = {str(name).strip().lower().replace("_", "").replace(" ", ""): str(name) for name in columns}
    for alias in aliases:
        key = alias.replace("_", "").replace(" ", "").lower()
        if key in normal:
            return normal[key]
    return None


def profile_ohlcv(
    frame: pd.DataFrame,
    *,
    timestamp_col: str = "time",
    open_col: str = "open",
    high_col: str = "high",
    low_col: str = "low",
    close_col: str = "close",
    volume_col: str | None = "volume",
    spread_col: str | None = None,
    expected_interval: str | pd.Timedelta | None = None,
) -> dict[str, Any]:
    """Summarize coverage, price/volume distribution, gaps, and spread when present."""
    required = [timestamp_col, open_col, high_col, low_col, close_col]
    missing = [name for name in required if name not in frame.columns]
    if missing:
        raise ValueError(f"Cannot profile OHLCV; missing columns: {', '.join(missing)}")

    ts = pd.to_datetime(frame[timestamp_col], errors="coerce", utc=True)
    valid_ts = ts.dropna().sort_values()
    duplicates = int(ts.duplicated(keep=False).sum())
    out_of_order = int((ts.dropna().diff().dropna() < pd.Timedelta(0)).sum())
    metrics: dict[str, Any] = {
        "rows": int(len(frame)),
        "valid_timestamp_rows": int(ts.notna().sum()),
        "invalid_timestamp_rows": int(ts.isna().sum()),
        "duplicate_timestamp_rows": duplicates,
        "out_of_order_steps": out_of_order,
        "first_timestamp_utc": valid_ts.iloc[0].isoformat() if len(valid_ts) else None,
        "last_timestamp_utc": valid_ts.iloc[-1].isoformat() if len(valid_ts) else None,
        "columns": [str(c) for c in frame.columns],
    }

    numeric_cols = [open_col, high_col, low_col, close_col]
    if volume_col and volume_col in frame.columns:
        numeric_cols.append(volume_col)
    numeric = frame[numeric_cols].apply(pd.to_numeric, errors="coerce")
    for name in numeric_cols:
        values = numeric[name].dropna()
        metrics[f"{name}_stats"] = (
            {
                "min": float(values.min()),
                "max": float(values.max()),
                "mean": float(values.mean()),
                "median": float(values.median()),
            } if len(values) else None
        )

    if volume_col and volume_col in numeric:
        vol = numeric[volume_col].dropna()
        metrics["zero_volume_rows"] = int((vol == 0).sum())
        metrics["negative_volume_rows"] = int((vol < 0).sum())

    if expected_interval is not None and len(valid_ts) > 1:
        interval = pd.Timedelta(expected_interval)
        if interval <= pd.Timedelta(0):
            raise ValueError("expected_interval must be positive")
        deltas = valid_ts.diff().dropna()
        metrics["expected_interval"] = str(interval)
        metrics["gap_steps"] = int((deltas > interval).sum())
        metrics["irregular_steps"] = int((deltas != interval).sum())
        metrics["estimated_missing_intervals"] = int(
            sum(max(math.ceil(delta / interval) - 1, 0) for delta in deltas if delta > interval)
        )
        metrics["largest_gap_seconds"] = float(deltas.max().total_seconds())

    if spread_col is None:
        spread_col = _column(list(frame.columns), ("spread", "spread_points", "spread_price"))
    if spread_col and spread_col in frame.columns:
        spread = pd.to_numeric(frame[spread_col], errors="coerce").dropna()
        metrics["spread_column"] = spread_col
        metrics["spread_stats"] = (
            {
                "min": float(spread.min()),
                "p50": float(spread.quantile(0.50)),
                "p90": float(spread.quantile(0.90)),
                "p95": float(spread.quantile(0.95)),
                "p99": float(spread.quantile(0.99)),
                "max": float(spread.max()),
                "mean": float(spread.mean()),
                "zero_rows": int((spread == 0).sum()),
                "negative_rows": int((spread < 0).sum()),
                "missing_rows": int(len(frame) - len(spread)),
            } if len(spread) else None
        )
    else:
        metrics["spread_column"] = None
        metrics["spread_stats"] = None
        metrics["spread_status"] = "NOT AVAILABLE — no recognized spread column"

    return metrics
