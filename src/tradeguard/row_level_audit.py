"""Actual row-level temporal split and label-window validation."""
from __future__ import annotations

import hashlib
import math
import sqlite3
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DEFAULT_CHUNKSIZE = 100_000


def _safe_dataset_path(root: Path, value: Any) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("dataset_csv must be a non-empty project-relative path")
    candidate = (root / value).resolve()
    try:
        candidate.relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError("dataset_csv must remain inside the selected project folder") from exc
    if not candidate.is_file():
        raise ValueError(f"Configured dataset CSV does not exist: {value}")
    return candidate


def _finite_minutes(value: Any, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite non-negative number") from exc
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{name} must be a finite non-negative number")
    return number


def _timestamp_series(values: pd.Series) -> tuple[pd.Series, np.ndarray]:
    parsed = pd.to_datetime(values, errors="coerce", utc=True)
    valid = parsed.notna().to_numpy()
    return parsed, valid


def _to_ns(parsed: pd.Series, mask: np.ndarray | None = None) -> np.ndarray:
    if mask is not None:
        parsed = parsed.iloc[np.flatnonzero(mask)]
    if parsed.empty:
        return np.empty(0, dtype=np.int64)
    return parsed.astype("datetime64[ns, UTC]").astype("int64").to_numpy(dtype=np.int64)


def audit_row_level_temporal_splits(
    project_folder: str | Path,
    config: dict[str, Any],
    *,
    chunksize: int = DEFAULT_CHUNKSIZE,
    include_file_hash: bool = False,
) -> dict[str, Any]:
    """Audit the actual split labels in a CSV, not just declared date boundaries.

    Required settings: dataset_csv, timestamp_column, split_column.
    Optional settings: split_values, row_id_column, label_end_time_column,
    label_horizon_minutes or label_horizon_minutes_column, purge_minutes,
    embargo_minutes and embargo_after_splits.
    """
    settings = config.get("row_level_temporal_audit", config)
    if not isinstance(settings, dict):
        return {"status": "NOT RUN", "summary": "row_level_temporal_audit must be an object.", "checks": {}, "details": {}}
    if chunksize <= 0:
        raise ValueError("chunksize must be positive")

    root = Path(project_folder).expanduser().resolve()
    source = _safe_dataset_path(root, settings.get("dataset_csv"))
    timestamp_col = settings.get("timestamp_column")
    split_col = settings.get("split_column")
    if not isinstance(timestamp_col, str) or not timestamp_col:
        raise ValueError("timestamp_column must be provided")
    if not isinstance(split_col, str) or not split_col:
        raise ValueError("split_column must be provided")

    split_values = settings.get("split_values", {"train": "train", "validation": "validation", "test": "test"})
    if not isinstance(split_values, dict) or len(split_values) < 2:
        raise ValueError("split_values must map at least two split names to CSV values")
    split_names = list(split_values)
    normalized_values = [str(value) for value in split_values.values()]
    if len(set(normalized_values)) != len(normalized_values):
        raise ValueError("split_values must use a unique CSV label for each split")
    lookup = {str(value): name for name, value in split_values.items()}

    row_id_col = settings.get("row_id_column")
    label_end_col = settings.get("label_end_time_column")
    horizon_col = settings.get("label_horizon_minutes_column")
    fixed_horizon = settings.get("label_horizon_minutes")
    if horizon_col and fixed_horizon is not None:
        raise ValueError("Use label_horizon_minutes or label_horizon_minutes_column, not both")
    if fixed_horizon is not None:
        fixed_horizon = _finite_minutes(fixed_horizon, "label_horizon_minutes")
    purge_on = "purge_minutes" in settings
    embargo_on = "embargo_minutes" in settings
    purge = _finite_minutes(settings.get("purge_minutes", 0), "purge_minutes")
    embargo = _finite_minutes(settings.get("embargo_minutes", 0), "embargo_minutes")
    embargo_after = settings.get("embargo_after_splits", split_names[:-1])
    if not isinstance(embargo_after, list) or any(item not in split_names for item in embargo_after):
        raise ValueError("embargo_after_splits must contain configured split names")
    tolerance = _finite_minutes(settings.get("label_horizon_tolerance_seconds", 1.0), "label_horizon_tolerance_seconds")

    columns = [timestamp_col, split_col]
    for column in (row_id_col, label_end_col, horizon_col):
        if column:
            columns.append(column)
    header = pd.read_csv(source, nrows=0)
    missing = [column for column in columns if column not in header.columns]
    if missing:
        return {
            "status": "FAIL",
            "summary": "Configured row-level audit columns are missing.",
            "dataset": str(source.relative_to(root)),
            "checks": {"schema": "FAIL"},
            "details": {"missing_columns": missing, "available_columns": list(header.columns)},
        }

    metrics: dict[str, dict[str, Any]] = {
        name: {
            "rows": 0, "valid_timestamps": 0, "invalid_timestamps": 0,
            "min_timestamp_ns": None, "max_timestamp_ns": None, "max_label_end_ns": None,
            "invalid_label_end": 0, "label_end_before_decision": 0,
            "invalid_horizon": 0, "horizon_mismatch": 0,
        }
        for name in split_names
    }
    unknown_labels: dict[str, int] = {}
    missing_split_rows = 0
    missing_row_ids = 0
    row_count = 0
    chunk_count = 0
    source_stat_before = source.stat() if include_file_hash else None

    with tempfile.TemporaryDirectory(prefix="tradeguard-row-audit-") as temp_dir:
        db = sqlite3.connect(Path(temp_dir) / "row_audit.sqlite3")
        try:
            db.execute(
                "CREATE TABLE row_ids (row_id TEXT NOT NULL, split_name TEXT NOT NULL, occurrences INTEGER NOT NULL, "
                "PRIMARY KEY(row_id, split_name))"
            )
            db.execute(
                "CREATE TABLE split_timestamps (time_ns INTEGER NOT NULL, split_name TEXT NOT NULL, occurrences INTEGER NOT NULL, "
                "PRIMARY KEY(time_ns, split_name))"
            )
            for chunk in pd.read_csv(
                source,
                usecols=columns,
                chunksize=chunksize,
                on_bad_lines="error",
                dtype={column: "string" for column in (row_id_col, split_col) if column},
            ):
                chunk_count += 1
                row_count += len(chunk)
                split_series = chunk[split_col]
                mapped = split_series.astype("string").map(lookup)
                missing_mask = split_series.isna()
                missing_split_rows += int(missing_mask.sum())
                unknown_counts = split_series.astype("string")[mapped.isna() & ~missing_mask].value_counts()
                for raw_label, count in unknown_counts.items():
                    unknown_labels[str(raw_label)] = unknown_labels.get(str(raw_label), 0) + int(count)

                if row_id_col:
                    ids = chunk[row_id_col]
                    missing_row_ids += int(ids.isna().sum())
                    payload = [
                        (str(row_id), str(split_name))
                        for row_id, split_name in zip(ids, mapped)
                        if pd.notna(row_id) and pd.notna(split_name)
                    ]
                    db.executemany(
                        "INSERT INTO row_ids(row_id, split_name, occurrences) VALUES (?, ?, 1) "
                        "ON CONFLICT(row_id, split_name) DO UPDATE SET occurrences = occurrences + 1",
                        payload,
                    )

                decisions, decision_valid = _timestamp_series(chunk[timestamp_col])
                decision_ns = _to_ns(decisions, decision_valid)
                valid_positions = np.flatnonzero(decision_valid)
                valid_split_names = mapped.iloc[valid_positions]
                for split_name in split_names:
                    positions = np.flatnonzero((mapped == split_name).to_numpy())
                    rows = chunk.iloc[positions]
                    m = metrics[split_name]
                    m["rows"] += int(len(rows))
                    local_valid = decision_valid[positions]
                    m["invalid_timestamps"] += int((~local_valid).sum())
                    if not local_valid.any():
                        continue

                    local_decisions = decisions.iloc[positions]
                    valid_local_decisions = local_decisions.iloc[np.flatnonzero(local_valid)]
                    local_ns = _to_ns(valid_local_decisions)
                    m["valid_timestamps"] += int(len(local_ns))
                    local_min, local_max = int(local_ns.min()), int(local_ns.max())
                    m["min_timestamp_ns"] = local_min if m["min_timestamp_ns"] is None else min(m["min_timestamp_ns"], local_min)
                    m["max_timestamp_ns"] = local_max if m["max_timestamp_ns"] is None else max(m["max_timestamp_ns"], local_max)
                    db.executemany(
                        "INSERT INTO split_timestamps(time_ns, split_name, occurrences) VALUES (?, ?, 1) "
                        "ON CONFLICT(time_ns, split_name) DO UPDATE SET occurrences = occurrences + 1",
                        ((int(ts), split_name) for ts in local_ns),
                    )

                    row_label_end_ns: np.ndarray | None = None
                    if label_end_col:
                        label_end, label_end_valid = _timestamp_series(rows[label_end_col])
                        m["invalid_label_end"] += int((~label_end_valid & local_valid).sum())
                        both = label_end_valid & local_valid
                        if both.any():
                            local_end_ns = _to_ns(label_end, both)
                            local_decision_ns = _to_ns(local_decisions, both)
                            before = local_end_ns < local_decision_ns
                            m["label_end_before_decision"] += int(before.sum())
                            row_label_end_ns = local_end_ns[~before]

                    if horizon_col or fixed_horizon is not None:
                        if horizon_col:
                            horizons = pd.to_numeric(rows[horizon_col], errors="coerce").to_numpy(dtype=float)
                        else:
                            horizons = np.full(len(rows), float(fixed_horizon), dtype=float)
                        finite = np.isfinite(horizons) & (horizons >= 0)
                        m["invalid_horizon"] += int((~finite & local_valid).sum())
                        valid_horizon = finite & local_valid
                        if valid_horizon.any():
                            expected_end_ns = _to_ns(local_decisions, valid_horizon) + (
                                horizons[valid_horizon] * 60_000_000_000
                            ).astype(np.int64)
                            if row_label_end_ns is None:
                                row_label_end_ns = expected_end_ns
                            elif label_end_col:
                                actual_label_end, actual_valid = _timestamp_series(rows[label_end_col])
                                both_h = actual_valid & valid_horizon & local_valid
                                if both_h.any():
                                    actual_ns = _to_ns(actual_label_end, both_h)
                                    decision_h_ns = _to_ns(local_decisions, both_h)
                                    expected_h_ns = (horizons[both_h] * 60_000_000_000).astype(np.int64)
                                    actual_duration = actual_ns - decision_h_ns
                                    m["horizon_mismatch"] += int(
                                        (np.abs(actual_duration - expected_h_ns) > tolerance * 1_000_000_000).sum()
                                    )
                    if row_label_end_ns is not None and len(row_label_end_ns):
                        local_label_max = int(row_label_end_ns.max())
                        m["max_label_end_ns"] = (
                            local_label_max if m["max_label_end_ns"] is None
                            else max(m["max_label_end_ns"], local_label_max)
                        )
                if row_id_col:
                    db.commit()

            db.commit()
            duplicate_ids = int(db.execute(
                "SELECT COUNT(*) FROM (SELECT row_id FROM row_ids GROUP BY row_id HAVING SUM(occurrences) > 1)"
            ).fetchone()[0]) if row_id_col else None
            cross_split_ids = int(db.execute(
                "SELECT COUNT(*) FROM (SELECT row_id FROM row_ids GROUP BY row_id HAVING COUNT(DISTINCT split_name) > 1)"
            ).fetchone()[0]) if row_id_col else None
            timestamp_cross_split = int(db.execute(
                "SELECT COUNT(*) FROM (SELECT time_ns FROM split_timestamps GROUP BY time_ns HAVING COUNT(DISTINCT split_name) > 1)"
            ).fetchone()[0])
            row_id_digests_by_split: dict[str, str] = {}
            if row_id_col:
                for split_name in split_names:
                    identity_digest = hashlib.sha256()
                    for row_id, occurrences in db.execute(
                        "SELECT row_id, occurrences FROM row_ids WHERE split_name = ? ORDER BY row_id",
                        (split_name,),
                    ):
                        encoded_id = str(row_id).encode("utf-8")
                        identity_digest.update(len(encoded_id).to_bytes(8, "big"))
                        identity_digest.update(encoded_id)
                        identity_digest.update(int(occurrences).to_bytes(8, "big"))
                    row_id_digests_by_split[split_name] = identity_digest.hexdigest()
        finally:
            db.close()

    source_sha256: str | None = None
    source_size_bytes: int | None = None
    snapshot_stable: bool | None = None
    if include_file_hash:
        digest = hashlib.sha256()
        with source.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        source_sha256 = digest.hexdigest()
        source_stat_after = source.stat()
        source_size_bytes = int(source_stat_after.st_size)
        snapshot_stable = (
            source_stat_before is not None
            and source_stat_before.st_size == source_stat_after.st_size
            and source_stat_before.st_mtime_ns == source_stat_after.st_mtime_ns
        )

    checks: dict[str, str] = {}
    errors: list[str] = []
    warnings: list[str] = []
    if include_file_hash:
        checks["dataset_snapshot_stability"] = "PASS" if snapshot_stable else "FAIL"
        if not snapshot_stable:
            errors.append("Dataset changed while row-level audit was running; its row and hash evidence may not describe one stable snapshot.")
    if row_count == 0:
        errors.append("Dataset CSV contains no data rows.")
    if missing_split_rows:
        errors.append(f"{missing_split_rows} rows have a missing split label.")
    if unknown_labels:
        errors.append(f"Dataset contains unconfigured split labels: {unknown_labels}")
    for name in split_names:
        m = metrics[name]
        if m["rows"] == 0:
            errors.append(f"Configured split '{name}' has no rows.")
        if m["invalid_timestamps"]:
            errors.append(f"Split '{name}' contains {m['invalid_timestamps']} invalid timestamps.")
    checks["actual_row_assignment"] = "FAIL" if errors else "PASS"

    adjacent: list[dict[str, Any]] = []
    chronology_errors: list[str] = []
    purge_errors: list[str] = []
    embargo_errors: list[str] = []
    label_errors: list[str] = []
    for index, previous in enumerate(split_names[:-1]):
        following = split_names[index + 1]
        prev, next_ = metrics[previous], metrics[following]
        if prev["max_timestamp_ns"] is None or next_["min_timestamp_ns"] is None:
            continue
        gap_ns = int(next_["min_timestamp_ns"] - prev["max_timestamp_ns"])
        gap_minutes = gap_ns / 60_000_000_000
        record: dict[str, Any] = {
            "previous_split": previous, "next_split": following,
            "timestamp_gap_minutes": gap_minutes,
            "previous_max_timestamp_utc": pd.Timestamp(prev["max_timestamp_ns"], unit="ns", tz="UTC").isoformat(),
            "next_min_timestamp_utc": pd.Timestamp(next_["min_timestamp_ns"], unit="ns", tz="UTC").isoformat(),
        }
        if gap_ns <= 0:
            chronology_errors.append(f"{previous}/{following} timestamp ranges overlap or are not chronological.")
        purge_reference_ns = prev["max_label_end_ns"] or prev["max_timestamp_ns"]
        purge_gap_ns = int(next_["min_timestamp_ns"] - purge_reference_ns)
        record["purge_reference"] = "max_label_end" if prev["max_label_end_ns"] is not None else "max_decision_timestamp"
        record["purge_gap_minutes"] = purge_gap_ns / 60_000_000_000
        if purge_on and purge_gap_ns < int(purge * 60_000_000_000):
            purge_errors.append(f"{previous}/{following} purge gap {purge_gap_ns / 60_000_000_000:.6f}m is shorter than configured purge ({purge:.6f}m).")
        if embargo_on and previous in embargo_after and gap_minutes < embargo:
            embargo_errors.append(f"{previous}/{following} timestamp gap {gap_minutes:.6f}m is shorter than embargo {embargo:.6f}m.")
        if prev["max_label_end_ns"] is not None:
            label_gap_ns = int(next_["min_timestamp_ns"] - prev["max_label_end_ns"])
            record["label_end_gap_minutes"] = label_gap_ns / 60_000_000_000
            if label_gap_ns <= 0:
                label_errors.append(f"Labels from '{previous}' reach or cross the first decision timestamp in '{following}'.")
        adjacent.append(record)

    checks["chronological_row_ranges"] = "FAIL" if chronology_errors else (
        "PASS" if len(adjacent) == len(split_names) - 1 else "NOT RUN"
    )
    errors.extend(chronology_errors)
    if purge_on:
        checks["purge_gap"] = "FAIL" if purge_errors else (
            "PASS" if len(adjacent) == len(split_names) - 1 else "NOT RUN"
        )
        errors.extend(purge_errors)
    else:
        checks["purge_gap"] = "NOT RUN"
    if embargo_on:
        checks["embargo_gap"] = "FAIL" if embargo_errors else (
            "PASS" if len(adjacent) == len(split_names) - 1 else "NOT RUN"
        )
        errors.extend(embargo_errors)
    else:
        checks["embargo_gap"] = "NOT RUN"

    label_configured = bool(label_end_col or horizon_col or fixed_horizon is not None)
    if label_configured:
        for name, m in metrics.items():
            if m["invalid_label_end"]:
                label_errors.append(f"Split '{name}' has {m['invalid_label_end']} invalid label-end timestamps.")
            if m["label_end_before_decision"]:
                label_errors.append(f"Split '{name}' has {m['label_end_before_decision']} labels ending before decision time.")
            if m["invalid_horizon"]:
                label_errors.append(f"Split '{name}' has {m['invalid_horizon']} invalid label horizons.")
            if m["horizon_mismatch"]:
                label_errors.append(f"Split '{name}' has {m['horizon_mismatch']} label horizons that do not match configured duration.")
        errors.extend(label_errors)
        checks["label_horizon_and_boundary"] = "FAIL" if label_errors else "PASS"
    else:
        checks["label_horizon_and_boundary"] = "NOT RUN"
        warnings.append("No label-end timestamp or label horizon was configured; cross-split label overlap could not be tested.")

    if row_id_col:
        if missing_row_ids:
            errors.append(f"{missing_row_ids} rows have a missing row ID.")
        if cross_split_ids:
            errors.append(f"{cross_split_ids} row IDs occur in more than one split.")
        if duplicate_ids and not cross_split_ids:
            warnings.append(f"{duplicate_ids} row IDs are repeated within the same split.")
        checks["row_identity_overlap"] = "FAIL" if missing_row_ids or cross_split_ids else (
            "WARNING" if duplicate_ids else "PASS"
        )
    else:
        checks["row_identity_overlap"] = "NOT RUN"
        warnings.append("No row_id_column was configured; repeated-row identity could not be checked.")

    if timestamp_cross_split:
        errors.append(f"{timestamp_cross_split} timestamp values appear in more than one split.")
    checks["timestamp_overlap"] = "FAIL" if timestamp_cross_split else "PASS"

    for name, m in metrics.items():
        for key, output_key in (
            ("min_timestamp_ns", "min_timestamp_utc"),
            ("max_timestamp_ns", "max_timestamp_utc"),
            ("max_label_end_ns", "max_label_end_utc"),
        ):
            m[output_key] = (
                pd.Timestamp(m[key], unit="ns", tz="UTC").isoformat()
                if m[key] is not None else None
            )
            m.pop(key, None)

    status = "FAIL" if errors else (
        "WARNING" if warnings or any(value == "NOT RUN" for value in checks.values()) else "PASS"
    )
    return {
        "status": status,
        "summary": (
            "Actual row assignments or temporal boundaries contain violations."
            if status == "FAIL" else (
                "Row-level checks completed with scope limitations or checks not configured."
                if status == "WARNING" else
                "Configured row assignments, timestamp boundaries, label windows and gaps passed."
            )
        ),
        "dataset": str(source.relative_to(root)),
        "rows": int(row_count),
        "chunks": int(chunk_count),
        "file_sha256": source_sha256,
        "file_size_bytes": source_size_bytes,
        "dataset_snapshot_stable": snapshot_stable,
        "chunksize": int(chunksize),
        "split_order": split_names,
        "checks": checks,
        "split_metrics": metrics,
        "adjacent_split_gaps": adjacent,
        "errors": errors,
        "warnings": warnings,
        "unknown_split_labels": unknown_labels,
        "missing_split_rows": int(missing_split_rows),
        "duplicate_row_id_values": duplicate_ids,
        "cross_split_row_id_values": cross_split_ids,
        "row_id_digests_by_split": row_id_digests_by_split,
        "row_id_digest_algorithm": "sha256(sorted rows; uint64-BE ID byte length + UTF-8 ID + uint64-BE occurrence count)",
        "missing_row_ids": int(missing_row_ids),
        "timestamp_values_in_multiple_splits": int(timestamp_cross_split),
        "label_config": {
            "label_end_time_column": label_end_col,
            "label_horizon_minutes": fixed_horizon,
            "label_horizon_minutes_column": horizon_col,
            "label_horizon_tolerance_seconds": tolerance,
        },
        "gap_config": {
            "purge_minutes": purge if purge_on else None,
            "embargo_minutes": embargo if embargo_on else None,
            "embargo_after_splits": embargo_after if embargo_on else [],
        },
        "method": "chunked CSV scan with disk-backed exact row-ID and timestamp-overlap indexes",
        "scope_limit": (
            "This validates the configured split column and row-level timestamp/label metadata in this CSV. "
            "It does not prove training code consumed this exact file or that runtime preprocessing used only train rows."
        ),
    }
