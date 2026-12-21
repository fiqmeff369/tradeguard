"""Project-level discovery and one-click audit orchestration.

Only checks backed by the selected files are executed. Missing inputs are reported
as "not run" rather than being presented as a passing check.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import re
from typing import Any

import pandas as pd

from tradeguard.data import validate_mtf_alignment, validate_ohlcv
from tradeguard.onnx_tools import inspect_onnx

IGNORED_DIRS = {
    ".git", ".venv", "venv", "__pycache__", "node_modules", "build", "dist",
    ".pytest_cache", ".mypy_cache", ".ruff_cache", ".tox",
}
SUPPORTED_SUFFIXES = {".csv", ".onnx", ".pt", ".pth", ".ckpt", ".npz", ".json", ".yaml", ".yml"}
TIME_ALIASES = ("time", "timestamp", "datetime", "date", "bar_time", "candle_time")
OPEN_ALIASES = ("open", "o")
HIGH_ALIASES = ("high", "h")
LOW_ALIASES = ("low", "l")
CLOSE_ALIASES = ("close", "c")
VOLUME_ALIASES = ("volume", "tick_volume", "real_volume", "vol")
DECISION_ALIASES = ("decision_time", "decision_timestamp", "decision_datetime")
INTERVALS = {
    "m1": "1min", "1m": "1min", "m5": "5min", "5m": "5min",
    "m15": "15min", "15m": "15min", "m30": "30min", "30m": "30min",
    "h1": "1h", "1h": "1h", "h4": "4h", "4h": "4h", "d1": "1d", "1d": "1d",
}


def _normalise(name: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(name).strip().lower())


def _find_column(columns: list[str], aliases: tuple[str, ...]) -> str | None:
    by_normal = {_normalise(col): col for col in columns}
    for alias in aliases:
        if _normalise(alias) in by_normal:
            return by_normal[_normalise(alias)]
    return None


def infer_timeframe(path: Path) -> str | None:
    """Infer a common timeframe token from a filename without guessing otherwise."""
    stem = re.sub(r"[^a-z0-9]", "", path.stem.lower())
    tokens = sorted(INTERVALS, key=len, reverse=True)
    for token in tokens:
        if token in stem:
            return INTERVALS[token]
    return None


def inspect_csv(path: Path) -> dict[str, Any]:
    """Read only a small header/sample first and classify supported CSV layouts."""
    try:
        sample = pd.read_csv(path, nrows=5)
    except Exception as exc:
        return {"path": str(path), "kind": "CSV", "readable": False, "error": str(exc)}

    columns = [str(col) for col in sample.columns]
    timestamp = _find_column(columns, TIME_ALIASES)
    open_col = _find_column(columns, OPEN_ALIASES)
    high_col = _find_column(columns, HIGH_ALIASES)
    low_col = _find_column(columns, LOW_ALIASES)
    close_col = _find_column(columns, CLOSE_ALIASES)
    volume_col = _find_column(columns, VOLUME_ALIASES)
    decision_col = _find_column(columns, DECISION_ALIASES)
    availability_cols = [
        col for col in columns
        if col != decision_col and any(token in _normalise(col) for token in
            ("availableat", "availabletimestamp", "featureavailabletime", "availabilitytime", "closetime", "featureclosetime", "sourceclosetime"))
    ]

    is_ohlcv = all((timestamp, open_col, high_col, low_col, close_col))
    is_mtf = bool(decision_col and availability_cols)
    if is_ohlcv and is_mtf:
        kind = "OHLCV + MTF availability"
    elif is_ohlcv:
        kind = "OHLCV market data"
    elif is_mtf:
        kind = "MTF availability table"
    else:
        kind = "CSV (unclassified)"

    return {
        "path": str(path),
        "kind": kind,
        "readable": True,
        "rows_sampled": len(sample),
        "columns": columns,
        "mapping": {
            "timestamp": timestamp,
            "open": open_col,
            "high": high_col,
            "low": low_col,
            "close": close_col,
            "volume": volume_col,
            "decision_time": decision_col,
            "availability_columns": availability_cols,
        },
        "expected_interval": infer_timeframe(path),
    }


def scan_project(folder: str | Path) -> dict[str, Any]:
    """Discover files in a project folder while skipping common generated folders."""
    root = Path(folder).expanduser().resolve()
    if not root.exists() or not root.is_dir():
        raise ValueError(f"Project folder does not exist or is not a directory: {root}")

    files: list[Path] = []
    for path in root.rglob("*"):
        if any(part in IGNORED_DIRS for part in path.parts):
            continue
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES:
            files.append(path)
    files.sort(key=lambda item: (item.suffix.lower(), str(item).lower()))

    discovered: list[dict[str, Any]] = []
    for path in files:
        suffix = path.suffix.lower()
        relative = str(path.relative_to(root))
        if suffix == ".csv":
            item = inspect_csv(path)
            item["relative_path"] = relative
            item["size_bytes"] = path.stat().st_size
        else:
            type_map = {
                ".onnx": "ONNX model",
                ".pt": "PyTorch checkpoint",
                ".pth": "PyTorch checkpoint",
                ".ckpt": "Training checkpoint",
                ".npz": "NumPy tensor archive",
                ".json": "JSON configuration",
                ".yaml": "YAML configuration",
                ".yml": "YAML configuration",
            }
            item = {
                "path": str(path),
                "relative_path": relative,
                "kind": type_map[suffix],
                "readable": True,
                "size_bytes": path.stat().st_size,
            }
        discovered.append(item)

    counts: dict[str, int] = {}
    for item in discovered:
        counts[item["kind"]] = counts.get(item["kind"], 0) + 1

    return {
        "project_path": str(root),
        "project_name": root.name,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "files": discovered,
        "counts": counts,
        "total_files": len(discovered),
    }


def run_quick_audit(folder: str | Path) -> dict[str, Any]:
    """Run only supported, evidence-backed checks for all detected project files."""
    scan = scan_project(folder)
    root = Path(scan["project_path"])
    results: list[dict[str, Any]] = []
    csv_count = 0
    onnx_count = 0
    checkpoint_count = 0

    for item in scan["files"]:
        path = Path(item["path"])
        kind = item["kind"]

        if path.suffix.lower() == ".csv":
            if not item.get("readable"):
                results.append({
                    "file": item["relative_path"], "check": "CSV file discovery",
                    "status": "FAIL", "summary": "CSV cannot be read.",
                    "details": {"error": item.get("error", "Unknown CSV read error")},
                })
                continue

            mapping = item.get("mapping", {})
            try:
                frame = pd.read_csv(path)
            except Exception as exc:
                results.append({
                    "file": item["relative_path"], "check": "CSV file read",
                    "status": "FAIL", "summary": "CSV could not be loaded for audit.",
                    "details": {"error": str(exc)},
                })
                continue

            if all(mapping.get(key) for key in ("timestamp", "open", "high", "low", "close")):
                csv_count += 1
                report = validate_ohlcv(
                    frame,
                    timestamp_col=mapping["timestamp"],
                    open_col=mapping["open"],
                    high_col=mapping["high"],
                    low_col=mapping["low"],
                    close_col=mapping["close"],
                    volume_col=mapping.get("volume"),
                    expected_interval=item.get("expected_interval"),
                )
                status = "FAIL" if report.errors else ("WARNING" if report.warnings else "PASS")
                if report.errors:
                    summary = "Candle data contains issues that need attention."
                elif report.warnings:
                    summary = "Candle structure passed, but time gaps or irregular intervals need review."
                else:
                    summary = "Selected OHLCV checks passed."
                results.append({
                    "file": item["relative_path"], "check": "OHLCV integrity",
                    "status": status, "summary": summary, "details": report.to_dict(),
                })

            if mapping.get("decision_time") and mapping.get("availability_columns"):
                mtf = validate_mtf_alignment(
                    frame,
                    decision_time_col=mapping["decision_time"],
                    source_time_cols=mapping["availability_columns"],
                )
                status = "FAIL" if mtf.errors else "PASS"
                results.append({
                    "file": item["relative_path"], "check": "MTF timestamp availability",
                    "status": status,
                    "summary": (
                        "Some timeframe features are timestamped after the decision time."
                        if mtf.errors else
                        "No future-dated source timestamps were found in the selected availability columns."
                    ),
                    "details": mtf.to_dict(),
                })

            if not all(mapping.get(key) for key in ("timestamp", "open", "high", "low", "close")) and not (
                mapping.get("decision_time") and mapping.get("availability_columns")
            ):
                results.append({
                    "file": item["relative_path"], "check": "CSV classification",
                    "status": "NOT RUN",
                    "summary": "The CSV was found, but it does not match a supported OHLCV or MTF timestamp layout.",
                    "details": {"columns": item.get("columns", [])},
                })

        elif path.suffix.lower() == ".onnx":
            onnx_count += 1
            try:
                info = inspect_onnx(str(path))
                results.append({
                    "file": item["relative_path"], "check": "ONNX graph inspection",
                    "status": "PASS",
                    "summary": "ONNX graph is readable and passes the ONNX structural checker. Runtime parity is not established.",
                    "details": info,
                })
            except Exception as exc:
                results.append({
                    "file": item["relative_path"], "check": "ONNX graph inspection",
                    "status": "FAIL",
                    "summary": "ONNX model could not be inspected.",
                    "details": {"error": str(exc)},
                })

        elif path.suffix.lower() in {".pt", ".pth", ".ckpt"}:
            checkpoint_count += 1
            results.append({
                "file": item["relative_path"], "check": "Checkpoint discovery",
                "status": "NOT RUN",
                "summary": "A PyTorch/training checkpoint was found. Weight loading and PyTorch-to-ONNX parity are not automated in this version.",
                "details": {"size_bytes": item.get("size_bytes")},
            })

        elif path.suffix.lower() == ".npz":
            results.append({
                "file": item["relative_path"], "check": "Tensor archive discovery",
                "status": "NOT RUN",
                "summary": "A NumPy tensor archive was found. Its role and preprocessing must be matched to a model before inference testing.",
                "details": {"size_bytes": item.get("size_bytes")},
            })

    if not scan["files"]:
        results.append({
            "file": ".", "check": "Project discovery", "status": "NOT RUN",
            "summary": "No supported CSV, ONNX, checkpoint or configuration files were found.",
            "details": {},
        })
    elif not results:
        results.append({
            "file": ".", "check": "Audit availability", "status": "NOT RUN",
            "summary": "Files were discovered, but none had a layout that this version can audit automatically.",
            "details": {"detected_file_types": scan["counts"]},
        })

    counts = {key: sum(1 for item in results if item["status"] == key)
              for key in ("PASS", "WARNING", "FAIL", "NOT RUN")}
    return {
        "tool": "TradeGuard Studio",
        "audit_version": "0.3.0",
        "project_name": scan["project_name"],
        "project_path": scan["project_path"],
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "discovery": {
            "files_found": scan["total_files"],
            "file_types": scan["counts"],
            "ohlcv_files_checked": csv_count,
            "onnx_models_inspected": onnx_count,
            "checkpoints_found": checkpoint_count,
        },
        "summary": counts,
        "overall_status": ("FAIL" if counts["FAIL"] else ("WARNING" if counts["WARNING"] else ("REVIEW" if counts["NOT RUN"] else "PASS"))),
        "results": results,
        "limitations": [
            "A timestamp check does not prove indicator, label, scaling or feature-generation code is free from look-ahead leakage.",
            "ONNX graph inspection does not prove PyTorch/ONNX/MT5 numerical parity.",
            "Execution costs are not estimated without explicit broker/symbol assumptions and entry/exit quotes.",
            "PyTorch checkpoints are discovered but not loaded or compared automatically.",
        ],
    }
