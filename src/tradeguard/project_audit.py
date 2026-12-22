"""Project-level discovery and one-click audit orchestration.

Only checks backed by the selected files are executed. Missing inputs are reported
as "not run" rather than being presented as a passing check.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import json
import math
import re
from typing import Any

import numpy as np
import pandas as pd

from tradeguard.data import validate_mtf_alignment, validate_ohlcv
from tradeguard.execution_audit import audit_execution_scenarios
from tradeguard.leakage import scan_python_project, validate_temporal_splits
from tradeguard.onnx_tools import inspect_onnx, run_onnx
from tradeguard.profiling import profile_ohlcv

IGNORED_DIRS = {
    ".git", ".venv", "venv", "__pycache__", "node_modules", "build", "dist",
    ".pytest_cache", ".mypy_cache", ".ruff_cache", ".tox",
}
SUPPORTED_SUFFIXES = {".csv", ".onnx", ".pt", ".pth", ".ckpt", ".npz", ".json", ".yaml", ".yml", ".py"}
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
                ".py": "Python source file",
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



def _onnx_runtime_smoke(path: Path, info: dict[str, Any]) -> dict[str, Any]:
    """Run a bounded zero-input smoke test only when every input shape is static."""
    dtype_map = {
        "FLOAT": np.float32, "DOUBLE": np.float64, "FLOAT16": np.float16,
        "INT64": np.int64, "INT32": np.int32, "INT16": np.int16,
        "INT8": np.int8, "UINT8": np.uint8, "BOOL": np.bool_,
    }
    feed: dict[str, np.ndarray] = {}
    total_elements = 0
    for spec in info.get("inputs", []):
        shape = spec.get("shape", [])
        dtype = dtype_map.get(spec.get("dtype"))
        if dtype is None or any(not isinstance(dim, int) or dim <= 0 for dim in shape):
            return {
                "status": "NOT RUN",
                "summary": "Synthetic runtime test needs supported numeric input types and fully static positive input dimensions.",
                "details": {"input": spec},
            }
        count = math.prod(shape) if shape else 1
        total_elements += count
        if total_elements > 1_000_000:
            return {
                "status": "NOT RUN",
                "summary": "Synthetic runtime test skipped because the static input tensor size exceeds the safety limit.",
                "details": {"total_input_elements": total_elements, "limit": 1_000_000},
            }
        feed[spec["name"]] = np.zeros(shape, dtype=dtype)
    try:
        outputs = run_onnx(str(path), feed)
    except RuntimeError as exc:
        if "Install ONNX support" in str(exc):
            return {"status": "NOT RUN", "summary": str(exc), "details": {}}
        return {"status": "FAIL", "summary": "ONNX Runtime could not execute the synthetic input.", "details": {"error": str(exc)}}
    except Exception as exc:
        return {"status": "FAIL", "summary": "ONNX Runtime failed on the synthetic input.", "details": {"error": str(exc)}}
    non_finite = []
    non_numeric = []
    for name, value in outputs.items():
        array = np.asarray(value)
        if np.issubdtype(array.dtype, np.number):
            if not np.isfinite(array).all():
                non_finite.append(name)
        elif not np.issubdtype(array.dtype, np.bool_):
            non_numeric.append(name)
    if non_numeric or not outputs:
        return {
            "status": "NOT RUN",
            "summary": "Runtime executed, but the smoke test could not assess numeric output stability for every output.",
            "details": {"non_numeric_outputs": non_numeric, "output_names": list(outputs)},
        }
    if non_finite:
        return {
            "status": "FAIL",
            "summary": "ONNX Runtime produced NaN or infinite values for a synthetic zero input.",
            "details": {"non_finite_outputs": non_finite, "output_shapes": {k: list(v.shape) for k, v in outputs.items()}},
        }
    return {
        "status": "PASS",
        "summary": "ONNX Runtime executed a synthetic zero-input smoke test and numeric outputs were finite. This is not parity validation.",
        "details": {"output_shapes": {k: list(v.shape) for k, v in outputs.items()}, "synthetic_input": "all zeros"},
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
                profile = profile_ohlcv(
                    frame,
                    timestamp_col=mapping["timestamp"],
                    open_col=mapping["open"],
                    high_col=mapping["high"],
                    low_col=mapping["low"],
                    close_col=mapping["close"],
                    volume_col=mapping.get("volume"),
                    expected_interval=item.get("expected_interval"),
                )
                results.append({
                    "file": item["relative_path"], "check": "Dataset profile",
                    "status": "PASS",
                    "summary": "Descriptive dataset profile generated; metrics are not a data-quality guarantee.",
                    "details": profile,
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
                    "summary": "ONNX graph is readable and passes the ONNX structural checker. This does not establish runtime parity.",
                    "details": info,
                })
                smoke = _onnx_runtime_smoke(path, info)
                results.append({
                    "file": item["relative_path"], "check": "ONNX synthetic runtime smoke test",
                    "status": smoke["status"], "summary": smoke["summary"],
                    "details": smoke.get("details", {}),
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

    python_files = [item["path"] for item in scan["files"] if Path(item["path"]).suffix.lower() == ".py"]
    if python_files:
        leakage = scan_python_project(root)
        results.append({
            "file": "Python source files", "check": "Training pipeline leakage heuristics",
            "status": "WARNING" if leakage["finding_count"] or leakage["scan_truncated"] or leakage["unreadable_files"] else "NOT RUN",
            "summary": (
                "Potentially risky code patterns were found; inspect each finding. They may be intentional label logic."
                if leakage["finding_count"] else
                "No configured heuristic matched (or scan limits applied). This is not proof that the pipeline is leakage-free."
            ),
            "details": leakage,
        })

    for item in scan["files"]:
        config_path = Path(item["path"])
        if config_path.name.lower() != "tradeguard_audit.json":
            continue
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
            if not isinstance(config, dict):
                raise ValueError("The top-level JSON value must be an object")
            if "temporal_splits" in config:
                split_report = validate_temporal_splits(config)
                results.append({
                    "file": item["relative_path"], "check": "Temporal train/validation/test split",
                    "status": split_report["status"], "summary": split_report["summary"],
                    "details": split_report["details"],
                })
            execution = audit_execution_scenarios(config)
            if "execution_scenarios" in config:
                results.append({
                "file": item["relative_path"], "check": "Execution scenario validation",
                "status": execution["status"], "summary": execution["summary"],
                "details": execution,
            })
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            results.append({
                "file": item["relative_path"], "check": "Execution audit configuration",
                "status": "FAIL", "summary": "TradeGuard audit configuration could not be read as valid JSON.",
                "details": {"error": str(exc)},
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
        "audit_version": "0.4.0",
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
            "Leakage source scanning is heuristic: no findings do not prove feature, label, scaler or split logic is safe.",
            "Synthetic ONNX smoke tests are not representative-input tests and do not prove PyTorch/ONNX/MT5 numerical parity.",
            "Execution scenarios are estimates from user-supplied assumptions, not broker fills or a tick-level backtest.",
            "PyTorch checkpoints are discovered but not loaded or compared automatically.",
        ],
    }
