"""Project-level discovery and one-click audit orchestration.

Only checks backed by the selected files are executed. Missing inputs are reported
as "not run" rather than being presented as a passing check.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
import json
import math
import os
import platform
import re
import sys
import uuid

import numpy as np
import pandas as pd

from tradeguard.execution_audit import audit_execution_scenarios
from tradeguard.leakage import scan_python_project, validate_temporal_splits
from tradeguard.pipeline_analyzer import analyze_pipeline_project
from tradeguard.row_level_audit import audit_row_level_temporal_splits
from tradeguard.dataset_manifest import audit_dataset_manifest
from tradeguard.training import audit_training_manifest
from tradeguard.dataset_formats import (
    get_dataset_format_adapter,
    inspect_dataset_file,
    registered_dataset_extensions,
)
from tradeguard.onnx_tools import inspect_onnx, run_onnx
from tradeguard.streaming import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_SAMPLE_SIZE,
    audit_mtf_csv,
    audit_ohlcv_csv,
)

IGNORED_DIRS = {
    ".git", ".venv", "venv", "__pycache__", "node_modules", "build", "dist",
    ".pytest_cache", ".mypy_cache", ".ruff_cache", ".tox",
}
SUPPORTED_SUFFIXES = {
    ".csv", ".onnx", ".pt", ".pth", ".ckpt", ".npz", ".json",
    ".jsonl", ".ndjson", ".parquet", ".pq", ".feather", ".arrow", ".ipc",
    ".yaml", ".yml", ".py", ".ipynb",
}
MAX_DISCOVERED_FILES = 20_000
AUDIT_VERSION = "0.8.0"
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
    spread_col = _find_column(columns, ("spread", "spread_points", "spread_price", "spreadpoints", "spreadinpoints"))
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
            "spread": spread_col,
            "decision_time": decision_col,
            "availability_columns": availability_cols,
        },
        "expected_interval": infer_timeframe(path),
    }


def scan_project(folder: str | Path, *, max_files: int = MAX_DISCOVERED_FILES) -> dict[str, Any]:
    """Discover supported files without traversing ignored folders or following symlinks."""
    root = Path(folder).expanduser().resolve()
    if not root.exists() or not root.is_dir():
        raise ValueError(f"Project folder does not exist or is not a directory: {root}")
    if max_files <= 0:
        raise ValueError("max_files must be a positive integer")

    files: list[Path] = []
    scan_truncated = False
    walk_errors: list[dict[str, str]] = []

    def on_walk_error(error: OSError) -> None:
        walk_errors.append({"path": str(getattr(error, "filename", "") or root), "error": str(error)})

    supported_suffixes = SUPPORTED_SUFFIXES | set(registered_dataset_extensions())
    for current, dirnames, filenames in os.walk(root, topdown=True, followlinks=False, onerror=on_walk_error):
        base = Path(current)
        dirnames[:] = sorted(
            name for name in dirnames
            if name not in IGNORED_DIRS and not (base / name).is_symlink()
        )
        for filename in sorted(filenames):
            path = base / filename
            if path.is_symlink() or path.suffix.lower() not in supported_suffixes:
                continue
            try:
                stat = path.stat()
            except OSError as exc:
                walk_errors.append({"path": str(path), "error": str(exc)})
                continue
            files.append(path)
            if len(files) > max_files:
                files.pop()
                scan_truncated = True
                break
        if scan_truncated:
            break

    files.sort(key=lambda item: (item.suffix.lower(), str(item).lower()))
    discovered: list[dict[str, Any]] = []
    for path in files:
        suffix = path.suffix.lower()
        relative = str(path.relative_to(root))
        try:
            stat = path.stat()
            size_bytes = int(stat.st_size)
        except OSError as exc:
            discovered.append({
                "path": str(path), "relative_path": relative, "kind": "Unreadable file",
                "readable": False, "error": str(exc), "size_bytes": None,
            })
            continue

        if suffix == ".csv":
            item = inspect_csv(path)
            item["relative_path"] = relative
            item["size_bytes"] = size_bytes
            item["modified_at_utc"] = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat()
        else:
            type_map = {
                ".onnx": "ONNX model",
                ".pt": "PyTorch checkpoint",
                ".pth": "PyTorch checkpoint",
                ".ckpt": "Training checkpoint",
                ".npz": "NumPy tensor archive",
                ".jsonl": "JSON Lines dataset",
                ".ndjson": "JSON Lines dataset",
                ".parquet": "Parquet dataset",
                ".pq": "Parquet dataset",
                ".feather": "Feather dataset",
                ".arrow": "Arrow IPC dataset",
                ".ipc": "Arrow IPC dataset",
                ".json": "JSON configuration",
                ".yaml": "YAML configuration",
                ".yml": "YAML configuration",
                ".py": "Python source file",
                ".ipynb": "Jupyter notebook",
            }
            for extension in registered_dataset_extensions():
                try:
                    adapter = get_dataset_format_adapter(path=Path(f"dataset{extension}"))
                    type_map.setdefault(extension, f"{adapter.format_name} dataset")
                except Exception:
                    continue
            item = {
                "path": str(path),
                "relative_path": relative,
                "kind": type_map[suffix],
                "readable": True,
                "size_bytes": size_bytes,
                "modified_at_utc": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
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
        "scan_truncated": scan_truncated,
        "max_discovered_files": max_files,
        "walk_errors": walk_errors,
    }


def _file_evidence(
    path: Path,
    root: Path,
    discovered: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Attach source identity metadata and detect changes since initial discovery."""
    try:
        stat = path.stat()
        current_size = int(stat.st_size)
        current_mtime = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat()
        evidence = {
            "relative_path": str(path.relative_to(root)),
            "size_bytes": current_size,
            "modified_at_utc": current_mtime,
            "sha256": None,
            "sha256_status": "NOT COMPUTED — hashing is intentionally disabled in this release",
        }
        if discovered is not None:
            discovered_size = discovered.get("size_bytes")
            discovered_mtime = discovered.get("modified_at_utc")
            evidence["discovered_size_bytes"] = discovered_size
            evidence["discovered_modified_at_utc"] = discovered_mtime
            evidence["source_changed_since_discovery"] = (
                discovered_size != current_size or discovered_mtime != current_mtime
            )
        return evidence
    except OSError as exc:
        return {
            "relative_path": str(path),
            "size_bytes": None,
            "modified_at_utc": None,
            "sha256": None,
            "metadata_error": str(exc),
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


def run_quick_audit(
    folder: str | Path,
    *,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    max_files: int = MAX_DISCOVERED_FILES,
    csv_chunksize: int = DEFAULT_CHUNK_SIZE,
    quantile_sample_size: int = DEFAULT_SAMPLE_SIZE,
) -> dict[str, Any]:
    """Run evidence-backed project checks with bounded-memory CSV processing."""
    if csv_chunksize <= 0:
        raise ValueError("csv_chunksize must be a positive integer")
    if quantile_sample_size <= 0:
        raise ValueError("quantile_sample_size must be a positive integer")
    if max_files <= 0:
        raise ValueError("max_files must be a positive integer")
    started_at = datetime.now(timezone.utc)
    run_id = str(uuid.uuid4())
    scan = scan_project(folder, max_files=max_files)
    root = Path(scan["project_path"])
    dataset_format_options: dict[str, Any] = {}
    audit_config_path = root / "tradeguard_audit.json"
    if audit_config_path.is_file():
        try:
            preliminary_config = json.loads(audit_config_path.read_text(encoding="utf-8"))
            if isinstance(preliminary_config, dict):
                configured_options = preliminary_config.get("dataset_format_options", {})
                if isinstance(configured_options, dict):
                    dataset_format_options = configured_options
        except (OSError, json.JSONDecodeError):
            # The configuration is reported by the regular configuration audit below.
            dataset_format_options = {}
    results: list[dict[str, Any]] = []
    inventory = {entry["path"]: entry for entry in scan["files"]}
    csv_count = 0
    onnx_count = 0
    checkpoint_count = 0
    total_files = len(scan["files"])

    def emit_progress(completed: int, phase: str, current_file: str | None = None) -> None:
        if progress_callback is None:
            return
        payload = {
            "run_id": run_id,
            "phase": phase,
            "completed": completed,
            "total": total_files,
            "current_file": current_file,
        }
        try:
            progress_callback(payload)
        except Exception:
            # UI callbacks must never invalidate an otherwise valid audit.
            pass

    def add_result(
        *,
        file: str,
        check: str,
        status: str,
        summary: str,
        details: dict[str, Any] | None = None,
        source_path: Path | None = None,
        extra_evidence: dict[str, Any] | None = None,
    ) -> None:
        item: dict[str, Any] = {
            "file": file,
            "check": check,
            "status": status,
            "summary": summary,
            "details": details or {},
        }
        if source_path is not None:
            item["evidence"] = {
                "source": _file_evidence(source_path, root, inventory.get(str(source_path)))
            }
        if extra_evidence:
            item.setdefault("evidence", {}).update(extra_evidence)
        results.append(item)

    emit_progress(0, "audit_started")
    for index, item in enumerate(scan["files"], start=1):
        path = Path(item["path"])
        kind = item["kind"]
        relative = item["relative_path"]
        emit_progress(index - 1, "auditing_file", relative)

        if path.suffix.lower() == ".csv":
            if not item.get("readable"):
                add_result(
                    file=relative, check="CSV file discovery", status="FAIL",
                    summary="CSV header could not be read; no data checks were attempted.",
                    details={"error": item.get("error", "Unknown CSV read error")},
                    source_path=path,
                )
                emit_progress(index, "file_complete", relative)
                continue

            mapping = item.get("mapping", {})
            is_ohlcv = all(mapping.get(key) for key in ("timestamp", "open", "high", "low", "close"))
            is_mtf = bool(mapping.get("decision_time") and mapping.get("availability_columns"))

            if is_ohlcv:
                csv_count += 1
                try:
                    report, profile = audit_ohlcv_csv(
                        path,
                        timestamp_col=mapping["timestamp"],
                        open_col=mapping["open"],
                        high_col=mapping["high"],
                        low_col=mapping["low"],
                        close_col=mapping["close"],
                        volume_col=mapping.get("volume"),
                        spread_col=mapping.get("spread"),
                        expected_interval=item.get("expected_interval"),
                        chunksize=csv_chunksize,
                        sample_size=quantile_sample_size,
                    )
                    status = "FAIL" if report.errors else ("WARNING" if report.warnings else "PASS")
                    summary = (
                        "Candle data contains structural issues."
                        if report.errors else (
                            "Candle structure passed, but time gaps or irregular intervals need review."
                            if report.warnings else
                            "Selected OHLCV integrity checks completed successfully."
                        )
                    )
                    add_result(
                        file=relative, check="OHLCV integrity", status=status,
                        summary=summary, details=report.to_dict(), source_path=path,
                    )
                    profile_status = "PASS"
                    add_result(
                        file=relative, check="Dataset profile", status=profile_status,
                        summary=(
                            "Dataset profile generated over every row. Counts, extrema and means are exact; "
                            "median and spread quantiles may be estimates from a bounded sample."
                        ),
                        details=profile, source_path=path,
                    )
                except Exception as exc:
                    add_result(
                        file=relative, check="CSV streaming analysis", status="FAIL",
                        summary="TradeGuard could not complete the chunked CSV analysis.",
                        details={"error_type": type(exc).__name__, "error": str(exc)},
                        source_path=path,
                    )
                    add_result(
                        file=relative, check="OHLCV integrity", status="NOT RUN",
                        summary="OHLCV validation did not complete because CSV streaming analysis failed.",
                        details={}, source_path=path,
                    )
                    add_result(
                        file=relative, check="Dataset profile", status="NOT RUN",
                        summary="Dataset profiling did not complete because CSV streaming analysis failed.",
                        details={}, source_path=path,
                    )

            if is_mtf:
                try:
                    mtf = audit_mtf_csv(
                        path,
                        decision_time_col=mapping["decision_time"],
                        source_time_cols=mapping["availability_columns"],
                        chunksize=csv_chunksize,
                    )
                    mtf_status = "FAIL" if mtf.errors else "PASS"
                    add_result(
                        file=relative, check="MTF timestamp availability", status=mtf_status,
                        summary=(
                            "Some timeframe features are invalid or timestamped after the decision time."
                            if mtf.errors else
                            "No future-dated source timestamps were found in the supplied availability columns."
                        ),
                        details=mtf.to_dict(), source_path=path,
                    )
                except Exception as exc:
                    add_result(
                        file=relative, check="MTF timestamp availability", status="NOT RUN",
                        summary="MTF timestamp validation could not complete for this CSV.",
                        details={"error_type": type(exc).__name__, "error": str(exc)},
                        source_path=path,
                    )

            if not is_ohlcv and not is_mtf:
                add_result(
                    file=relative, check="CSV classification", status="NOT RUN",
                    summary="The CSV was found, but it does not match a supported OHLCV or MTF timestamp layout.",
                    details={"columns": item.get("columns", [])}, source_path=path,
                )

        elif path.suffix.lower() == ".onnx":
            onnx_count += 1
            try:
                info = inspect_onnx(str(path))
                add_result(
                    file=relative, check="ONNX graph inspection", status="PASS",
                    summary="ONNX graph is readable and passes the ONNX structural checker. This does not establish runtime parity.",
                    details=info, source_path=path,
                )
                smoke = _onnx_runtime_smoke(path, info)
                add_result(
                    file=relative, check="ONNX synthetic runtime smoke test",
                    status=smoke["status"], summary=smoke["summary"],
                    details=smoke.get("details", {}), source_path=path,
                )
            except Exception as exc:
                add_result(
                    file=relative, check="ONNX graph inspection", status="FAIL",
                    summary="ONNX model could not be inspected.",
                    details={"error_type": type(exc).__name__, "error": str(exc)},
                    source_path=path,
                )

        elif path.suffix.lower() in {".pt", ".pth", ".ckpt"}:
            checkpoint_count += 1
            add_result(
                file=relative, check="Checkpoint discovery", status="NOT RUN",
                summary="A PyTorch/training checkpoint was found. Weight loading and PyTorch-to-ONNX parity are not automated in this version.",
                details={"size_bytes": item.get("size_bytes")}, source_path=path,
            )

        elif path.suffix.lower() == ".npz":
            add_result(
                file=relative, check="Tensor archive discovery", status="NOT RUN",
                summary="A NumPy tensor archive was found. Its role and preprocessing must be matched to a model before inference testing.",
                details={"size_bytes": item.get("size_bytes")}, source_path=path,
            )

        elif path.suffix.lower() in (set(registered_dataset_extensions()) - {".csv"}):
            try:
                format_options = dataset_format_options.get(
                    relative,
                    dataset_format_options.get(path.name, {}),
                )
                if not isinstance(format_options, dict):
                    raise ValueError(
                        f"dataset_format_options for {relative!r} must be a JSON object."
                    )
                source_info = inspect_dataset_file(path, options=format_options)
                add_result(
                    file=relative,
                    check="Dataset source-format inspection",
                    status="PASS",
                    summary=(
                        f"{source_info.format} metadata inspected successfully: "
                        f"{source_info.row_count:,} rows and {len(source_info.columns)} columns. "
                        "This is a structural source check, not model-training or label validation."
                    ),
                    details={
                        "format": source_info.format,
                        "row_count": source_info.row_count,
                        "columns": list(source_info.columns),
                        "adapter": "TradeGuard dataset format registry",
                    },
                    source_path=path,
                )
            except ImportError as exc:
                add_result(
                    file=relative,
                    check="Dataset source-format inspection",
                    status="NOT RUN",
                    summary="The optional dependency for this dataset format is not installed.",
                    details={"error_type": type(exc).__name__, "error": str(exc)},
                    source_path=path,
                )
            except Exception as exc:
                add_result(
                    file=relative,
                    check="Dataset source-format inspection",
                    status="FAIL",
                    summary="The dataset source adapter could not inspect this file.",
                    details={"error_type": type(exc).__name__, "error": str(exc)},
                    source_path=path,
                )

        elif path.suffix.lower() in {".yaml", ".yml"}:
            add_result(
                file=relative, check="YAML configuration discovery", status="NOT RUN",
                summary="YAML file was discovered, but configuration values are not interpreted in this release.",
                details={"size_bytes": item.get("size_bytes")}, source_path=path,
            )

        emit_progress(index, "file_complete", relative)

    python_files = [item for item in scan["files"] if Path(item["path"]).suffix.lower() == ".py"]
    notebook_files = [item for item in scan["files"] if Path(item["path"]).suffix.lower() == ".ipynb"]
    source_files = python_files + notebook_files
    if python_files:
        leakage = scan_python_project(root)
        add_result(
            file="Python source files", check="Training pipeline leakage heuristics",
            status="WARNING" if leakage["finding_count"] or leakage["scan_truncated"] or leakage["unreadable_files"] else "NOT RUN",
            summary=(
                "Potentially risky code patterns were found; inspect each finding. They may be intentional label logic."
                if leakage["finding_count"] else
                "No configured heuristic matched (or scan limits applied). This is not proof that the pipeline is leakage-free."
            ),
            details=leakage,
            extra_evidence={
                "source_files": [
                    _file_evidence(Path(entry["path"]), root, entry)
                    for entry in python_files[:500]
                ],
                "source_file_count": len(python_files),
            },
        )

    project_config: dict[str, Any] = {}
    for item in scan["files"]:
        config_path = Path(item["path"])
        if config_path.name.lower() != "tradeguard_audit.json":
            continue
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
            if not isinstance(config, dict):
                raise ValueError("The top-level JSON value must be an object")
            project_config = config
            if "temporal_splits" in config:
                split_report = validate_temporal_splits(config)
                add_result(
                    file=item["relative_path"], check="Temporal train/validation/test split",
                    status=split_report["status"], summary=split_report["summary"],
                    details=split_report["details"], source_path=config_path,
                )
            if "execution_scenarios" in config:
                execution = audit_execution_scenarios(config)
                add_result(
                    file=item["relative_path"], check="Execution scenario validation",
                    status=execution["status"], summary=execution["summary"],
                    details=execution, source_path=config_path,
                )
            row_audit = None
            if "row_level_temporal_audit" in config:
                row_audit = audit_row_level_temporal_splits(
                    root,
                    config,
                    chunksize=csv_chunksize,
                    include_file_hash="dataset_manifest_audit" in config,
                )
                add_result(
                    file=item["relative_path"], check="Actual row-level temporal integrity",
                    status=row_audit["status"], summary=row_audit["summary"],
                    details=row_audit, source_path=config_path,
                )
            if "dataset_manifest_audit" in config:
                manifest_report = audit_dataset_manifest(
                    root,
                    row_audit=row_audit,
                    row_config=config.get("row_level_temporal_audit"),
                    manifest_config=config.get("dataset_manifest_audit"),
                )
                add_result(
                    file=item["relative_path"], check="Training dataset manifest binding",
                    status=manifest_report["status"], summary=manifest_report["summary"],
                    details=manifest_report, source_path=config_path,
                )
            if "training_run_manifest_audit" in config:
                training_config = config.get("training_run_manifest_audit")
                if not isinstance(training_config, dict):
                    training_report = {
                        "status": "FAIL",
                        "summary": "training_run_manifest_audit must be a JSON object.",
                        "checks": {"configuration": "FAIL"},
                        "errors": ["Invalid training-run manifest audit configuration."],
                        "warnings": [],
                    }
                else:
                    training_report = audit_training_manifest(
                        root,
                        manifest_json=training_config.get(
                            "manifest_json",
                            "artifacts/tradeguard_training_manifest.json",
                        ),
                        expected_run_id=training_config.get("expected_run_id"),
                        require_completed=bool(training_config.get("require_completed", True)),
                    )
                add_result(
                    file=item["relative_path"], check="Training run reproducibility manifest",
                    status=training_report["status"], summary=training_report["summary"],
                    details=training_report, source_path=config_path,
                )
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            add_result(
                file=item["relative_path"], check="Project audit configuration", status="FAIL",
                summary="TradeGuard audit configuration or a configured dataset could not be validated.",
                details={"error_type": type(exc).__name__, "error": str(exc)},
                source_path=config_path,
            )

    if source_files:
        pipeline_config = project_config.get("pipeline_audit", {})
        if not isinstance(pipeline_config, dict):
            pipeline_config = {}
        target_column = pipeline_config.get("target_column")
        feature_columns = pipeline_config.get("feature_columns")
        if feature_columns is not None and not isinstance(feature_columns, list):
            feature_columns = None
        pipeline = analyze_pipeline_project(
            root,
            target_column=target_column if isinstance(target_column, str) else None,
            feature_columns=feature_columns,
        )
        add_result(
            file="Python and Jupyter source files",
            check="AST data-flow and preprocessing analysis",
            status=pipeline["status"],
            summary=pipeline["summary"],
            details=pipeline,
            extra_evidence={
                "source_files": [
                    _file_evidence(Path(entry["path"]), root, entry)
                    for entry in source_files[:500]
                ],
                "source_file_count": len(source_files),
            },
        )

    for entry in scan["files"]:
        source = Path(entry["path"])
        evidence = _file_evidence(source, root, entry)
        if evidence.get("source_changed_since_discovery"):
            add_result(
                file=entry["relative_path"], check="Source file stability", status="WARNING",
                summary="The source file size or modification time changed after discovery; results may not describe one stable file snapshot.",
                details={
                    "discovered_size_bytes": evidence.get("discovered_size_bytes"),
                    "current_size_bytes": evidence.get("size_bytes"),
                    "discovered_modified_at_utc": evidence.get("discovered_modified_at_utc"),
                    "current_modified_at_utc": evidence.get("modified_at_utc"),
                },
                source_path=source,
            )

    if scan["scan_truncated"]:
        add_result(
            file=".", check="Project discovery scope", status="NOT RUN",
            summary="The discovery limit was reached. Files beyond the configured limit were not inspected.",
            details={"max_discovered_files": scan["max_discovered_files"]},
        )
    if scan["walk_errors"]:
        add_result(
            file=".", check="Project folder access", status="WARNING",
            summary="Some project folders or files could not be read during discovery.",
            details={"errors": scan["walk_errors"][:MAX_DISCOVERED_FILES]},
        )

    if not scan["files"]:
        add_result(
            file=".", check="Project discovery", status="NOT RUN",
            summary="No supported CSV, ONNX, checkpoint or configuration files were found.",
            details={},
        )
    elif not results:
        add_result(
            file=".", check="Audit availability", status="NOT RUN",
            summary="Files were discovered, but none had a layout that this version can audit automatically.",
            details={"detected_file_types": scan["counts"]},
        )

    counts = {
        key: sum(1 for item in results if item["status"] == key)
        for key in ("PASS", "WARNING", "FAIL", "NOT RUN")
    }
    finished_at = datetime.now(timezone.utc)
    emit_progress(total_files, "audit_complete")
    return {
        "tool": "TradeGuard Studio",
        "audit_version": AUDIT_VERSION,
        "run_id": run_id,
        "created_at": started_at.isoformat(),
        "completed_at": finished_at.isoformat(),
        "duration_seconds": max(0.0, (finished_at - started_at).total_seconds()),
        "engine": {
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "pandas_version": pd.__version__,
            "numpy_version": np.__version__,
        },
        "audit_settings": {
            "csv_chunksize": int(csv_chunksize),
            "quantile_sample_size_limit": int(quantile_sample_size),
            "max_discovered_files": int(max_files),
            "file_sha256": "not computed by default",
        },
        "project_name": scan["project_name"],
        "project_path": scan["project_path"],
        "discovery": {
            "files_found": scan["total_files"],
            "file_types": scan["counts"],
            "ohlcv_files_checked": csv_count,
            "onnx_models_inspected": onnx_count,
            "checkpoints_found": checkpoint_count,
            "scan_truncated": scan["scan_truncated"],
            "walk_error_count": len(scan["walk_errors"]),
        },
        "summary": counts,
        "overall_status": (
            "FAIL" if counts["FAIL"] else (
                "WARNING" if counts["WARNING"] else (
                    "REVIEW" if counts["NOT RUN"] else "PASS"
                )
            )
        ),
        "results": results,
        "limitations": [
            "CSV OHLCV and MTF processing is chunked; exact duplicate timestamps use a temporary disk-backed SQLite index.",
            "Profile counts, extrema and means use all valid values; medians and spread percentiles use a bounded deterministic sample when the dataset exceeds the sample limit.",
            "File evidence includes relative path, size and modification time. File SHA-256 hashing is not enabled by default.",
            "Leakage source scanning is heuristic: no findings do not prove feature, label, scaler or split logic is safe.",
            "Synthetic ONNX smoke tests are not representative-input tests and do not prove PyTorch/ONNX/MT5 numerical parity.",
            "Execution scenarios are estimates from user-supplied assumptions, not broker fills or a tick-level backtest.",
            "PyTorch checkpoints are discovered but not loaded or compared automatically.",
        ],
    }
