"""Export and verify cryptographic dataset manifests for training pipelines.

The exporter is designed to be called by the training pipeline after its final
row table has been materialized. It never executes project code.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

MANIFEST_SCHEMA = "tradeguard.dataset-manifest"
MANIFEST_SCHEMA_VERSION = 1
ROW_ID_DIGEST_ALGORITHM = "sha256(sorted rows; uint64-BE ID byte length + UTF-8 ID + uint64-BE occurrence count)"
DEFAULT_CHUNKSIZE = 100_000


def _safe_project_path(root: Path, value: str, *, must_exist: bool) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("A non-empty project-relative path is required")
    candidate = (root / value).resolve()
    try:
        candidate.relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError("Manifest paths must remain inside the selected project folder") from exc
    if must_exist and not candidate.is_file():
        raise ValueError(f"Configured file does not exist: {value}")
    return candidate


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_split_values(split_values: dict[str, Any]) -> dict[str, str]:
    if not isinstance(split_values, dict) or len(split_values) < 2:
        raise ValueError("split_values must map at least two split names to CSV labels")
    normalized = {str(name): str(value) for name, value in split_values.items()}
    if len(set(normalized.values())) != len(normalized):
        raise ValueError("split_values must use a unique CSV label for each split")
    return normalized


def _dataset_identity(
    source: Path,
    *,
    split_column: str,
    row_id_column: str,
    split_values: dict[str, str],
    chunksize: int,
) -> dict[str, Any]:
    columns = [split_column, row_id_column]
    header = pd.read_csv(source, nrows=0)
    missing = [name for name in columns if name not in header.columns]
    if missing:
        raise ValueError(f"Dataset is missing manifest columns: {missing}")

    row_counts = {name: 0 for name in split_values}
    missing_ids = 0
    unknown_labels: dict[str, int] = {}
    total_rows = 0
    lookup = {value: name for name, value in split_values.items()}

    with tempfile.TemporaryDirectory(prefix="tradeguard-manifest-") as temp_dir:
        db = sqlite3.connect(Path(temp_dir) / "identity.sqlite3")
        try:
            db.execute(
                "CREATE TABLE identities (split_name TEXT NOT NULL, row_id TEXT NOT NULL, "
                "occurrences INTEGER NOT NULL, PRIMARY KEY(split_name, row_id))"
            )
            for chunk in pd.read_csv(
                source,
                usecols=columns,
                chunksize=chunksize,
                dtype={split_column: "string", row_id_column: "string"},
            ):
                total_rows += len(chunk)
                mapped = chunk[split_column].astype("string").map(lookup)
                missing_ids += int(chunk[row_id_column].isna().sum())
                unknown = chunk[split_column].astype("string")[mapped.isna() & chunk[split_column].notna()].value_counts()
                for label, count in unknown.items():
                    unknown_labels[str(label)] = unknown_labels.get(str(label), 0) + int(count)

                payload: list[tuple[str, str]] = []
                for split_name in split_values:
                    mask = (mapped == split_name).to_numpy()
                    row_counts[split_name] += int(mask.sum())
                    ids = chunk.loc[mask, row_id_column]
                    payload.extend(
                        (split_name, str(value))
                        for value in ids
                        if pd.notna(value)
                    )
                db.executemany(
                    "INSERT INTO identities(split_name, row_id, occurrences) VALUES (?, ?, 1) "
                    "ON CONFLICT(split_name, row_id) DO UPDATE SET occurrences = occurrences + 1",
                    payload,
                )
            db.commit()

            digests: dict[str, str] = {}
            for split_name in split_values:
                digest = hashlib.sha256()
                cursor = db.execute(
                    "SELECT row_id, occurrences FROM identities WHERE split_name = ? ORDER BY row_id",
                    (split_name,),
                )
                for row_id, occurrences in cursor:
                    encoded_id = str(row_id).encode("utf-8")
                    digest.update(len(encoded_id).to_bytes(8, "big"))
                    digest.update(encoded_id)
                    digest.update(int(occurrences).to_bytes(8, "big"))
                digests[split_name] = digest.hexdigest()
        finally:
            db.close()

    if total_rows == 0:
        raise ValueError("Cannot export a dataset manifest for an empty CSV")
    if missing_ids:
        raise ValueError(f"Cannot export an exact row-identity manifest: {missing_ids} row IDs are missing")
    if unknown_labels:
        raise ValueError(f"Cannot export a split manifest with unknown labels: {unknown_labels}")
    empty = [name for name, count in row_counts.items() if count == 0]
    if empty:
        raise ValueError(f"Cannot export a manifest with empty configured splits: {empty}")

    return {
        "row_count": int(total_rows),
        "split_row_counts": row_counts,
        "row_id_digests": digests,
        "missing_row_ids": int(missing_ids),
        "unknown_split_labels": unknown_labels,
        "columns": [str(column) for column in header.columns],
    }


def export_dataset_manifest(
    project_folder: str | Path,
    *,
    dataset_csv: str,
    manifest_json: str = "artifacts/tradeguard_dataset_manifest.json",
    timestamp_column: str,
    split_column: str,
    split_values: dict[str, Any],
    row_id_column: str,
    pipeline_run_id: str,
    training_entrypoint: str | None = None,
    model_artifacts: list[str] | None = None,
    chunksize: int = DEFAULT_CHUNKSIZE,
) -> dict[str, Any]:
    """Create a manifest from the final CSV consumed by a training run.

    Call this from the training pipeline against the exact dataset path passed
    to the training data loader. The manifest stores raw-file SHA-256 plus
    split-level counts and order-independent row-ID multiset digests.
    """
    if chunksize <= 0:
        raise ValueError("chunksize must be positive")
    if not isinstance(pipeline_run_id, str) or not pipeline_run_id.strip():
        raise ValueError("pipeline_run_id must be a non-empty unique training-run identifier")
    if not isinstance(timestamp_column, str) or not timestamp_column.strip():
        raise ValueError("timestamp_column must be provided")
    if not isinstance(split_column, str) or not split_column.strip():
        raise ValueError("split_column must be provided")
    if not isinstance(row_id_column, str) or not row_id_column.strip():
        raise ValueError("row_id_column must be provided")

    root = Path(project_folder).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"Project folder does not exist: {root}")
    splits = _validate_split_values(split_values)
    source = _safe_project_path(root, dataset_csv, must_exist=True)
    destination = _safe_project_path(root, manifest_json, must_exist=False)
    if source == destination:
        raise ValueError("Manifest output cannot overwrite the dataset CSV")

    before = source.stat()
    digest = _sha256_file(source)
    identity = _dataset_identity(
        source,
        split_column=split_column,
        row_id_column=row_id_column,
        split_values=splits,
        chunksize=chunksize,
    )
    after = source.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise RuntimeError("Dataset changed while its manifest was being generated")

    if timestamp_column not in identity["columns"]:
        raise ValueError(f"Dataset is missing timestamp_column: {timestamp_column}")

    manifest = {
        "schema": MANIFEST_SCHEMA,
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "pipeline_run_id": pipeline_run_id.strip(),
        "pipeline": {
            "training_entrypoint": training_entrypoint,
            "model_artifacts": list(model_artifacts or []),
        },
        "dataset": {
            "path": source.relative_to(root).as_posix(),
            "sha256": digest,
            "size_bytes": int(after.st_size),
            "row_count": identity["row_count"],
            "columns": identity["columns"],
            "timestamp_column": timestamp_column,
            "split_column": split_column,
            "split_values": splits,
            "split_order": list(splits),
            "split_row_counts": identity["split_row_counts"],
            "row_id_column": row_id_column,
            "row_id_digests": identity["row_id_digests"],
            "row_id_digest_algorithm": ROW_ID_DIGEST_ALGORITHM,
            "missing_row_ids": identity["missing_row_ids"],
            "unknown_split_labels": identity["unknown_split_labels"],
        },
    }

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            json.dump(manifest, handle, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(temporary_path, destination)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()

    return {
        "status": "PASS",
        "manifest_path": destination.relative_to(root).as_posix(),
        "dataset_path": manifest["dataset"]["path"],
        "dataset_sha256": digest,
        "row_count": identity["row_count"],
        "split_row_counts": identity["split_row_counts"],
        "pipeline_run_id": manifest["pipeline_run_id"],
    }


def audit_dataset_manifest(
    project_folder: str | Path,
    *,
    row_audit: dict[str, Any] | None,
    row_config: dict[str, Any] | None,
    manifest_config: dict[str, Any],
) -> dict[str, Any]:
    """Verify that an exported manifest describes the exact row-audited CSV."""
    checks: dict[str, str] = {}
    errors: list[str] = []
    warnings: list[str] = []
    if not isinstance(manifest_config, dict):
        return {
            "status": "NOT RUN",
            "summary": "dataset_manifest_audit must be a JSON object.",
            "checks": {},
            "errors": ["Invalid manifest configuration."],
            "warnings": [],
        }
    if not isinstance(row_audit, dict) or not isinstance(row_config, dict):
        return {
            "status": "NOT RUN",
            "summary": "A successful row-level audit configuration is required to bind the manifest to audited rows.",
            "checks": {"row_level_audit": "NOT RUN"},
            "errors": [],
            "warnings": ["Manifest verification does not replace the row-level temporal audit."],
        }

    root = Path(project_folder).expanduser().resolve()
    manifest_value = manifest_config.get("manifest_json")
    try:
        manifest_path = _safe_project_path(root, manifest_value, must_exist=True)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return {
            "status": "FAIL",
            "summary": "The configured dataset manifest could not be opened or parsed.",
            "checks": {"manifest_read": "FAIL"},
            "errors": [f"{type(exc).__name__}: {exc}"],
            "warnings": [],
        }

    if not isinstance(manifest, dict):
        manifest = {}
    checks["schema"] = (
        "PASS"
        if manifest.get("schema") == MANIFEST_SCHEMA
        and manifest.get("schema_version") == MANIFEST_SCHEMA_VERSION
        else "FAIL"
    )
    if checks["schema"] == "FAIL":
        errors.append("Manifest schema identifier or version is unsupported.")

    pipeline_run_id = manifest.get("pipeline_run_id")
    require_run_id = bool(manifest_config.get("require_pipeline_run_id", True))
    if isinstance(pipeline_run_id, str) and pipeline_run_id.strip():
        expected_run_id = manifest_config.get("expected_pipeline_run_id")
        if expected_run_id and pipeline_run_id != expected_run_id:
            checks["pipeline_run_id"] = "FAIL"
            errors.append("Manifest pipeline_run_id does not match the configured expected run.")
        else:
            checks["pipeline_run_id"] = "PASS"
    else:
        checks["pipeline_run_id"] = "FAIL" if require_run_id else "WARNING"
        message = "Manifest has no unique pipeline_run_id linking it to a training execution."
        (errors if require_run_id else warnings).append(message)

    dataset = manifest.get("dataset")
    if not isinstance(dataset, dict):
        dataset = {}
    configured_dataset = row_config.get("dataset_csv")
    try:
        actual_dataset = _safe_project_path(root, configured_dataset, must_exist=True)
        actual_relative = actual_dataset.relative_to(root).as_posix()
        manifest_dataset_path = dataset.get("path")
        manifest_dataset = _safe_project_path(root, manifest_dataset_path, must_exist=True)
        checks["dataset_path"] = (
            "PASS" if manifest_dataset == actual_dataset
            and manifest_dataset.relative_to(root).as_posix() == actual_relative
            else "FAIL"
        )
        if checks["dataset_path"] == "FAIL":
            errors.append("Manifest dataset path does not identify the CSV configured for row-level audit.")
    except (OSError, ValueError) as exc:
        actual_dataset = None
        checks["dataset_path"] = "FAIL"
        errors.append(f"Dataset path verification failed: {exc}")

    if actual_dataset is not None:
        stat = actual_dataset.stat()
        actual_hash = _sha256_file(actual_dataset)
        checks["dataset_sha256"] = (
            "PASS" if isinstance(dataset.get("sha256"), str)
            and dataset.get("sha256") == actual_hash else "FAIL"
        )
        if checks["dataset_sha256"] == "FAIL":
            errors.append("Dataset SHA-256 does not match the manifest; the file is not byte-identical to the exported dataset.")
        checks["dataset_size"] = (
            "PASS" if dataset.get("size_bytes") == int(stat.st_size) else "FAIL"
        )
        if checks["dataset_size"] == "FAIL":
            errors.append("Dataset byte size does not match the manifest.")
        row_snapshot_hash = row_audit.get("file_sha256")
        if isinstance(row_snapshot_hash, str):
            checks["row_audit_dataset_sha256"] = "PASS" if row_snapshot_hash == actual_hash else "FAIL"
            if checks["row_audit_dataset_sha256"] == "FAIL":
                errors.append("The dataset changed between row-level auditing and manifest verification; the two checks did not inspect the same file bytes.")
        else:
            checks["row_audit_dataset_sha256"] = "NOT RUN"
            warnings.append("Row-level audit did not capture a file SHA-256 snapshot; exact byte continuity across checks cannot be proven.")
        row_snapshot_size = row_audit.get("file_size_bytes")
        checks["row_audit_dataset_size"] = (
            "PASS" if isinstance(row_snapshot_size, int) and row_snapshot_size == int(stat.st_size)
            else ("FAIL" if isinstance(row_snapshot_size, int) else "NOT RUN")
        )
        if checks["row_audit_dataset_size"] == "FAIL":
            errors.append("The dataset byte size changed between row-level auditing and manifest verification.")
        if row_audit.get("dataset_snapshot_stable") is False:
            checks["row_audit_snapshot_stability"] = "FAIL"
            errors.append("The row-level audit detected that the dataset changed while it was being read.")
        elif row_audit.get("dataset_snapshot_stable") is True:
            checks["row_audit_snapshot_stability"] = "PASS"
        else:
            checks["row_audit_snapshot_stability"] = "NOT RUN"
            warnings.append("Row-level audit did not verify a stable dataset snapshot.")
        try:
            actual_columns = [str(column) for column in pd.read_csv(actual_dataset, nrows=0).columns]
        except Exception as exc:
            actual_columns = []
            checks["columns"] = "FAIL"
            errors.append(f"Dataset header could not be re-read: {exc}")
        else:
            checks["columns"] = "PASS" if dataset.get("columns") == actual_columns else "FAIL"
            if checks["columns"] == "FAIL":
                errors.append("Dataset column names or order differ from the exported manifest.")
    else:
        actual_hash = None
        checks.update({"dataset_sha256": "NOT RUN", "dataset_size": "NOT RUN", "columns": "NOT RUN"})

    expected_timestamp = row_config.get("timestamp_column")
    expected_split = row_config.get("split_column")
    expected_row_id = row_config.get("row_id_column")
    expected_splits = row_config.get("split_values", {"train": "train", "validation": "validation", "test": "test"})
    manifest_contract = (
        dataset.get("timestamp_column") == expected_timestamp
        and dataset.get("split_column") == expected_split
        and dataset.get("row_id_column") == expected_row_id
        and isinstance(expected_splits, dict)
        and dataset.get("split_values") == {str(key): str(value) for key, value in expected_splits.items()}
    )
    checks["column_and_split_contract"] = "PASS" if manifest_contract else "FAIL"
    if not manifest_contract:
        errors.append("Manifest timestamp, split, row-ID columns or split-value mapping differs from the row-level audit configuration.")

    checks["row_count"] = (
        "PASS" if dataset.get("row_count") == row_audit.get("rows") else "FAIL"
    )
    if checks["row_count"] == "FAIL":
        errors.append("Manifest row_count differs from the number of rows processed by the row-level audit.")

    audit_metrics = row_audit.get("split_metrics", {})
    manifest_counts = dataset.get("split_row_counts")
    expected_counts = {
        str(name): int(audit_metrics.get(name, {}).get("rows", -1))
        for name in expected_splits
    } if isinstance(expected_splits, dict) else {}
    checks["split_row_counts"] = (
        "PASS" if isinstance(manifest_counts, dict) and manifest_counts == expected_counts else "FAIL"
    )
    if checks["split_row_counts"] == "FAIL":
        errors.append("Manifest split_row_counts differ from the row-level split counts.")

    audit_digests = row_audit.get("row_id_digests_by_split")
    manifest_digests = dataset.get("row_id_digests")
    digest_algorithm_ok = (
        dataset.get("row_id_digest_algorithm") == ROW_ID_DIGEST_ALGORITHM
        and row_audit.get("row_id_digest_algorithm") == ROW_ID_DIGEST_ALGORITHM
    )
    if isinstance(audit_digests, dict) and isinstance(manifest_digests, dict) and digest_algorithm_ok:
        checks["row_identity_digests"] = "PASS" if manifest_digests == audit_digests else "FAIL"
    else:
        checks["row_identity_digests"] = "NOT RUN"
        warnings.append("Exact row-identity digests are unavailable or use an unsupported algorithm.")
    if checks["row_identity_digests"] == "FAIL":
        errors.append("Manifest per-split row-ID digests do not match the exact row identities audited by TradeGuard.")

    if row_audit.get("status") == "FAIL":
        checks["row_level_temporal_audit"] = "FAIL"
        errors.append("The associated row-level temporal audit failed.")
    elif row_audit.get("status") == "WARNING":
        checks["row_level_temporal_audit"] = "WARNING"
        warnings.append("The associated row-level temporal audit completed with warnings or unconfigured checks.")
    elif row_audit.get("status") == "PASS":
        checks["row_level_temporal_audit"] = "PASS"
    else:
        checks["row_level_temporal_audit"] = "NOT RUN"
        warnings.append("The associated row-level temporal audit did not complete.")

    status = "FAIL" if errors else ("WARNING" if warnings or any(x == "NOT RUN" for x in checks.values()) else "PASS")
    return {
        "status": status,
        "summary": (
            "The manifest is not consistent with the row-audited dataset or pipeline run."
            if status == "FAIL" else (
                "Manifest identity checks completed with missing evidence or row-level warnings."
                if status == "WARNING" else
                "Manifest, dataset bytes, split counts and per-split row identities match the row-level audit."
            )
        ),
        "manifest_path": manifest_path.relative_to(root).as_posix(),
        "pipeline_run_id": pipeline_run_id,
        "dataset": str(configured_dataset),
        "dataset_sha256": actual_hash,
        "checks": checks,
        "errors": errors,
        "warnings": warnings,
        "scope_limit": (
            "This proves that the manifest and audited CSV match by file hash, schema, split counts and row-ID "
            "multiset digests. It does not independently prove that an arbitrary training process actually "
            "loaded this file; the exporter must be called by the training pipeline on the exact consumed path."
        ),
    }
