"""Framework-neutral, runtime training provenance and reproducibility manifests.

TradeGuard records evidence only at explicit instrumentation points. It does not
monkey-patch frameworks or claim to discover arbitrary files loaded by a process.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import os
import platform
import sqlite3
import sys
import tempfile
import uuid
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

from tradeguard.dataset_formats import (
    DatasetFormatError,
    available_dataset_formats,
    inspect_dataset_file,
    iter_dataset_records,
    normalize_dataset_format,
)

TRAINING_MANIFEST_SCHEMA = "tradeguard.training-run-manifest"
TRAINING_MANIFEST_VERSION = 1
ROW_ID_DIGEST_ALGORITHM = (
    "sha256(sorted rows; uint64-BE ID byte length + UTF-8 ID + uint64-BE occurrence count)"
)
_HASH_CHUNK_SIZE = 4 * 1024 * 1024
_KNOWN_FRAMEWORK_DISTRIBUTIONS = {
    "pytorch": "torch",
    "tensorflow": "tensorflow",
    "scikit-learn": "scikit-learn",
    "xgboost": "xgboost",
    "lightgbm": "lightgbm",
    "catboost": "catboost",
    "lightning": "lightning",
    "transformers": "transformers",
}


class TrainingProvenanceError(RuntimeError):
    """Raised when provenance evidence is incomplete or internally inconsistent."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_safe(value: Any, *, depth: int = 0) -> Any:
    """Convert user metadata to bounded JSON-compatible values."""
    if depth > 8:
        return repr(value)[:500]
    if isinstance(value, float) and not math.isfinite(value):
        return repr(value)
    if value is None or isinstance(value, (str, int, bool, float)):
        return value
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for key, item in list(value.items())[:500]:
            key_text = str(key)[:200]
            normalized_key = key_text.lower().replace("-", "_")
            if any(secret in normalized_key for secret in (
                "password", "passwd", "secret", "token", "api_key",
                "apikey", "authorization", "credential", "private_key",
            )):
                result[key_text] = "[REDACTED]"
            else:
                result[key_text] = _json_safe(item, depth=depth + 1)
        return result
    if isinstance(value, set):
        return [_json_safe(item, depth=depth + 1) for item in sorted(value, key=repr)[:500]]
    if isinstance(value, (list, tuple)):
        return [_json_safe(item, depth=depth + 1) for item in list(value)[:500]]
    scalar = getattr(value, "item", None)
    if callable(scalar):
        try:
            return _json_safe(scalar(), depth=depth + 1)
        except Exception:
            pass
    return repr(value)[:500]


def _safe_project_path(root: Path, value: str | Path, *, must_exist: bool) -> Path:
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError("A non-empty project-relative path is required")
    candidate = (root / value).expanduser().resolve()
    try:
        candidate.relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError("Training manifest paths must remain inside the project folder") from exc
    if must_exist and not candidate.is_file():
        raise FileNotFoundError(f"Project file does not exist: {value}")
    return candidate


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_HASH_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _file_snapshot(path: Path) -> dict[str, Any]:
    before = path.stat()
    digest = _sha256_file(path)
    after = path.stat()
    stable = (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns)
    if not stable:
        raise TrainingProvenanceError(f"File changed while hashing: {path.name}")
    return {
        "sha256": digest,
        "size_bytes": int(after.st_size),
        "mtime_ns": int(after.st_mtime_ns),
        "snapshot_stable": True,
    }


def _source_split_identity_digests(
    path: Path,
    *,
    format_name: str,
    format_options: Mapping[str, Any] | None,
    split_column: str,
    row_id_column: str,
    split_values: Mapping[str, Any],
) -> dict[str, Any]:
    """Recompute split identities from CSV, JSONL, Parquet, Feather or Arrow."""
    if not isinstance(split_values, Mapping) or not split_values:
        raise ValueError("A non-empty split_values mapping is required")
    if not isinstance(split_column, str) or not split_column.strip():
        raise ValueError("A non-empty split column is required")
    if not isinstance(row_id_column, str) or not row_id_column.strip():
        raise ValueError("A non-empty row-ID column is required")
    normalized = {str(name): str(value) for name, value in split_values.items()}
    if any(not name.strip() for name in normalized) or len(set(normalized.values())) != len(normalized):
        raise ValueError("Split names and source labels must be non-empty and unique")
    lookup = {value: name for name, value in normalized.items()}
    counts = {name: 0 for name in normalized}
    missing_ids = 0
    unknown_labels: dict[str, int] = {}
    total_rows = 0

    with tempfile.TemporaryDirectory(prefix="tradeguard-source-identity-") as temp_dir:
        connection = sqlite3.connect(Path(temp_dir) / "identities.sqlite3")
        try:
            connection.execute(
                "CREATE TABLE row_identity (dataset_id TEXT NOT NULL, split_name TEXT NOT NULL, "
                "row_id TEXT NOT NULL, occurrences INTEGER NOT NULL, "
                "PRIMARY KEY(dataset_id, split_name, row_id))"
            )
            batch: list[tuple[str, str, str]] = []
            for row in iter_dataset_records(
                path,
                format_name=format_name,
                columns=[split_column, row_id_column],
                options=format_options,
            ):
                total_rows += 1
                raw_label = row.get(split_column)
                split_name = lookup.get(str(raw_label)) if raw_label is not None else None
                if split_name is None:
                    label = str(raw_label) if raw_label is not None else "<missing>"
                    unknown_labels[label] = unknown_labels.get(label, 0) + 1
                    continue
                row_id = row.get(row_id_column)
                if (
                    row_id is None
                    or (isinstance(row_id, float) and math.isnan(row_id))
                    or not str(row_id).strip()
                ):
                    missing_ids += 1
                    continue
                counts[split_name] += 1
                batch.append(("source", split_name, str(row_id)))
                if len(batch) >= 5000:
                    connection.executemany(
                        "INSERT INTO row_identity(dataset_id, split_name, row_id, occurrences) "
                        "VALUES (?, ?, ?, 1) ON CONFLICT(dataset_id, split_name, row_id) "
                        "DO UPDATE SET occurrences = occurrences + 1",
                        batch,
                    )
                    batch.clear()
            if batch:
                connection.executemany(
                    "INSERT INTO row_identity(dataset_id, split_name, row_id, occurrences) "
                    "VALUES (?, ?, ?, 1) ON CONFLICT(dataset_id, split_name, row_id) "
                    "DO UPDATE SET occurrences = occurrences + 1",
                    batch,
                )
            connection.commit()
            digests = {
                name: _row_id_digest(connection, "source", name)
                for name in normalized
            }
            cross_split_overlap_count = int(connection.execute(
                "SELECT COUNT(*) FROM ("
                "SELECT row_id FROM row_identity WHERE dataset_id = 'source' "
                "GROUP BY row_id HAVING COUNT(DISTINCT split_name) > 1)"
            ).fetchone()[0])
        finally:
            connection.close()
    return {
        "row_count": total_rows,
        "split_row_counts": counts,
        "row_id_digests": digests,
        "missing_row_ids": missing_ids,
        "unmapped_split_labels": unknown_labels,
        "cross_split_overlap_count": cross_split_overlap_count,
    }


def _git_revision(root: Path) -> str | None:
    """Read a local Git HEAD without invoking git or executing project code."""
    git_dir = root / ".git"
    if not git_dir.is_dir():
        return None
    try:
        head = (git_dir / "HEAD").read_text(encoding="utf-8").strip()
        if head.startswith("ref: "):
            ref = head[5:]
            ref_path = git_dir / ref
            if ref_path.is_file():
                return ref_path.read_text(encoding="utf-8").strip() or None
            packed = git_dir / "packed-refs"
            if packed.is_file():
                for line in packed.read_text(encoding="utf-8").splitlines():
                    if line and not line.startswith(("#", "^")):
                        sha, name = line.split(" ", 1)
                        if name == ref:
                            return sha
            return None
        return head or None
    except (OSError, ValueError):
        return None


def _runtime_info() -> dict[str, Any]:
    package_versions: dict[str, str] = {}
    for framework, distribution in _KNOWN_FRAMEWORK_DISTRIBUTIONS.items():
        try:
            package_versions[framework] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            continue
    return {
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "executable": Path(sys.executable).name,
        "framework_versions": package_versions,
    }


def _infer_sample_count(value: Any, *, framework: str | None = None) -> int | None:
    """Infer the leading sample count only when the input shape is unambiguous."""
    if value is None:
        return None

    for method_name in ("num_row", "num_data"):
        method = getattr(value, method_name, None)
        if callable(method):
            try:
                count = int(method())
                return count if count >= 0 else None
            except (TypeError, ValueError, AttributeError, OverflowError):
                pass

    for attribute in ("num_rows", "n_rows"):
        count_value = getattr(value, attribute, None)
        if count_value is not None:
            try:
                count = int(count_value)
                return count if count >= 0 else None
            except (TypeError, ValueError, OverflowError):
                pass

    # Lightning datamodules and collections of dataloaders do not expose one
    # unambiguous sample count at the Trainer.fit boundary.
    if framework == "pytorch":
        if callable(getattr(value, "train_dataloader", None)):
            return None
        if (
            isinstance(value, (list, tuple))
            and value
            and all(getattr(item, "dataset", None) is not None for item in value)
        ):
            return None

    # A PyTorch DataLoader's len() is a batch count, not a sample count.
    # Only infer from the underlying dataset for standard full-coverage samplers.
    dataset = getattr(value, "dataset", None)
    sampler = getattr(value, "sampler", None)
    if framework == "pytorch" and dataset is not None and sampler is not None:
        sampler_name = type(sampler).__name__
        replacement = bool(getattr(sampler, "replacement", False))
        if (
            sampler_name in {"SequentialSampler", "RandomSampler"}
            and not replacement
            and not bool(getattr(value, "drop_last", False))
        ):
            try:
                return int(len(dataset))
            except (TypeError, ValueError, AttributeError, OverflowError):
                return None
        return None

    # TensorFlow Dataset cardinality describes elements or batches depending on
    # pipeline placement; never treat it as a sample count without explicit IDs.
    if type(value).__module__.startswith("tensorflow") or type(value).__module__.startswith("keras"):
        return None

    if isinstance(value, Mapping):
        counts = [_infer_sample_count(item, framework=framework) for item in value.values()]
        known = [item for item in counts if item is not None]
        return known[0] if known and len(known) == len(counts) and len(set(known)) == 1 else None

    shape = getattr(value, "shape", None)
    if shape is not None:
        try:
            if len(shape) > 0 and shape[0] is not None:
                count = int(shape[0])
                return count if count >= 0 else None
        except (TypeError, ValueError, OverflowError):
            pass

    if isinstance(value, (list, tuple)):
        if not value:
            return 0
        # Lists/tuples of parallel tensor/array inputs must agree on their first axis.
        if all(getattr(item, "shape", None) is not None for item in value):
            nested_counts = [
                _infer_sample_count(item, framework=framework)
                for item in value
            ]
            if all(item is not None for item in nested_counts) and len(set(nested_counts)) == 1:
                return nested_counts[0]
            return None
        # Plain Python lists/tuples are treated as one sample per element.
        return len(value)

    try:
        count = int(len(value))
        return count if count >= 0 else None
    except (TypeError, ValueError, AttributeError, OverflowError):
        return None


def _object_type(value: Any) -> str:
    cls = type(value)
    return f"{cls.__module__}.{cls.__qualname__}"


def _row_id_digest(connection: sqlite3.Connection, dataset_id: str, split_name: str) -> str:
    digest = hashlib.sha256()
    cursor = connection.execute(
        "SELECT row_id, occurrences FROM row_identity "
        "WHERE dataset_id = ? AND split_name = ? ORDER BY row_id",
        (dataset_id, split_name),
    )
    for row_id, occurrences in cursor:
        encoded = str(row_id).encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
        digest.update(int(occurrences).to_bytes(8, "big"))
    return digest.hexdigest()


def _consume_row_ids(row_ids: Iterable[Any], add_batch: Any) -> tuple[int, int]:
    """Stream row identities into a caller-owned SQLite aggregation table."""
    total = 0
    batch: list[tuple[str]] = []
    for value in row_ids:
        if (
            value is None
            or type(value).__name__ in {"NAType", "NaTType"}
            or (isinstance(value, float) and value != value)
        ):
            raise ValueError("Row identities cannot contain null or NaN values")
        normalized = str(value)
        if not normalized.strip():
            raise ValueError("Row identities cannot be empty strings")
        batch.append((normalized,))
        total += 1
        if len(batch) >= 5000:
            add_batch(batch)
            batch.clear()
    if batch:
        add_batch(batch)
    return total, total


class TrainingRun:
    """Collect dataset, split, preprocessing, training and artifact evidence.

    Use as a context manager so a success or failure manifest is written:
        with TrainingRun(project_root, config=...) as run:
            dataset_id = run.register_dataset("data/train.csv")
            run.record_split(dataset_id, "train", train_ids)
            ...
            run.record_model_artifact("artifacts/model.onnx")
    """

    def __init__(
        self,
        project_root: str | Path,
        *,
        manifest_path: str = "artifacts/tradeguard_training_manifest.json",
        run_id: str | None = None,
        framework: str | None = None,
        training_entrypoint: str | None = None,
        config: Mapping[str, Any] | None = None,
        seed: int | Mapping[str, int] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        self.project_root = Path(project_root).expanduser().resolve()
        if not self.project_root.is_dir():
            raise ValueError(f"Project folder does not exist: {self.project_root}")
        self.manifest_path = _safe_project_path(
            self.project_root, manifest_path, must_exist=False
        )
        if self.manifest_path == self.project_root:
            raise ValueError("Manifest path must identify a file")
        self.run_id = str(run_id or uuid.uuid4().hex)
        if not self.run_id.strip():
            raise ValueError("run_id cannot be empty")
        self.framework = framework
        self.training_entrypoint = training_entrypoint
        self.config = _json_safe(config or {})
        self.seed = _json_safe(seed)
        self.metadata = _json_safe(metadata or {})
        entrypoint_record = None
        if training_entrypoint:
            try:
                entrypoint_path = _safe_project_path(
                    self.project_root, training_entrypoint, must_exist=True
                )
                entrypoint_snapshot = _file_snapshot(entrypoint_path)
                entrypoint_record = {
                    "path": entrypoint_path.relative_to(self.project_root).as_posix(),
                    "sha256": entrypoint_snapshot["sha256"],
                    "size_bytes": entrypoint_snapshot["size_bytes"],
                }
            except (OSError, ValueError, TrainingProvenanceError):
                entrypoint_record = None
        dependency_records = []
        for dependency_file in (
            "pyproject.toml", "requirements.txt", "requirements.lock",
            "poetry.lock", "uv.lock", "Pipfile.lock",
            "environment.yml", "environment.yaml", "conda-lock.yml",
        ):
            candidate = self.project_root / dependency_file
            if candidate.is_file():
                snapshot = _file_snapshot(candidate)
                dependency_records.append({
                    "path": dependency_file,
                    "sha256": snapshot["sha256"],
                    "size_bytes": snapshot["size_bytes"],
                })
        self.source_provenance = {
            "training_entrypoint_file": entrypoint_record,
            "dependency_files": dependency_records,
        }
        self.started_at_utc = _utc_now()
        self.finished_at_utc: str | None = None
        self.status = "RUNNING"
        self.datasets: dict[str, dict[str, Any]] = {}
        self.splits: list[dict[str, Any]] = []
        self.preprocessing: list[dict[str, Any]] = []
        self.transforms: list[dict[str, Any]] = []
        self.fit_operations: list[dict[str, Any]] = []
        self.model_artifacts: list[dict[str, Any]] = []
        self.feature_schema: dict[str, Any] | None = None
        self.events: list[dict[str, Any]] = []
        self._temp_dir = tempfile.TemporaryDirectory(prefix="tradeguard-run-")
        self._connection = sqlite3.connect(
            Path(self._temp_dir.name) / "row-identities.sqlite3"
        )
        self._connection.execute(
            "CREATE TABLE row_identity ("
            "dataset_id TEXT NOT NULL, split_name TEXT NOT NULL, "
            "row_id TEXT NOT NULL, occurrences INTEGER NOT NULL, "
            "PRIMARY KEY(dataset_id, split_name, row_id))"
        )
        self._connection.commit()
        self._closed = False
        self.record_event("run_created", framework=framework, run_id=self.run_id)

    def __enter__(self) -> "TrainingRun":
        self._ensure_open()
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> bool:
        self.status = "FAILED" if exc_type is not None else "COMPLETED"
        self.finished_at_utc = _utc_now()
        self.record_event(
            "run_finished",
            status=self.status,
            exception_type=exc_type.__name__ if exc_type else None,
            exception_message=str(exc)[:1000] if exc else None,
        )
        write_error: Exception | None = None
        try:
            self.write_manifest()
        except Exception as error:  # Preserve the training exception if one is active.
            write_error = error
        finally:
            self._connection.close()
            self._temp_dir.cleanup()
            self._closed = True
        if write_error is not None and exc_type is None:
            raise write_error
        return False

    def _ensure_open(self) -> None:
        if self._closed:
            raise TrainingProvenanceError("This TrainingRun has already been finalized")

    def _require_dataset(self, dataset_id: str) -> dict[str, Any]:
        try:
            return self.datasets[dataset_id]
        except KeyError:
            raise KeyError(f"Dataset is not registered in this run: {dataset_id}") from None

    def record_event(self, event_type: str, **payload: Any) -> None:
        self._ensure_open()
        self.events.append({
            "timestamp_utc": _utc_now(),
            "event_type": str(event_type),
            "payload": _json_safe(payload),
        })

    def register_dataset(
        self,
        path: str | Path,
        *,
        dataset_id: str | None = None,
        role: str = "training",
        format: str | None = None,
        row_count: int | None = None,
        columns: Sequence[str] | None = None,
        format_options: Mapping[str, Any] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> str:
        """Hash and inspect a source file through its registered format adapter."""
        self._ensure_open()
        source = _safe_project_path(self.project_root, path, must_exist=True)
        relative = source.relative_to(self.project_root).as_posix()
        identity = str(dataset_id or relative)
        if not identity.strip() or identity in self.datasets:
            raise ValueError(f"dataset_id must be unique and non-empty: {identity!r}")

        detected_format = normalize_dataset_format(format, source)
        snapshot = _file_snapshot(source)
        detected_columns = list(columns) if columns is not None else None
        detected_rows = int(row_count) if row_count is not None else None
        adapter_status = "NOT_AVAILABLE"
        if detected_format in available_dataset_formats():
            # Errors from a supported adapter mean the file is invalid or its
            # optional dependency is missing; do not silently downgrade either.
            file_info = inspect_dataset_file(
                source,
                format_name=detected_format,
                options=format_options,
            )
            adapter_status = "INSPECTED"
        else:
            # Preserve custom formats as explicitly unverified sources. They can
            # still be registered, but source-level identity re-audit will warn.
            file_info = None
        if file_info is not None:
            adapter_status = "INSPECTED"
            if detected_rows is not None and detected_rows != file_info.row_count:
                raise TrainingProvenanceError(
                    f"Declared row_count {detected_rows} differs from inspected "
                    f"{file_info.format} row_count {file_info.row_count}."
                )
            if detected_columns is not None and tuple(map(str, detected_columns)) != file_info.columns:
                raise TrainingProvenanceError(
                    f"Declared columns differ from the inspected {file_info.format} schema."
                )
            detected_rows = file_info.row_count
            detected_columns = list(file_info.columns)

        if detected_rows is not None and detected_rows < 0:
            raise ValueError("row_count cannot be negative")
        normalized_options = _json_safe(format_options or {})
        self.datasets[identity] = {
            "dataset_id": identity,
            "path": relative,
            "role": str(role),
            "format": detected_format,
            "format_options": normalized_options,
            "format_adapter_status": adapter_status,
            "sha256": snapshot["sha256"],
            "size_bytes": snapshot["size_bytes"],
            "snapshot_stable": snapshot["snapshot_stable"],
            "row_count": detected_rows,
            "columns": [str(item) for item in detected_columns] if detected_columns is not None else None,
            "metadata": _json_safe(metadata or {}),
            "registered_at_utc": _utc_now(),
        }
        self.record_event(
            "dataset_registered",
            dataset_id=identity,
            path=relative,
            format=detected_format,
            format_adapter_status=adapter_status,
            sha256=snapshot["sha256"],
            size_bytes=snapshot["size_bytes"],
            row_count=detected_rows,
        )
        return identity

    def load_dataset(
        self,
        path: str | Path,
        loader: Any,
        *loader_args: Any,
        dataset_id: str | None = None,
        role: str = "training",
        loader_kwargs: Mapping[str, Any] | None = None,
        format: str | None = None,
        format_options: Mapping[str, Any] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> tuple[str, Any]:
        """Hash and register a file immediately before passing it to its loader.

        The file is re-hashed after the loader returns. A changed file fails
        closed, because the captured byte identity would no longer describe a
        stable loader input.
        """
        self._ensure_open()
        if not callable(loader):
            raise TypeError("loader must be callable")
        identity = self.register_dataset(
            path,
            dataset_id=dataset_id,
            role=role,
            format=format,
            format_options=format_options,
            metadata=metadata,
        )
        source = _safe_project_path(self.project_root, path, must_exist=True)
        before_hash = self.datasets[identity]["sha256"]
        try:
            loaded = loader(source, *loader_args, **dict(loader_kwargs or {}))
        except BaseException as exc:
            self.record_event(
                "dataset_load_failed",
                dataset_id=identity,
                loader_type=_object_type(loader),
                exception_type=type(exc).__name__,
                exception_message=str(exc)[:1000],
            )
            raise
        after = _file_snapshot(source)
        if after["sha256"] != before_hash:
            self.record_event(
                "dataset_load_integrity_failed",
                dataset_id=identity,
                expected_sha256=before_hash,
                actual_sha256=after["sha256"],
            )
            raise TrainingProvenanceError(
                "Dataset bytes changed while the registered loader was reading the file"
            )
        shape = getattr(loaded, "shape", None)
        try:
            shape_value = [int(item) if item is not None else None for item in shape] if shape is not None else None
        except (TypeError, ValueError):
            shape_value = repr(shape)[:200]
        try:
            loaded_length = int(len(loaded))
        except (TypeError, ValueError, AttributeError, OverflowError):
            loaded_length = None
        self.record_event(
            "dataset_loader_completed",
            dataset_id=identity,
            loader_type=_object_type(loader),
            loaded_object_type=_object_type(loaded),
            loaded_length=loaded_length,
            loaded_shape=shape_value,
            dataset_sha256=before_hash,
        )
        return identity, loaded

    def fit_preprocessor(
        self,
        transformer: Any,
        X: Any,
        *fit_args: Any,
        dataset_id: str,
        fit_row_ids: Iterable[Any] | None,
        name: str | None = None,
        split_name: str = "train",
        library: str | None = None,
        parameters: Mapping[str, Any] | None = None,
        fit_kwargs: Mapping[str, Any] | None = None,
        enforce_train_membership: bool = True,
        require_verifiable: bool = False,
    ) -> Any:
        """Fit a transformer and bind that fit call to its exact supplied IDs."""
        operation = name or _object_type(transformer)
        evidence = self.record_preprocessing_fit(
            operation,
            dataset_id=dataset_id,
            fit_row_ids=fit_row_ids,
            split_name=split_name,
            library=library,
            parameters=parameters,
            expected_sample_count=_infer_sample_count(X),
            sample_count_verification_attempted=True,
        )
        if evidence["membership_status"] == "FAIL" and enforce_train_membership:
            self.record_event(
                "preprocessor_fit_blocked",
                operation_name=operation,
                reason=evidence["membership_detail"],
            )
            raise TrainingProvenanceError(
                f"Preprocessor fit blocked: {evidence['membership_detail']}"
            )
        if require_verifiable and evidence["membership_status"] != "PASS":
            self.record_event(
                "preprocessor_fit_blocked",
                operation_name=operation,
                reason="Exact training-row membership could not be verified.",
            )
            raise TrainingProvenanceError(
                "Preprocessor fit requires verifiable training-row membership"
            )
        self.record_event("preprocessor_fit_started", operation_name=operation)
        try:
            result = transformer.fit(X, *fit_args, **dict(fit_kwargs or {}))
        except BaseException as exc:
            self.record_event(
                "preprocessor_fit_failed",
                operation_name=operation,
                exception_type=type(exc).__name__,
                exception_message=str(exc)[:1000],
            )
            raise
        self.record_event("preprocessor_fit_completed", operation_name=operation)
        return result

    def record_split(
        self,
        dataset_id: str,
        split_name: str,
        row_ids: Iterable[Any],
    ) -> dict[str, Any]:
        """Record exact sample IDs emitted by a pipeline split operation."""
        self._ensure_open()
        self._require_dataset(dataset_id)
        name = str(split_name).strip()
        if not name:
            raise ValueError("split_name cannot be empty")
        if any(s["dataset_id"] == dataset_id and s["split_name"] == name for s in self.splits):
            raise ValueError(f"Split already recorded: {dataset_id}/{name}")
        self._connection.execute("CREATE TEMP TABLE IF NOT EXISTS incoming_ids (row_id TEXT PRIMARY KEY, occurrences INTEGER NOT NULL)")
        self._connection.execute("DELETE FROM incoming_ids")

        def add_batch(batch: list[tuple[str]]) -> None:
            self._connection.executemany(
                "INSERT INTO incoming_ids(row_id, occurrences) VALUES (?, 1) "
                "ON CONFLICT(row_id) DO UPDATE SET occurrences = occurrences + 1",
                batch,
            )

        total, _ = _consume_row_ids(row_ids, add_batch)
        if total == 0:
            raise ValueError(f"Cannot record an empty split: {name}")
        overlap_count = int(self._connection.execute(
            "SELECT COUNT(*) FROM incoming_ids incoming "
            "JOIN row_identity known ON known.dataset_id = ? "
            "AND known.row_id = incoming.row_id AND known.split_name <> ?",
            (dataset_id, name),
        ).fetchone()[0])
        self._connection.execute(
            "INSERT INTO row_identity(dataset_id, split_name, row_id, occurrences) "
            "SELECT ?, ?, row_id, occurrences FROM incoming_ids",
            (dataset_id, name),
        )
        self._connection.commit()
        digest = _row_id_digest(self._connection, dataset_id, name)
        unique_count = int(self._connection.execute(
            "SELECT COUNT(*) FROM row_identity WHERE dataset_id = ? AND split_name = ?",
            (dataset_id, name),
        ).fetchone()[0])
        result = {
            "dataset_id": dataset_id,
            "split_name": name,
            "row_count": int(total),
            "unique_row_id_count": unique_count,
            "duplicate_row_id_count": int(total - unique_count),
            "row_id_digest": digest,
            "row_id_digest_algorithm": ROW_ID_DIGEST_ALGORITHM,
            "overlap_count_with_other_splits": overlap_count,
            "status": "WARNING" if overlap_count else "RECORDED",
        }
        self.splits.append(result)
        self.record_event("split_recorded", **result)
        return dict(result)

    def record_splits_from_frames(
        self,
        dataset_id: str,
        split_frames: Mapping[str, Any],
        *,
        row_id_column: str,
    ) -> dict[str, dict[str, Any]]:
        """Extract row IDs from actual split tables and record each partition.

        This is convenient for pandas-like frames. For tensors, arrays or custom
        datasets, pass the actual sample-ID iterable to record_split directly.
        """
        self._ensure_open()
        self._require_dataset(dataset_id)
        if not isinstance(split_frames, Mapping) or not split_frames:
            raise ValueError("split_frames must map split names to non-empty split objects")
        results: dict[str, dict[str, Any]] = {}
        for split_name, frame in split_frames.items():
            try:
                identities = frame[row_id_column]
            except (KeyError, TypeError, IndexError) as exc:
                raise ValueError(
                    f"Split {split_name!r} does not expose row-ID column {row_id_column!r}"
                ) from exc
            if hasattr(identities, "to_list"):
                identities = identities.to_list()
            elif hasattr(identities, "tolist"):
                identities = identities.tolist()
            results[str(split_name)] = self.record_split(
                dataset_id, str(split_name), identities
            )
        return results

    def record_partitions_from_frame(
        self,
        dataset_id: str,
        frame: Any,
        *,
        split_column: str,
        row_id_column: str,
        split_values: Mapping[str, Any] | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Capture split IDs from one loaded table and bind them to CSV source columns.

        By default, split names are the string values found in split_column.
        For example, use {"train": "train", "validation": "val", "test": "test"}
        when internal names differ from the source CSV labels.
        """
        self._ensure_open()
        dataset = self._require_dataset(dataset_id)
        if not isinstance(split_column, str) or not split_column.strip():
            raise ValueError("split_column must be a non-empty column name")
        if not isinstance(row_id_column, str) or not row_id_column.strip():
            raise ValueError("row_id_column must be a non-empty column name")
        try:
            labels = frame[split_column]
            if split_values is None:
                unique_values = labels.dropna().unique().tolist()
                normalized = {str(value): value for value in unique_values}
            else:
                if not isinstance(split_values, Mapping) or not split_values:
                    raise ValueError("split_values must be a non-empty mapping")
                normalized = {str(name): value for name, value in split_values.items()}
            if (
                not normalized
                or any(not name.strip() for name in normalized)
                or len({str(value) for value in normalized.values()}) != len(normalized)
            ):
                raise ValueError("split_values must contain non-empty unique names and source labels")
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError(
                "Loaded frame must expose both the split and row-identity columns"
            ) from exc

        results: dict[str, dict[str, Any]] = {}
        for split_name, source_value in normalized.items():
            try:
                identities = frame.loc[labels == source_value, row_id_column]
            except (AttributeError, KeyError, TypeError) as exc:
                raise ValueError("Loaded frame must support pandas-like boolean row selection") from exc
            if hasattr(identities, "to_list"):
                identities = identities.to_list()
            elif hasattr(identities, "tolist"):
                identities = identities.tolist()
            results[split_name] = self.record_split(dataset_id, split_name, identities)

        dataset["row_identity_contract"] = {
            "row_id_column": row_id_column,
            "split_column": split_column,
            "split_values": {name: str(value) for name, value in normalized.items()},
            "format": dataset.get("format"),
            "format_options": dataset.get("format_options", {}),
            "source_verification": (
                "adapter" if dataset.get("format_adapter_status") == "INSPECTED"
                else "not_available_for_format"
            ),
        }
        self.record_event(
            "dataset_partitions_captured",
            dataset_id=dataset_id,
            row_id_column=row_id_column,
            split_column=split_column,
            split_names=list(normalized),
        )
        return results

    def record_partitions_from_source(
        self,
        dataset_id: str,
        *,
        split_column: str,
        row_id_column: str,
        split_values: Mapping[str, Any],
    ) -> dict[str, dict[str, Any]]:
        """Stream split identities directly from a registered source file.

        This is useful for large CSV/JSONL/Parquet/Feather/Arrow datasets: the
        source is scanned once and sample-ID multiplicities are staged in a
        temporary SQLite index instead of materializing the full dataset.
        """
        self._ensure_open()
        dataset = self._require_dataset(dataset_id)
        if dataset.get("format_adapter_status") != "INSPECTED":
            raise DatasetFormatError(
                f"No source adapter is available for dataset format {dataset.get('format')!r}"
            )
        if not isinstance(split_values, Mapping) or not split_values:
            raise ValueError("split_values must be a non-empty mapping")
        if (
            not isinstance(split_column, str) or not split_column.strip()
            or not isinstance(row_id_column, str) or not row_id_column.strip()
        ):
            raise ValueError("split_column and row_id_column must be non-empty strings")
        normalized = {str(name): str(value) for name, value in split_values.items()}
        if any(not name.strip() for name in normalized) or len(set(normalized.values())) != len(normalized):
            raise ValueError("Split names and source labels must be non-empty and unique")
        lookup = {value: name for name, value in normalized.items()}
        source = _safe_project_path(self.project_root, dataset["path"], must_exist=True)
        options = dataset.get("format_options", {})
        counts = {name: 0 for name in normalized}
        missing_ids = 0
        unknown_labels: dict[str, int] = {}
        results: dict[str, dict[str, Any]] = {}

        with tempfile.TemporaryDirectory(prefix="tradeguard-partitions-") as temp_dir:
            staging = sqlite3.connect(Path(temp_dir) / "partitions.sqlite3")
            try:
                staging.execute(
                    "CREATE TABLE partition_ids (split_name TEXT NOT NULL, row_id TEXT NOT NULL, "
                    "occurrences INTEGER NOT NULL, PRIMARY KEY(split_name, row_id))"
                )
                batch: list[tuple[str, str]] = []
                for row in iter_dataset_records(
                    source,
                    format_name=dataset["format"],
                    columns=[split_column, row_id_column],
                    options=options,
                ):
                    raw_label = row.get(split_column)
                    split_name = lookup.get(str(raw_label)) if raw_label is not None else None
                    if split_name is None:
                        label = str(raw_label) if raw_label is not None else "<missing>"
                        unknown_labels[label] = unknown_labels.get(label, 0) + 1
                        continue
                    raw_id = row.get(row_id_column)
                    if (
                        raw_id is None
                        or (isinstance(raw_id, float) and math.isnan(raw_id))
                        or not str(raw_id).strip()
                    ):
                        missing_ids += 1
                        continue
                    batch.append((split_name, str(raw_id)))
                    counts[split_name] += 1
                    if len(batch) >= 5000:
                        staging.executemany(
                            "INSERT INTO partition_ids(split_name, row_id, occurrences) "
                            "VALUES (?, ?, 1) ON CONFLICT(split_name, row_id) "
                            "DO UPDATE SET occurrences = occurrences + 1",
                            batch,
                        )
                        batch.clear()
                if batch:
                    staging.executemany(
                        "INSERT INTO partition_ids(split_name, row_id, occurrences) "
                        "VALUES (?, ?, 1) ON CONFLICT(split_name, row_id) "
                        "DO UPDATE SET occurrences = occurrences + 1",
                        batch,
                    )
                staging.commit()

                if missing_ids or unknown_labels:
                    raise TrainingProvenanceError(
                        "Cannot capture source partitions: "
                        f"{missing_ids} rows have missing sample IDs; "
                        f"unmapped split labels={unknown_labels}."
                    )
                empty_splits = [name for name, count in counts.items() if count == 0]
                if empty_splits:
                    raise TrainingProvenanceError(
                        f"Source contains empty declared splits: {empty_splits}"
                    )

                for split_name in normalized:
                    def ids_for_split(name: str = split_name) -> Iterator[str]:
                        cursor = staging.execute(
                            "SELECT row_id, occurrences FROM partition_ids "
                            "WHERE split_name = ? ORDER BY row_id",
                            (name,),
                        )
                        for row_id, occurrences in cursor:
                            for _ in range(int(occurrences)):
                                yield str(row_id)

                    results[split_name] = self.record_split(
                        dataset_id, split_name, ids_for_split()
                    )
            finally:
                staging.close()

        dataset["row_identity_contract"] = {
            "row_id_column": row_id_column,
            "split_column": split_column,
            "split_values": normalized,
            "format": dataset.get("format"),
            "format_options": options,
            "source_verification": (
                "adapter" if dataset.get("format_adapter_status") == "INSPECTED"
                else "not_available_for_format"
            ),
        }
        self.record_event(
            "dataset_partitions_captured_from_source",
            dataset_id=dataset_id,
            format=dataset.get("format"),
            split_names=list(normalized),
            split_row_counts=counts,
        )
        return results

    def record_fit_operation(
        self,
        operation_name: str,
        *,
        dataset_id: str,
        row_ids: Iterable[Any] | None,
        expected_split: str = "train",
        stage: str = "preprocessing",
        framework: str | None = None,
        library: str | None = None,
        parameters: Mapping[str, Any] | None = None,
        expected_sample_count: int | None = None,
        sample_count_verification_attempted: bool = False,
    ) -> dict[str, Any]:
        """Record exact rows passed to fit/transformer.fit and compare to a split."""
        self._ensure_open()
        self._require_dataset(dataset_id)
        record: dict[str, Any] = {
            "operation_name": str(operation_name),
            "dataset_id": dataset_id,
            "expected_split": str(expected_split) if expected_split else None,
            "stage": str(stage),
            "framework": framework or self.framework,
            "library": library,
            "parameters": _json_safe(parameters or {}),
            "fit_row_count": None,
            "fit_unique_row_id_count": None,
            "fit_row_id_digest": None,
            "expected_sample_count": expected_sample_count,
            "sample_count_status": None,
            "membership_status": "NOT_VERIFIABLE",
            "membership_detail": "Exact fit row IDs were not supplied.",
            "recorded_at_utc": _utc_now(),
        }
        if expected_sample_count is not None:
            if isinstance(expected_sample_count, bool) or int(expected_sample_count) < 0:
                raise ValueError("expected_sample_count must be a non-negative integer")
            expected_sample_count = int(expected_sample_count)
            record["expected_sample_count"] = expected_sample_count
        if row_ids is not None:
            self._connection.execute(
                "CREATE TEMP TABLE IF NOT EXISTS fit_ids (row_id TEXT PRIMARY KEY, occurrences INTEGER NOT NULL)"
            )
            self._connection.execute("DELETE FROM fit_ids")

            def add_batch(batch: list[tuple[str]]) -> None:
                self._connection.executemany(
                    "INSERT INTO fit_ids(row_id, occurrences) VALUES (?, 1) "
                    "ON CONFLICT(row_id) DO UPDATE SET occurrences = occurrences + 1",
                    batch,
                )

            total, _ = _consume_row_ids(row_ids, add_batch)
            unique_count = int(self._connection.execute("SELECT COUNT(*) FROM fit_ids").fetchone()[0])
            digest = hashlib.sha256()
            for row_id, occurrences in self._connection.execute(
                "SELECT row_id, occurrences FROM fit_ids ORDER BY row_id"
            ):
                encoded = str(row_id).encode("utf-8")
                digest.update(len(encoded).to_bytes(8, "big"))
                digest.update(encoded)
                digest.update(int(occurrences).to_bytes(8, "big"))
            record.update({
                "fit_row_count": int(total),
                "fit_unique_row_id_count": unique_count,
                "fit_row_id_digest": digest.hexdigest(),
            })
            if expected_sample_count is not None and total != expected_sample_count:
                record["sample_count_status"] = "FAIL"
                record["membership_status"] = "FAIL"
                record["membership_detail"] = (
                    f"Recorded {total} sample IDs but the supplied fit input exposes "
                    f"{expected_sample_count} samples."
                )
            elif expected_sample_count is not None:
                record["sample_count_status"] = "PASS"
            if record["membership_status"] == "FAIL":
                pass
            elif total == 0:
                record["membership_status"] = "FAIL"
                record["membership_detail"] = "The fit operation received an empty row-ID collection."
            elif expected_split and any(
                s["dataset_id"] == dataset_id and s["split_name"] == str(expected_split)
                for s in self.splits
            ):
                missing = self._connection.execute(
                    "SELECT fit.row_id, fit.occurrences, COALESCE(source.occurrences, 0) "
                    "FROM fit_ids fit LEFT JOIN row_identity source "
                    "ON source.dataset_id = ? AND source.split_name = ? AND source.row_id = fit.row_id "
                    "WHERE source.row_id IS NULL OR fit.occurrences > source.occurrences LIMIT 1",
                    (dataset_id, str(expected_split)),
                ).fetchone()
                if missing is None:
                    record["membership_status"] = "PASS"
                    record["membership_detail"] = (
                        f"Every fit row ID is contained in the registered {expected_split!r} split."
                    )
                else:
                    record["membership_status"] = "FAIL"
                    record["membership_detail"] = (
                        f"One or more fit row IDs are absent from or over-repeated relative "
                        f"to the registered {expected_split!r} split."
                    )
            else:
                record["membership_detail"] = (
                    f"No exact {expected_split!r} split identities were registered for this dataset."
                )
        elif expected_sample_count is not None or sample_count_verification_attempted:
            record["sample_count_status"] = "NOT_VERIFIABLE"
            record["membership_detail"] = (
                "The input sample count or exact fit sample IDs could not be independently verified."
            )
        if (
            row_ids is not None
            and expected_sample_count is None
            and sample_count_verification_attempted
        ):
            record["sample_count_status"] = "NOT_VERIFIABLE"
        target = self.preprocessing if stage == "preprocessing" else self.fit_operations
        target.append(record)
        self.record_event("fit_operation_recorded", **record)
        return dict(record)

    def record_preprocessing_fit(
        self,
        transformer_name: str,
        *,
        dataset_id: str,
        fit_row_ids: Iterable[Any] | None,
        split_name: str = "train",
        library: str | None = None,
        parameters: Mapping[str, Any] | None = None,
        expected_sample_count: int | None = None,
        sample_count_verification_attempted: bool = False,
    ) -> dict[str, Any]:
        return self.record_fit_operation(
            transformer_name,
            dataset_id=dataset_id,
            row_ids=fit_row_ids,
            expected_split=split_name,
            stage="preprocessing",
            library=library,
            parameters=parameters,
            expected_sample_count=expected_sample_count,
            sample_count_verification_attempted=sample_count_verification_attempted,
        )

    def record_transform(
        self,
        operation: str,
        *,
        input_dataset_ids: Sequence[str],
        output_dataset_id: str | None = None,
        library: str | None = None,
        parameters: Mapping[str, Any] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        self._ensure_open()
        for dataset_id in input_dataset_ids:
            self._require_dataset(dataset_id)
        if output_dataset_id is not None:
            self._require_dataset(output_dataset_id)
        record = {
            "operation": str(operation),
            "input_dataset_ids": list(input_dataset_ids),
            "output_dataset_id": output_dataset_id,
            "library": library,
            "parameters": _json_safe(parameters or {}),
            "metadata": _json_safe(metadata or {}),
            "recorded_at_utc": _utc_now(),
        }
        self.transforms.append(record)
        self.record_event("transformation_recorded", **record)
        return dict(record)

    def apply_transform(
        self,
        operation: str,
        data: Any,
        transform: Any,
        *transform_args: Any,
        input_dataset_ids: Sequence[str],
        library: str | None = None,
        parameters: Mapping[str, Any] | None = None,
        transform_kwargs: Mapping[str, Any] | None = None,
    ) -> Any:
        """Execute a transformation and capture its runtime input/output boundary."""
        self._ensure_open()
        if not callable(transform):
            raise TypeError("transform must be callable")
        for dataset_id in input_dataset_ids:
            self._require_dataset(dataset_id)
        self.record_event(
            "transformation_started",
            operation=str(operation),
            input_dataset_ids=list(input_dataset_ids),
            library=library,
            parameters=parameters or {},
        )
        try:
            output = transform(data, *transform_args, **dict(transform_kwargs or {}))
        except BaseException as exc:
            self.record_event(
                "transformation_failed",
                operation=str(operation),
                exception_type=type(exc).__name__,
                exception_message=str(exc)[:1000],
            )
            raise
        shape = getattr(output, "shape", None)
        try:
            output_shape = [int(item) if item is not None else None for item in shape] if shape is not None else None
        except (TypeError, ValueError):
            output_shape = repr(shape)[:200]
        try:
            output_length = int(len(output))
        except (TypeError, ValueError, AttributeError, OverflowError):
            output_length = None
        output_metadata = {
            "output_object_type": _object_type(output),
            "output_length": output_length,
            "output_shape": output_shape,
        }
        self.record_transform(
            operation,
            input_dataset_ids=input_dataset_ids,
            library=library,
            parameters=parameters,
            metadata=output_metadata,
        )
        self.record_event(
            "transformation_completed",
            operation=str(operation),
            output=output_metadata,
        )
        return output

    def record_feature_schema(
        self,
        feature_names: Sequence[str],
        *,
        dtypes: Mapping[str, str] | None = None,
        target_columns: Sequence[str] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        self._ensure_open()
        features = [str(name) for name in feature_names]
        if len(features) != len(set(features)):
            raise ValueError("Feature names must be unique and ordered")
        record = {
            "feature_names": features,
            "dtypes": _json_safe(dtypes or {}),
            "target_columns": [str(name) for name in (target_columns or [])],
            "metadata": _json_safe(metadata or {}),
            "recorded_at_utc": _utc_now(),
        }
        self.feature_schema = record
        self.record_event("feature_schema_recorded", feature_count=len(features))
        return dict(record)

    def record_model_artifact(
        self,
        path: str | Path,
        *,
        name: str | None = None,
        format: str | None = None,
        framework: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        self._ensure_open()
        artifact = _safe_project_path(self.project_root, path, must_exist=True)
        relative = artifact.relative_to(self.project_root).as_posix()
        snapshot = _file_snapshot(artifact)
        record = {
            "name": name or artifact.name,
            "path": relative,
            "format": str(format or artifact.suffix.lstrip(".") or "unknown").lower(),
            "sha256": snapshot["sha256"],
            "size_bytes": snapshot["size_bytes"],
            "snapshot_stable": snapshot["snapshot_stable"],
            "framework": framework or self.framework,
            "metadata": _json_safe(metadata or {}),
            "recorded_at_utc": _utc_now(),
        }
        self.model_artifacts.append(record)
        self.record_event("model_artifact_recorded", **record)
        return dict(record)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": TRAINING_MANIFEST_SCHEMA,
            "schema_version": TRAINING_MANIFEST_VERSION,
            "run": {
                "run_id": self.run_id,
                "status": self.status,
                "framework": self.framework,
                "training_entrypoint": self.training_entrypoint,
                "started_at_utc": self.started_at_utc,
                "finished_at_utc": self.finished_at_utc,
                "code_revision": _git_revision(self.project_root),
                "runtime": _runtime_info(),
                "seed": self.seed,
                "config": self.config,
                "metadata": self.metadata,
            },
            "source_provenance": self.source_provenance,
            "datasets": list(self.datasets.values()),
            "splits": list(self.splits),
            "preprocessing": list(self.preprocessing),
            "transformations": list(self.transforms),
            "fit_operations": list(self.fit_operations),
            "feature_schema": self.feature_schema,
            "model_artifacts": list(self.model_artifacts),
            "events": list(self.events),
            "evidence_boundaries": [
                "Evidence is captured only at explicit TradeGuard instrumentation calls.",
                "A dataset hash proves the bytes of the registered file, not that an uninstrumented loader consumed it.",
                "Split and fit membership is verifiable only when exact sample IDs are supplied.",
                "Framework wrappers observe the call routed through the wrapper; custom or bypassed code is outside its scope.",
                "A manifest is provenance evidence, not a proof of model correctness, absence of leakage, or profitability.",
            ],
        }

    def write_manifest(self) -> Path:
        """Atomically write the current run manifest inside the project folder."""
        self._ensure_open()
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        temporary: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.manifest_path.parent,
                prefix=f".{self.manifest_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as handle:
                temporary = Path(handle.name)
                json.dump(self.to_dict(), handle, indent=2, sort_keys=True)
                handle.write("\n")
            os.replace(temporary, self.manifest_path)
        finally:
            if temporary is not None and temporary.exists():
                temporary.unlink()
        return self.manifest_path


def audit_training_manifest(
    project_root: str | Path,
    *,
    manifest_json: str = "artifacts/tradeguard_training_manifest.json",
    expected_run_id: str | None = None,
    require_completed: bool = True,
) -> dict[str, Any]:
    """Re-verify manifest structure and the current dataset/model artifact bytes.

    This verifies consistency against the manifest itself. It is not a signed
    attestation: someone able to replace both an artifact and its manifest hash
    can rewrite the evidence.
    """
    checks: dict[str, str] = {}
    errors: list[str] = []
    warnings: list[str] = []
    root = Path(project_root).expanduser().resolve()
    if not root.is_dir():
        return {
            "status": "FAIL",
            "summary": "The selected project folder does not exist.",
            "checks": {"project_folder": "FAIL"},
            "errors": [f"Project folder does not exist: {root}"],
            "warnings": [],
        }
    try:
        manifest_path = _safe_project_path(root, manifest_json, must_exist=True)
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return {
            "status": "FAIL",
            "summary": "The training provenance manifest could not be opened or parsed.",
            "checks": {"manifest_read": "FAIL"},
            "errors": [f"{type(exc).__name__}: {exc}"],
            "warnings": [],
        }

    if not isinstance(payload, dict):
        payload = {}
    schema_ok = (
        payload.get("schema") == TRAINING_MANIFEST_SCHEMA
        and payload.get("schema_version") == TRAINING_MANIFEST_VERSION
    )
    checks["schema"] = "PASS" if schema_ok else "FAIL"
    if not schema_ok:
        errors.append("Training manifest schema identifier or version is unsupported.")

    run = payload.get("run")
    if not isinstance(run, dict):
        run = {}
    run_id = run.get("run_id")
    run_id_ok = isinstance(run_id, str) and bool(run_id.strip())
    if expected_run_id is not None:
        run_id_ok = run_id_ok and run_id == expected_run_id
        if not run_id_ok:
            errors.append("Training manifest run_id does not match the expected run.")
    checks["run_id"] = "PASS" if run_id_ok else "FAIL"
    if not run_id_ok and expected_run_id is None:
        errors.append("Training manifest has no non-empty run_id.")

    run_status = run.get("status")
    if run_status == "COMPLETED" and run.get("finished_at_utc"):
        checks["run_completion"] = "PASS"
    elif run_status == "FAILED":
        checks["run_completion"] = "FAIL"
        errors.append("The recorded training run finished with FAILED status.")
    elif require_completed:
        checks["run_completion"] = "FAIL"
        errors.append("The training run is not recorded as completed.")
    else:
        checks["run_completion"] = "WARNING"
        warnings.append("The training run has no completed status or finish timestamp.")

    datasets_value = payload.get("datasets")
    datasets = datasets_value if isinstance(datasets_value, list) else []
    datasets_by_id: dict[str, dict[str, Any]] = {}
    for index, dataset in enumerate(datasets):
        if not isinstance(dataset, dict):
            checks[f"dataset_{index}"] = "FAIL"
            errors.append(f"Dataset entry {index} is not an object.")
            continue
        dataset_id = dataset.get("dataset_id")
        if not isinstance(dataset_id, str) or not dataset_id.strip() or dataset_id in datasets_by_id:
            checks[f"dataset_{index}_identity"] = "FAIL"
            errors.append(f"Dataset entry {index} has a missing or duplicate dataset_id.")
            continue
        datasets_by_id[dataset_id] = dataset
        relative_path = dataset.get("path")
        try:
            dataset_path = _safe_project_path(root, relative_path, must_exist=True)
            snapshot = _file_snapshot(dataset_path)
        except (OSError, ValueError, TrainingProvenanceError) as exc:
            checks[f"dataset_{dataset_id}_file"] = "FAIL"
            errors.append(f"Dataset {dataset_id!r} could not be verified: {exc}")
            continue
        hash_ok = (
            isinstance(dataset.get("sha256"), str)
            and len(dataset["sha256"]) == 64
            and dataset["sha256"] == snapshot["sha256"]
        )
        checks[f"dataset_{dataset_id}_sha256"] = "PASS" if hash_ok else "FAIL"
        if not hash_ok:
            errors.append(f"Dataset {dataset_id!r} SHA-256 differs from the manifest.")
        size_ok = dataset.get("size_bytes") == snapshot["size_bytes"]
        checks[f"dataset_{dataset_id}_size"] = "PASS" if size_ok else "FAIL"
        if not size_ok:
            errors.append(f"Dataset {dataset_id!r} byte size differs from the manifest.")
    if not datasets:
        checks["datasets_present"] = "WARNING"
        warnings.append("The manifest contains no registered dataset files.")
    else:
        checks["datasets_present"] = "PASS"

    split_values = payload.get("splits")
    splits = split_values if isinstance(split_values, list) else []
    seen_splits: set[tuple[str, str]] = set()
    for index, split in enumerate(splits):
        key = f"split_{index}"
        if not isinstance(split, dict):
            checks[key] = "FAIL"
            errors.append(f"Split entry {index} is not an object.")
            continue
        dataset_id = split.get("dataset_id")
        split_name = split.get("split_name")
        pair = (str(dataset_id), str(split_name))
        if dataset_id not in datasets_by_id or not split_name or pair in seen_splits:
            checks[f"{key}_reference"] = "FAIL"
            errors.append(f"Split entry {index} has an invalid dataset reference or duplicate name.")
        else:
            checks[f"{key}_reference"] = "PASS"
        seen_splits.add(pair)
        digest = split.get("row_id_digest")
        digest_ok = (
            isinstance(digest, str)
            and len(digest) == 64
            and split.get("row_id_digest_algorithm") == ROW_ID_DIGEST_ALGORITHM
        )
        checks[f"{key}_identity_digest"] = "PASS" if digest_ok else "FAIL"
        if not digest_ok:
            errors.append(f"Split entry {index} has an invalid row-ID digest or algorithm.")
        row_count = split.get("row_count")
        unique_count = split.get("unique_row_id_count")
        duplicate_count = split.get("duplicate_row_id_count")
        counts_ok = (
            isinstance(row_count, int) and row_count > 0
            and isinstance(unique_count, int) and 0 < unique_count <= row_count
            and isinstance(duplicate_count, int)
            and duplicate_count == row_count - unique_count
        )
        checks[f"{key}_row_counts"] = "PASS" if counts_ok else "FAIL"
        if not counts_ok:
            errors.append(f"Split entry {index} has inconsistent row counts.")
        overlap_count = split.get("overlap_count_with_other_splits", 0)
        try:
            overlap_count = int(overlap_count)
        except (TypeError, ValueError):
            overlap_count = -1
        checks[f"{key}_cross_split_overlap"] = (
            "FAIL" if overlap_count != 0 else "PASS"
        )
        if overlap_count != 0:
            errors.append(f"Split {split_name!r} reports sample IDs overlapping another split.")
    if not splits:
        checks["splits_present"] = "WARNING"
        warnings.append("No split sample identities were recorded.")
    else:
        checks["splits_present"] = "PASS"

    split_lookup = {
        (str(item.get("dataset_id")), str(item.get("split_name"))): item
        for item in splits if isinstance(item, dict)
    }
    for dataset_id, dataset in datasets_by_id.items():
        contract = dataset.get("row_identity_contract")
        if not isinstance(contract, dict):
            checks[f"dataset_{dataset_id}_source_split_identity"] = "WARNING"
            warnings.append(
                f"Dataset {dataset_id!r} has no row-ID/split-column contract; "
                "its split digests cannot be recomputed from the source file."
            )
            continue
        source_format = str(contract.get("format") or dataset.get("format") or "unknown")
        source_verification = contract.get("source_verification")
        legacy_csv_contract = source_verification == "csv" and source_format == "csv"
        if source_verification != "adapter" and not legacy_csv_contract:
            checks[f"dataset_{dataset_id}_source_split_identity"] = "WARNING"
            warnings.append(
                f"Dataset {dataset_id!r} has no registered source-format adapter "
                "for independent split identity verification."
            )
            continue
        if source_format not in available_dataset_formats():
            checks[f"dataset_{dataset_id}_source_split_identity"] = "WARNING"
            warnings.append(
                f"Dataset {dataset_id!r} uses custom format {source_format!r}, "
                "but its adapter is not registered in this audit environment."
            )
            continue
        try:
            source_path = _safe_project_path(root, dataset.get("path"), must_exist=True)
            source_identity = _source_split_identity_digests(
                source_path,
                format_name=source_format,
                format_options=contract.get("format_options") or dataset.get("format_options"),
                split_column=contract.get("split_column"),
                row_id_column=contract.get("row_id_column"),
                split_values=contract.get("split_values", {}),
            )
        except ImportError as exc:
            checks[f"dataset_{dataset_id}_source_split_identity"] = "WARNING"
            warnings.append(
                f"Dataset {dataset_id!r} requires an optional source-format dependency "
                f"that is unavailable in this audit environment: {exc}"
            )
            continue
        except (OSError, ValueError, TypeError, DatasetFormatError, TrainingProvenanceError) as exc:
            checks[f"dataset_{dataset_id}_source_split_identity"] = "FAIL"
            errors.append(
                f"Dataset {dataset_id!r} source split identities could not be recomputed: {exc}"
            )
            continue

        source_ok = True
        if (
            isinstance(dataset.get("row_count"), int)
            and dataset["row_count"] != source_identity["row_count"]
        ):
            source_ok = False
            errors.append(
                f"Dataset {dataset_id!r} source {source_format} row count differs from the registered snapshot."
            )
        if source_identity["cross_split_overlap_count"]:
            source_ok = False
            errors.append(
                f"Dataset {dataset_id!r} source {source_format} contains "
                f"{source_identity['cross_split_overlap_count']} sample IDs assigned to more than one split."
            )
        if source_identity["missing_row_ids"]:
            source_ok = False
            errors.append(
                f"Dataset {dataset_id!r} source {source_format} contains "
                f"{source_identity['missing_row_ids']} rows with missing sample IDs."
            )
        if source_identity["unmapped_split_labels"]:
            source_ok = False
            errors.append(
                f"Dataset {dataset_id!r} source {source_format} contains split labels outside the "
                f"declared identity contract: {source_identity['unmapped_split_labels']}."
            )
        for split_name, digest in source_identity["row_id_digests"].items():
            split_record = split_lookup.get((dataset_id, split_name))
            if split_record is None:
                source_ok = False
                errors.append(
                    f"Dataset {dataset_id!r} source split {split_name!r} has no recorded split identity."
                )
                continue
            if split_record.get("row_id_digest") != digest:
                source_ok = False
                errors.append(
                    f"Dataset {dataset_id!r} split {split_name!r} row-ID digest differs "
                    f"from the registered source {source_format}."
                )
            if split_record.get("row_count") != source_identity["split_row_counts"][split_name]:
                source_ok = False
                errors.append(
                    f"Dataset {dataset_id!r} split {split_name!r} row count differs "
                    f"from the registered source {source_format}."
                )
        checks[f"dataset_{dataset_id}_source_split_identity"] = (
            "PASS" if source_ok else "FAIL"
        )

    fit_records: list[dict[str, Any]] = [];
    for group_name in ("preprocessing", "fit_operations"):
        group = payload.get(group_name)
        if isinstance(group, list):
            fit_records.extend(item for item in group if isinstance(item, dict))
            if len(fit_records) == 0 and group_name == "fit_operations":
                pass
    for index, record in enumerate(fit_records):
        dataset_id = record.get("dataset_id")
        checks[f"fit_{index}_dataset_reference"] = (
            "PASS" if dataset_id in datasets_by_id else "FAIL"
        )
        if dataset_id not in datasets_by_id:
            errors.append(f"Fit operation {index} references an unknown dataset.")
        sample_count_status = record.get("sample_count_status")
        if sample_count_status == "FAIL":
            checks[f"fit_{index}_sample_count"] = "FAIL"
            errors.append(
                f"Fit operation {record.get('operation_name', index)!r} sample-ID count "
                "does not match the observable input sample count."
            )
        elif sample_count_status == "PASS":
            expected_count = record.get("expected_sample_count")
            observed_count = record.get("fit_row_count")
            count_matches = (
                isinstance(expected_count, int)
                and isinstance(observed_count, int)
                and expected_count == observed_count
            )
            checks[f"fit_{index}_sample_count"] = "PASS" if count_matches else "FAIL"
            if not count_matches:
                errors.append(
                    f"Fit operation {record.get('operation_name', index)!r} has "
                    "inconsistent expected and recorded sample counts."
                )
        elif sample_count_status == "NOT_VERIFIABLE":
            checks[f"fit_{index}_sample_count"] = "WARNING"
            warnings.append(
                f"Fit operation {record.get('operation_name', index)!r} sample count "
                "could not be independently inferred from its input object."
            )
        elif sample_count_status is not None:
            checks[f"fit_{index}_sample_count"] = "FAIL"
            errors.append(f"Fit operation {index} has an unknown sample-count status.")

        membership = record.get("membership_status")
        if membership == "PASS":
            checks[f"fit_{index}_membership"] = "PASS"
        elif membership == "FAIL":
            checks[f"fit_{index}_membership"] = "FAIL"
            detail = str(record.get("membership_detail") or "The fit membership check failed.")
            errors.append(
                f"Fit operation {record.get('operation_name', index)!r} failed its "
                f"sample membership check: {detail}"
            )
        elif membership == "NOT_VERIFIABLE":
            checks[f"fit_{index}_membership"] = "WARNING"
            warnings.append(
                f"Fit operation {record.get('operation_name', index)!r} has no verifiable "
                "exact sample-ID membership evidence."
            )
        else:
            checks[f"fit_{index}_membership"] = "FAIL"
            errors.append(f"Fit operation {index} has an unknown membership status.")
    if not fit_records:
        checks["fit_operations_present"] = "WARNING"
        warnings.append("No preprocessing or model fit operations were recorded.")
    else:
        checks["fit_operations_present"] = "PASS"

    transforms_value = payload.get("transformations")
    transforms = transforms_value if isinstance(transforms_value, list) else []
    for index, transform in enumerate(transforms):
        key = f"transform_{index}_dataset_references"
        if not isinstance(transform, dict):
            checks[key] = "FAIL"
            errors.append(f"Transformation entry {index} is not an object.")
            continue
        inputs = transform.get("input_dataset_ids")
        valid_inputs = isinstance(inputs, list) and bool(inputs) and all(
            item in datasets_by_id for item in inputs
        )
        output_id = transform.get("output_dataset_id")
        valid_output = output_id is None or output_id in datasets_by_id
        checks[key] = "PASS" if valid_inputs and valid_output else "FAIL"
        if not (valid_inputs and valid_output):
            errors.append(f"Transformation entry {index} references an unknown dataset.")

    artifacts_value = payload.get("model_artifacts")
    artifacts = artifacts_value if isinstance(artifacts_value, list) else []
    for index, artifact in enumerate(artifacts):
        key = f"model_artifact_{index}"
        if not isinstance(artifact, dict):
            checks[key] = "FAIL"
            errors.append(f"Model artifact entry {index} is not an object.")
            continue
        try:
            artifact_path = _safe_project_path(root, artifact.get("path"), must_exist=True)
            snapshot = _file_snapshot(artifact_path)
        except (OSError, ValueError, TrainingProvenanceError) as exc:
            checks[key] = "FAIL"
            errors.append(f"Model artifact {index} could not be verified: {exc}")
            continue
        hash_ok = (
            isinstance(artifact.get("sha256"), str)
            and len(artifact["sha256"]) == 64
            and artifact["sha256"] == snapshot["sha256"]
        )
        size_ok = artifact.get("size_bytes") == snapshot["size_bytes"]
        checks[f"{key}_sha256"] = "PASS" if hash_ok else "FAIL"
        checks[f"{key}_size"] = "PASS" if size_ok else "FAIL"
        if not hash_ok:
            errors.append(f"Model artifact {artifact.get('path')!r} SHA-256 differs from the manifest.")
        if not size_ok:
            errors.append(f"Model artifact {artifact.get('path')!r} byte size differs from the manifest.")
    if not artifacts:
        checks["model_artifacts_present"] = "WARNING"
        warnings.append("No exported model artifact was bound to this training run.")
    else:
        checks["model_artifacts_present"] = "PASS"

    if not run.get("code_revision"):
        checks["code_revision"] = "WARNING"
        warnings.append("A local Git code revision was not available for this run.")
    else:
        checks["code_revision"] = "PASS"

    source_provenance = payload.get("source_provenance")
    if not isinstance(source_provenance, dict):
        source_provenance = {}
    entrypoint_record = source_provenance.get("training_entrypoint_file")
    if isinstance(entrypoint_record, dict):
        try:
            entrypoint_path = _safe_project_path(
                root, entrypoint_record.get("path"), must_exist=True
            )
            entrypoint_snapshot = _file_snapshot(entrypoint_path)
            entrypoint_ok = (
                entrypoint_record.get("sha256") == entrypoint_snapshot["sha256"]
                and entrypoint_record.get("size_bytes") == entrypoint_snapshot["size_bytes"]
            )
        except (OSError, ValueError, TrainingProvenanceError):
            entrypoint_ok = False
        checks["training_entrypoint_source"] = "PASS" if entrypoint_ok else "FAIL"
        if not entrypoint_ok:
            errors.append("Training entrypoint source file is missing or has changed.")
    else:
        checks["training_entrypoint_source"] = "WARNING"
        warnings.append("The training entrypoint was not bound to a readable source file.")

    dependency_records = source_provenance.get("dependency_files")
    dependency_records = dependency_records if isinstance(dependency_records, list) else []
    for index, dependency in enumerate(dependency_records):
        if not isinstance(dependency, dict):
            checks[f"dependency_file_{index}"] = "FAIL"
            errors.append(f"Dependency file record {index} is invalid.")
            continue
        try:
            dependency_path = _safe_project_path(
                root, dependency.get("path"), must_exist=True
            )
            dependency_snapshot = _file_snapshot(dependency_path)
            dependency_ok = (
                dependency.get("sha256") == dependency_snapshot["sha256"]
                and dependency.get("size_bytes") == dependency_snapshot["size_bytes"]
            )
        except (OSError, ValueError, TrainingProvenanceError):
            dependency_ok = False
        checks[f"dependency_file_{index}"] = "PASS" if dependency_ok else "FAIL"
        if not dependency_ok:
            errors.append(
                f"Dependency file {dependency.get('path')!r} is missing or has changed."
            )
    if not dependency_records:
        checks["dependency_files"] = "WARNING"
        warnings.append("No dependency lock or project metadata file was bound to this run.")
    else:
        checks["dependency_files"] = "PASS"

    status = "FAIL" if errors else ("WARNING" if warnings else "PASS")
    summary = (
        f"Verified training run {run_id!r}: {len(datasets_by_id)} datasets, "
        f"{len(splits)} split records, {len(fit_records)} fit operations and "
        f"{len(artifacts)} model artifacts."
    )
    return {
        "status": status,
        "summary": summary,
        "run_id": run_id,
        "checks": checks,
        "errors": errors,
        "warnings": warnings,
        "counts": {
            "datasets": len(datasets_by_id),
            "splits": len(splits),
            "fit_operations": len(fit_records),
            "transformations": len(transforms),
            "model_artifacts": len(artifacts),
        },
    }
