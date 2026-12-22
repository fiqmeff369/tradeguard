import json
import sys
import types
from pathlib import Path

import pytest

from tradeguard.integrations import (
    fit_keras,
    fit_sklearn,
    record_framework_dataset,
    run_pytorch_training,
    train_xgboost,
)
from tradeguard.training import (
    ROW_ID_DIGEST_ALGORITHM,
    TRAINING_MANIFEST_SCHEMA,
    TrainingProvenanceError,
    TrainingRun,
)


def _dataset(root: Path) -> Path:
    source = root / "training.csv"
    source.write_text("sample_id,split,value\na,train,1\nb,train,2\nc,val,3\n", encoding="utf-8")
    return source


def test_training_run_binds_dataset_split_fit_and_model_artifact(tmp_path):
    _dataset(tmp_path)
    model = tmp_path / "model.bin"
    model.write_bytes(b"model-weights")

    with TrainingRun(
        tmp_path,
        run_id="unit-test-run",
        framework="custom",
        training_entrypoint="train.py",
        config={"learning_rate": 0.001},
        seed={"python": 7, "numpy": 7},
    ) as run:
        dataset_id = run.register_dataset("training.csv")
        split = run.record_split(dataset_id, "train", ["a", "b"])
        fit = run.record_preprocessing_fit(
            "StandardScaler",
            dataset_id=dataset_id,
            fit_row_ids=["a", "b"],
            library="scikit-learn",
        )
        run.record_feature_schema(["open", "close"], dtypes={"open": "float32", "close": "float32"})
        run.record_transform("normalize", input_dataset_ids=[dataset_id], library="custom")
        artifact = run.record_model_artifact("model.bin", framework="custom")

    payload = json.loads((tmp_path / "artifacts/tradeguard_training_manifest.json").read_text())
    assert payload["schema"] == TRAINING_MANIFEST_SCHEMA
    assert payload["schema_version"] == 1
    assert payload["run"]["run_id"] == "unit-test-run"
    assert payload["run"]["status"] == "COMPLETED"
    assert payload["run"]["config"]["learning_rate"] == 0.001
    assert payload["datasets"][0]["sha256"]
    assert payload["datasets"][0]["row_count"] == 3
    assert split["row_count"] == 2
    assert split["row_id_digest_algorithm"] == ROW_ID_DIGEST_ALGORITHM
    assert fit["membership_status"] == "PASS"
    assert payload["preprocessing"][0]["membership_status"] == "PASS"
    assert payload["feature_schema"]["feature_names"] == ["open", "close"]
    assert payload["transformations"][0]["operation"] == "normalize"
    assert artifact["sha256"] == payload["model_artifacts"][0]["sha256"]


def test_load_dataset_records_exact_loader_input_and_loaded_object(tmp_path):
    _dataset(tmp_path)
    seen = []

    def loader(path):
        seen.append(Path(path).resolve())
        return path.read_text(encoding="utf-8").splitlines()

    with TrainingRun(tmp_path) as run:
        dataset_id, loaded = run.load_dataset("training.csv", loader)
        assert dataset_id == "training.csv"
        assert len(loaded) == 4
        assert seen == [(tmp_path / "training.csv").resolve()]

    payload = json.loads((tmp_path / "artifacts/tradeguard_training_manifest.json").read_text())
    event = next(item for item in payload["events"] if item["event_type"] == "dataset_loader_completed")
    assert event["payload"]["dataset_sha256"] == payload["datasets"][0]["sha256"]
    assert event["payload"]["loaded_length"] == 4


def test_fit_preprocessor_blocks_rows_outside_train_split(tmp_path):
    _dataset(tmp_path)

    class Transformer:
        fitted = False

        def fit(self, X):
            self.fitted = True
            return self

    with TrainingRun(tmp_path) as run:
        dataset_id = run.register_dataset("training.csv")
        run.record_split(dataset_id, "train", ["a", "b"])
        transformer = Transformer()
        with pytest.raises(TrainingProvenanceError, match="Preprocessor fit blocked"):
            run.fit_preprocessor(
                transformer,
                [[1], [3]],
                dataset_id=dataset_id,
                fit_row_ids=["a", "c"],
            )
        assert transformer.fitted is False


def test_apply_transform_records_actual_output_metadata(tmp_path):
    _dataset(tmp_path)
    with TrainingRun(tmp_path) as run:
        dataset_id = run.register_dataset("training.csv")
        output = run.apply_transform(
            "double_values",
            [1, 2],
            lambda values: [item * 2 for item in values],
            input_dataset_ids=[dataset_id],
            library="custom",
        )
        assert output == [2, 4]

    payload = json.loads((tmp_path / "artifacts/tradeguard_training_manifest.json").read_text())
    transform = payload["transformations"][0]
    assert transform["operation"] == "double_values"
    assert transform["metadata"]["output_length"] == 2


def test_split_digest_is_order_independent_and_duplicate_aware(tmp_path):
    _dataset(tmp_path)
    with TrainingRun(tmp_path) as run:
        dataset_id = run.register_dataset("training.csv")
        left = run.record_split(dataset_id, "left", ["a", "b", "a"])
        right = run.record_split(dataset_id, "right", ["b", "a", "a"])
    assert left["row_id_digest"] == right["row_id_digest"]
    assert left["row_count"] == 3
    assert left["unique_row_id_count"] == 2
    assert left["duplicate_row_id_count"] == 1


def test_split_records_overlap_between_partitions(tmp_path):
    _dataset(tmp_path)
    with TrainingRun(tmp_path) as run:
        dataset_id = run.register_dataset("training.csv")
        run.record_split(dataset_id, "train", ["a", "b"])
        validation = run.record_split(dataset_id, "validation", ["b", "c"])
    assert validation["status"] == "WARNING"
    assert validation["overlap_count_with_other_splits"] == 1


def test_split_frames_extract_actual_sample_ids_without_leaking_them(tmp_path):
    _dataset(tmp_path)
    with TrainingRun(tmp_path) as run:
        dataset_id = run.register_dataset("training.csv")
        splits = run.record_splits_from_frames(
            dataset_id,
            {"train": {"sample_id": ["a", "b"]}, "validation": {"sample_id": ["c"]}},
            row_id_column="sample_id",
        )
        assert splits["train"]["row_count"] == 2
        assert splits["validation"]["row_count"] == 1

    payload = json.loads((tmp_path / "artifacts/tradeguard_training_manifest.json").read_text())
    serialized = json.dumps(payload)
    assert '"a"' not in serialized
    assert '"b"' not in serialized
    assert '"c"' not in serialized


def test_manifest_redacts_secret_like_config_keys(tmp_path):
    _dataset(tmp_path)
    with TrainingRun(
        tmp_path,
        config={"learning_rate": 0.01, "api_key": "do-not-store", "nested": {"password": "hidden"}},
    ):
        pass
    payload = json.loads((tmp_path / "artifacts/tradeguard_training_manifest.json").read_text())
    assert payload["run"]["config"]["api_key"] == "[REDACTED]"
    assert payload["run"]["config"]["nested"]["password"] == "[REDACTED]"
    assert "do-not-store" not in json.dumps(payload)
    assert "hidden" not in json.dumps(payload)


def test_split_rejects_null_and_empty_sample_identities(tmp_path):
    _dataset(tmp_path)
    with TrainingRun(tmp_path) as run:
        dataset_id = run.register_dataset("training.csv")
        with pytest.raises(ValueError, match="null or NaN"):
            run.record_split(dataset_id, "missing", ["a", None])
        with pytest.raises(ValueError, match="null or NaN"):
            run.record_split(dataset_id, "nan", ["a", float("nan")])
        with pytest.raises(ValueError, match="empty strings"):
            run.record_split(dataset_id, "empty", ["a", "  "])


def test_preprocessing_fit_fails_when_ids_are_outside_training_split(tmp_path):
    _dataset(tmp_path)
    with TrainingRun(tmp_path) as run:
        dataset_id = run.register_dataset("training.csv")
        run.record_split(dataset_id, "train", ["a", "b"])
        fit = run.record_preprocessing_fit(
            "leaky_scaler",
            dataset_id=dataset_id,
            fit_row_ids=["a", "c"],
        )
    assert fit["membership_status"] == "FAIL"
    assert "absent" in fit["membership_detail"]


def test_preprocessing_fit_is_not_verifiable_without_ids(tmp_path):
    _dataset(tmp_path)
    with TrainingRun(tmp_path) as run:
        dataset_id = run.register_dataset("training.csv")
        run.record_split(dataset_id, "train", ["a", "b"])
        fit = run.record_preprocessing_fit(
            "unknown_scaler",
            dataset_id=dataset_id,
            fit_row_ids=None,
        )
    assert fit["membership_status"] == "NOT_VERIFIABLE"


def test_training_run_persists_failure_manifest_on_exception(tmp_path):
    _dataset(tmp_path)
    with pytest.raises(RuntimeError, match="training exploded"):
        with TrainingRun(tmp_path, run_id="failed-run") as run:
            run.register_dataset("training.csv")
            raise RuntimeError("training exploded")
    payload = json.loads((tmp_path / "artifacts/tradeguard_training_manifest.json").read_text())
    assert payload["run"]["status"] == "FAILED"
    assert payload["events"][-1]["payload"]["exception_type"] == "RuntimeError"


def test_training_manifest_rejects_project_path_traversal(tmp_path):
    outside = tmp_path.parent / "outside.csv"
    outside.write_text("id,value\n1,2\n", encoding="utf-8")
    with TrainingRun(tmp_path) as run:
        with pytest.raises(ValueError, match="inside the project folder"):
            run.register_dataset("../outside.csv")


def test_training_run_rejects_use_after_finalization(tmp_path):
    _dataset(tmp_path)
    with TrainingRun(tmp_path) as run:
        run.register_dataset("training.csv")
    with pytest.raises(TrainingProvenanceError, match="finalized"):
        run.record_event("too_late")


class _Estimator:
    def fit(self, X, y=None, **kwargs):
        self.seen = (X, y, kwargs)
        return self


def test_sklearn_adapter_flags_sample_id_count_mismatch(tmp_path):
    _dataset(tmp_path)
    with TrainingRun(tmp_path, framework="scikit-learn") as run:
        dataset_id = run.register_dataset("training.csv")
        run.record_split(dataset_id, "train", ["a", "b"])
        fit_sklearn(
            run,
            _Estimator(),
            [[1.0], [2.0]],
            [0, 1],
            dataset_id=dataset_id,
            train_row_ids=["a"],
        )
    payload = json.loads((tmp_path / "artifacts/tradeguard_training_manifest.json").read_text())
    fit = payload["fit_operations"][0]
    assert fit["expected_sample_count"] == 2
    assert fit["fit_row_count"] == 1
    assert fit["sample_count_status"] == "FAIL"
    assert fit["membership_status"] == "FAIL"


def test_sklearn_adapter_passes_when_input_and_sample_ids_match(tmp_path):
    _dataset(tmp_path)
    with TrainingRun(tmp_path, framework="scikit-learn") as run:
        dataset_id = run.register_dataset("training.csv")
        run.record_split(dataset_id, "train", ["a", "b"])
        fit_sklearn(
            run,
            _Estimator(),
            [[1.0], [2.0]],
            [0, 1],
            dataset_id=dataset_id,
            train_row_ids=["a", "b"],
        )
    payload = json.loads((tmp_path / "artifacts/tradeguard_training_manifest.json").read_text())
    fit = payload["fit_operations"][0]
    assert fit["expected_sample_count"] == 2
    assert fit["sample_count_status"] == "PASS"
    assert fit["membership_status"] == "PASS"


def test_preprocessor_fit_blocks_sample_id_count_mismatch(tmp_path):
    _dataset(tmp_path)

    class Transformer:
        fitted = False

        def fit(self, X):
            self.fitted = True
            return self

    with TrainingRun(tmp_path) as run:
        dataset_id = run.register_dataset("training.csv")
        run.record_split(dataset_id, "train", ["a", "b"])
        transformer = Transformer()
        with pytest.raises(TrainingProvenanceError, match="Preprocessor fit blocked"):
            run.fit_preprocessor(
                transformer,
                [[1.0], [2.0]],
                dataset_id=dataset_id,
                fit_row_ids=["a"],
            )
        assert transformer.fitted is False


def test_sklearn_adapter_records_actual_fit_row_membership(tmp_path):
    _dataset(tmp_path)
    with TrainingRun(tmp_path, framework="scikit-learn") as run:
        dataset_id = run.register_dataset("training.csv")
        run.record_split(dataset_id, "train", ["a", "b"])
        estimator = _Estimator()
        result = fit_sklearn(
            run,
            estimator,
            [[1.0], [2.0]],
            [0, 1],
            dataset_id=dataset_id,
            train_row_ids=["a", "b"],
            fit_kwargs={"sample_weight": [1.0, 1.0]},
        )
        assert result is estimator
    payload = json.loads((tmp_path / "artifacts/tradeguard_training_manifest.json").read_text())
    assert payload["fit_operations"][0]["framework"] == "scikit-learn"
    assert payload["fit_operations"][0]["membership_status"] == "PASS"
    assert estimator.seen[2]["sample_weight"] == [1.0, 1.0]


class _KerasModel:
    def fit(self, x, y=None, **kwargs):
        return {"x": x, "y": y, "kwargs": kwargs}


def test_tensorflow_keras_adapter_wraps_model_fit_without_tensorflow_import(tmp_path):
    _dataset(tmp_path)
    with TrainingRun(tmp_path) as run:
        dataset_id = run.register_dataset("training.csv")
        run.record_split(dataset_id, "train", ["a", "b"])
        history = fit_keras(
            run,
            _KerasModel(),
            [[1], [2]],
            [0, 1],
            dataset_id=dataset_id,
            train_row_ids=["a", "b"],
            fit_kwargs={"epochs": 2},
        )
        assert history["kwargs"]["epochs"] == 2


def test_pytorch_adapter_wraps_custom_training_loop(tmp_path):
    _dataset(tmp_path)
    result = object()
    calls = []
    with TrainingRun(tmp_path) as run:
        dataset_id = run.register_dataset("training.csv")
        run.record_split(dataset_id, "train", ["a", "b"])
        returned = run_pytorch_training(
            run,
            lambda: calls.append("loop") or result,
            model=object(),
            train_dataset=[1, 2],
            dataset_id=dataset_id,
            train_row_ids=["a", "b"],
            parameters={"epochs": 3},
        )
        assert returned is result
    assert calls == ["loop"]


def test_xgboost_adapter_imports_framework_only_when_called(tmp_path, monkeypatch):
    _dataset(tmp_path)
    fake_xgb = types.SimpleNamespace(train=lambda **kwargs: {"rounds": kwargs["num_boost_round"]})
    monkeypatch.setitem(sys.modules, "xgboost", fake_xgb)
    with TrainingRun(tmp_path) as run:
        result = train_xgboost(run, {"max_depth": 3}, object(), num_boost_round=5)
    assert result == {"rounds": 5}


def test_framework_dataset_adapter_records_object_metadata(tmp_path):
    _dataset(tmp_path)
    with TrainingRun(tmp_path) as run:
        dataset_id = run.register_dataset("training.csv")
        record = record_framework_dataset(
            run, [1, 2, 3], framework="pytorch", dataset_id=dataset_id
        )
    assert record["dataset_object"]["length"] == 3
    assert record["split"] is None
