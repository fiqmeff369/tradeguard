import sys
import types
from pathlib import Path

import pytest

from tradeguard.integrations import (
    fit_catboost,
    fit_lightning,
    record_huggingface_dataset,
    record_tensorflow_dataset,
    run_training_callable,
    train_huggingface,
    train_lightgbm,
)
from tradeguard.training import TrainingRun


def _prepare(root: Path) -> None:
    (root / "rows.csv").write_text(
        "sample_id,split,value\na,train,1\nb,train,2\n",
        encoding="utf-8",
    )


def _register_training_split(run: TrainingRun) -> str:
    dataset_id = run.register_dataset("rows.csv")
    run.record_split(dataset_id, "train", ["a", "b"])
    return dataset_id


def test_generic_training_callable_supports_non_builtin_frameworks(tmp_path):
    _prepare(tmp_path)
    returned = object()
    calls = []
    with TrainingRun(tmp_path) as run:
        dataset_id = _register_training_split(run)
        value = run_training_callable(
            run,
            lambda: calls.append("jax-step") or returned,
            framework="jax",
            operation="custom_train_step",
            model=object(),
            train_data=[1, 2],
            dataset_id=dataset_id,
            train_row_ids=["a", "b"],
            parameters={"steps": 5},
        )
        assert value is returned
    assert calls == ["jax-step"]


def test_lightning_adapter_records_trainer_fit(tmp_path, monkeypatch):
    _prepare(tmp_path)
    monkeypatch.setitem(sys.modules, "lightning", types.ModuleType("lightning"))

    class Trainer:
        def fit(self, model, **kwargs):
            self.call = (model, kwargs)
            return "fit-result"

    trainer = Trainer()
    model = object()
    with TrainingRun(tmp_path) as run:
        dataset_id = _register_training_split(run)
        result = fit_lightning(
            run,
            trainer,
            model,
            train_dataloaders=[1, 2],
            dataset_id=dataset_id,
            train_row_ids=["a", "b"],
            fit_kwargs={"max_epochs": 2},
        )
    assert result == "fit-result"
    assert trainer.call[0] is model
    assert trainer.call[1]["max_epochs"] == 2
    assert trainer.call[1]["train_dataloaders"] == [1, 2]


def test_lightning_adapter_does_not_misread_loader_count_as_sample_count(tmp_path, monkeypatch):
    _prepare(tmp_path)
    monkeypatch.setitem(sys.modules, "lightning", types.ModuleType("lightning"))

    class SequentialSampler:
        pass

    class Loader:
        def __init__(self):
            self.dataset = ["a", "b"]
            self.sampler = SequentialSampler()
            self.drop_last = False

        def __len__(self):
            return 1  # one batch, not two samples

    class Trainer:
        def fit(self, model, **kwargs):
            return "fit-result"

    with TrainingRun(tmp_path) as run:
        dataset_id = _register_training_split(run)
        result = fit_lightning(
            run,
            Trainer(),
            object(),
            train_dataloaders=[Loader()],
            dataset_id=dataset_id,
            train_row_ids=["a", "b"],
        )
        assert result == "fit-result"

    payload = __import__("json").loads(
        (tmp_path / "artifacts/tradeguard_training_manifest.json").read_text()
    )
    fit = payload["fit_operations"][0]
    assert fit["sample_count_status"] == "NOT_VERIFIABLE"
    assert fit["membership_status"] == "PASS"


def test_lightning_adapter_rejects_datamodule_and_loaders_together(tmp_path, monkeypatch):
    _prepare(tmp_path)
    monkeypatch.setitem(sys.modules, "lightning", types.ModuleType("lightning"))
    with TrainingRun(tmp_path) as run:
        with pytest.raises(ValueError, match="datamodule or explicit dataloaders"):
            fit_lightning(
                run,
                object(),
                object(),
                datamodule=object(),
                train_dataloaders=[1],
            )


def test_huggingface_trainer_adapter_records_train_call(tmp_path, monkeypatch):
    _prepare(tmp_path)
    monkeypatch.setitem(sys.modules, "transformers", types.ModuleType("transformers"))

    class Trainer:
        model = "fake-transformer-model"

        def train(self, **kwargs):
            self.kwargs = kwargs
            return "training-output"

    trainer = Trainer()
    with TrainingRun(tmp_path) as run:
        dataset_id = _register_training_split(run)
        result = train_huggingface(
            run,
            trainer,
            train_dataset=[{"input_ids": [1]}, {"input_ids": [2]}],
            dataset_id=dataset_id,
            train_row_ids=["a", "b"],
            train_kwargs={"resume_from_checkpoint": "checkpoint-1"},
        )
    assert result == "training-output"
    assert trainer.kwargs["resume_from_checkpoint"] == "checkpoint-1"


def test_lightgbm_adapter_is_lazy_and_records_training_call(tmp_path, monkeypatch):
    _prepare(tmp_path)
    fake = types.SimpleNamespace(
        train=lambda **kwargs: {
            "rounds": kwargs["num_boost_round"],
            "params": kwargs["params"],
        }
    )
    monkeypatch.setitem(sys.modules, "lightgbm", fake)
    with TrainingRun(tmp_path) as run:
        dataset_id = _register_training_split(run)
        result = train_lightgbm(
            run,
            {"objective": "binary"},
            object(),
            dataset_id=dataset_id,
            train_row_ids=["a", "b"],
            num_boost_round=9,
        )
    assert result["rounds"] == 9
    assert result["params"]["objective"] == "binary"


def test_catboost_adapter_wraps_fit_without_framework_dependency_in_core(tmp_path, monkeypatch):
    _prepare(tmp_path)
    monkeypatch.setitem(sys.modules, "catboost", types.ModuleType("catboost"))

    class Model:
        def fit(self, X, y=None, **kwargs):
            self.call = (X, y, kwargs)
            return self

    model = Model()
    with TrainingRun(tmp_path) as run:
        dataset_id = _register_training_split(run)
        result = fit_catboost(
            run,
            model,
            [[1], [2]],
            [0, 1],
            dataset_id=dataset_id,
            train_row_ids=["a", "b"],
            fit_kwargs={"verbose": False},
        )
    assert result is model
    assert model.call[2]["verbose"] is False


def test_tensorflow_dataset_adapter_records_cardinality_and_element_spec(tmp_path):
    _prepare(tmp_path)

    class TensorSpec:
        shape = (None, 4)
        dtype = "float32"

    class Dataset:
        element_spec = {"features": TensorSpec(), "label": TensorSpec()}

        def cardinality(self):
            return 12

    with TrainingRun(tmp_path) as run:
        dataset_id = run.register_dataset("rows.csv")
        record = record_tensorflow_dataset(
            run,
            Dataset(),
            dataset_id=dataset_id,
            split_name="train",
            row_ids=["a", "b"],
        )
    assert record["cardinality"] == 12
    assert record["element_spec"]["features"]["dtype"] == "float32"


def test_huggingface_dataset_adapter_records_schema_fingerprint_and_ids(tmp_path):
    _prepare(tmp_path)

    class HuggingFaceDataset:
        num_rows = 2
        column_names = ["sample_id", "input_ids"]
        features = {"sample_id": "string", "input_ids": "sequence<int>"}
        _fingerprint = "f00dbabe"
        format = {"type": None}
        columns = {
            "sample_id": ["a", "b"],
            "input_ids": [[1, 2], [3, 4]],
        }

        def __getitem__(self, key):
            return self.columns[key]

    with TrainingRun(tmp_path) as run:
        dataset_id = run.register_dataset("rows.csv")
        record = record_huggingface_dataset(
            run,
            HuggingFaceDataset(),
            dataset_id=dataset_id,
            split_name="train",
            row_id_column="sample_id",
        )
    assert record["fingerprint"] == "f00dbabe"
    assert record["row_count"] == 2
    assert record["split"]["row_count"] == 2


def test_huggingface_dataset_adapter_rejects_ambiguous_sample_ids(tmp_path):
    _prepare(tmp_path)
    with TrainingRun(tmp_path) as run:
        dataset_id = _register_training_split(run)
        with pytest.raises(ValueError, match="row_ids or row_id_column"):
            record_huggingface_dataset(
                run,
                object(),
                dataset_id=dataset_id,
                row_id_column="sample_id",
                row_ids=["a", "b"],
            )
