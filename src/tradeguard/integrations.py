"""Thin, optional runtime adapters for common ML training APIs.

No framework is imported at module load time. The wrappers call the supplied
framework API and record only the call that passes through TradeGuard.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Callable, Iterable, Mapping

from tradeguard.training import TrainingRun


def _describe(value: Any) -> dict[str, Any]:
    description: dict[str, Any] = {"type": f"{type(value).__module__}.{type(value).__qualname__}"}
    shape = getattr(value, "shape", None)
    if shape is not None:
        try:
            description["shape"] = [int(item) if item is not None else None for item in shape]
        except (TypeError, ValueError):
            description["shape"] = repr(shape)[:200]
    try:
        description["length"] = int(len(value))
    except (TypeError, ValueError, AttributeError, OverflowError):
        description["length"] = None
    feature_names = getattr(value, "feature_names_in_", None)
    if feature_names is not None:
        try:
            description["feature_names"] = [str(item) for item in feature_names]
        except TypeError:
            pass
    base = getattr(value, "dataset", None)
    if base is not None and base is not value:
        description["base_dataset_type"] = (
            f"{type(base).__module__}.{type(base).__qualname__}"
        )
        try:
            description["base_dataset_length"] = int(len(base))
        except (TypeError, ValueError, AttributeError, OverflowError):
            description["base_dataset_length"] = None
    return description


@contextmanager
def _tracked_training_call(
    run: TrainingRun,
    *,
    framework: str,
    operation: str,
    model: Any,
    dataset_id: str | None,
    input_data: Any,
    row_ids: Iterable[Any] | None,
    split_name: str,
    parameters: Mapping[str, Any] | None,
):
    model_type = (
        f"{type(model).__module__}.{type(model).__qualname__}" if model is not None else None
    )
    input_description = _describe(input_data)
    if dataset_id is not None:
        run.record_fit_operation(
            operation,
            dataset_id=dataset_id,
            row_ids=row_ids,
            expected_split=split_name,
            stage="model_training",
            framework=framework,
            library=framework,
            parameters=parameters,
        )
    elif row_ids is not None:
        raise ValueError("dataset_id is required when exact row_ids are supplied")
    run.record_event(
        "training_started",
        framework=framework,
        operation=operation,
        model_type=model_type,
        dataset_id=dataset_id,
        input_data=input_description,
        parameters=parameters or {},
    )
    try:
        yield
    except BaseException as exc:
        run.record_event(
            "training_failed",
            framework=framework,
            operation=operation,
            exception_type=type(exc).__name__,
            exception_message=str(exc)[:1000],
        )
        raise
    else:
        run.record_event(
            "training_completed",
            framework=framework,
            operation=operation,
            model_type=model_type,
        )


def record_framework_dataset(
    run: TrainingRun,
    dataset: Any,
    *,
    framework: str,
    dataset_id: str,
    split_name: str | None = None,
    row_ids: Iterable[Any] | None = None,
    role: str = "training",
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Record a runtime dataset object and, optionally, its exact sample IDs.

    Register the backing file first with run.register_dataset. This helper
    observes object type/length/shape; it cannot infer opaque sample IDs.
    """
    run._require_dataset(dataset_id)
    if row_ids is not None:
        if not split_name:
            raise ValueError("split_name is required when row_ids are supplied")
        split = run.record_split(dataset_id, split_name, row_ids)
    else:
        split = None
    record = {
        "framework": str(framework),
        "dataset_id": dataset_id,
        "role": str(role),
        "dataset_object": _describe(dataset),
        "split": split,
        "metadata": dict(metadata or {}),
    }
    run.record_event("framework_dataset_observed", **record)
    return record


def fit_sklearn(
    run: TrainingRun,
    estimator: Any,
    X: Any,
    y: Any = None,
    *,
    dataset_id: str | None = None,
    train_row_ids: Iterable[Any] | None = None,
    split_name: str = "train",
    fit_kwargs: Mapping[str, Any] | None = None,
    parameters: Mapping[str, Any] | None = None,
) -> Any:
    """Call estimator.fit while recording its exact input boundary."""
    with _tracked_training_call(
        run,
        framework="scikit-learn",
        operation="estimator.fit",
        model=estimator,
        dataset_id=dataset_id,
        input_data=X,
        row_ids=train_row_ids,
        split_name=split_name,
        parameters=parameters,
    ):
        if y is None:
            return estimator.fit(X, **dict(fit_kwargs or {}))
        return estimator.fit(X, y, **dict(fit_kwargs or {}))


def fit_keras(
    run: TrainingRun,
    model: Any,
    x: Any,
    y: Any = None,
    *,
    dataset_id: str | None = None,
    train_row_ids: Iterable[Any] | None = None,
    split_name: str = "train",
    fit_kwargs: Mapping[str, Any] | None = None,
    parameters: Mapping[str, Any] | None = None,
) -> Any:
    """Call tf.keras.Model.fit without importing TensorFlow eagerly."""
    with _tracked_training_call(
        run,
        framework="tensorflow",
        operation="keras.Model.fit",
        model=model,
        dataset_id=dataset_id,
        input_data=x,
        row_ids=train_row_ids,
        split_name=split_name,
        parameters=parameters,
    ):
        if y is None:
            return model.fit(x, **dict(fit_kwargs or {}))
        return model.fit(x, y, **dict(fit_kwargs or {}))


def run_pytorch_training(
    run: TrainingRun,
    train_callable: Callable[[], Any],
    *,
    model: Any,
    train_dataset: Any,
    dataset_id: str | None = None,
    train_row_ids: Iterable[Any] | None = None,
    split_name: str = "train",
    parameters: Mapping[str, Any] | None = None,
) -> Any:
    """Execute a user-defined PyTorch loop inside a tracked training boundary.

    PyTorch intentionally has no universal fit API. Pass a zero-argument
    callable containing the existing loop; TradeGuard does not rewrite it.
    """
    if not callable(train_callable):
        raise TypeError("train_callable must be callable")
    if train_row_ids is not None and dataset_id is None:
        raise ValueError("dataset_id is required when train_row_ids are supplied")
    with _tracked_training_call(
        run,
        framework="pytorch",
        operation="custom_training_loop",
        model=model,
        dataset_id=dataset_id,
        input_data=train_dataset,
        row_ids=train_row_ids,
        split_name=split_name,
        parameters=parameters,
    ):
        return train_callable()


def train_xgboost(
    run: TrainingRun,
    params: Mapping[str, Any],
    dtrain: Any,
    *,
    dataset_id: str | None = None,
    train_row_ids: Iterable[Any] | None = None,
    split_name: str = "train",
    num_boost_round: int = 10,
    evals: Any = (),
    **train_kwargs: Any,
) -> Any:
    """Call xgboost.train lazily and record its DMatrix training boundary."""
    try:
        import xgboost
    except ImportError as exc:
        raise ImportError(
            "The XGBoost adapter requires the optional dependency: "
            "pip install tradeguard-toolkit[xgboost]"
        ) from exc
    with _tracked_training_call(
        run,
        framework="xgboost",
        operation="xgboost.train",
        model=None,
        dataset_id=dataset_id,
        input_data=dtrain,
        row_ids=train_row_ids,
        split_name=split_name,
        parameters={
            "params": dict(params),
            "num_boost_round": int(num_boost_round),
        },
    ):
        return xgboost.train(
            params=dict(params),
            dtrain=dtrain,
            num_boost_round=int(num_boost_round),
            evals=evals,
            **train_kwargs,
        )
