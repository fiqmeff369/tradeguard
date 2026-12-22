"""ONNX inspection and numerical equivalence checks."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping

import numpy as np


@dataclass(frozen=True)
class ComparisonReport:
    passed: bool
    outputs_checked: int
    errors: tuple[str, ...]
    metrics: dict[str, dict[str, float | int | bool]]

    def to_dict(self) -> dict:
        return asdict(self)


def compare_outputs(reference: Mapping[str, Any], actual: Mapping[str, Any], *, atol: float = 1e-5, rtol: float = 1e-4) -> ComparisonReport:
    """Compare named output tensors using NumPy tolerance rules."""
    if not np.isfinite(atol) or not np.isfinite(rtol) or atol < 0 or rtol < 0:
        raise ValueError("atol and rtol must be finite non-negative numbers")
    errors: list[str] = []
    metrics: dict[str, dict[str, float | int | bool]] = {}
    ref_keys, actual_keys = set(reference), set(actual)
    if not ref_keys and not actual_keys:
        errors.append("No outputs were supplied for comparison")
    for missing in sorted(ref_keys - actual_keys):
        errors.append(f"Missing actual output: {missing}")
    for extra in sorted(actual_keys - ref_keys):
        errors.append(f"Unexpected actual output: {extra}")
    for name in sorted(ref_keys & actual_keys):
        ref, got = np.asarray(reference[name]), np.asarray(actual[name])
        if ref.shape != got.shape:
            errors.append(f"{name}: shape mismatch reference={ref.shape}, actual={got.shape}")
            continue
        if not np.issubdtype(ref.dtype, np.number) or not np.issubdtype(got.dtype, np.number):
            errors.append(f"{name}: both outputs must have numeric dtypes")
            continue
        if not np.isfinite(ref).all() or not np.isfinite(got).all():
            errors.append(f"{name}: NaN or infinite values detected")
            continue
        diff = np.abs(ref.astype(np.float64) - got.astype(np.float64))
        max_abs = float(diff.max()) if diff.size else 0.0
        mean_abs = float(diff.mean()) if diff.size else 0.0
        denom = np.maximum(np.abs(ref.astype(np.float64)), np.finfo(np.float64).eps)
        max_rel = float((diff / denom).max()) if diff.size else 0.0
        passed = bool(np.allclose(ref, got, atol=atol, rtol=rtol, equal_nan=False))
        metrics[name] = {"passed": passed, "elements": int(ref.size), "max_abs_error": max_abs, "mean_abs_error": mean_abs, "max_rel_error": max_rel}
        if not passed:
            errors.append(f"{name}: values exceed atol={atol} and rtol={rtol}")
    return ComparisonReport(not errors, len(metrics), tuple(errors), metrics)


def inspect_onnx(model_path: str) -> dict:
    """Return ONNX input/output metadata. Requires the ``onnx`` extra."""
    try:
        import onnx
        from onnx import TensorProto
    except ImportError as exc:
        raise RuntimeError("Install ONNX support with: pip install 'tradeguard-toolkit[onnx]'") from exc
    model = onnx.load(model_path)
    onnx.checker.check_model(model)
    initializer_names = {item.name for item in model.graph.initializer}
    def describe(value_info) -> dict:
        tensor = value_info.type.tensor_type
        dims = [d.dim_value if d.HasField("dim_value") else d.dim_param or None for d in tensor.shape.dim]
        try:
            dtype = TensorProto.DataType.Name(tensor.elem_type)
        except ValueError:
            dtype = f"UNKNOWN_{tensor.elem_type}"
        return {"name": value_info.name, "dtype": dtype, "shape": dims}
    inputs = [describe(item) for item in model.graph.input if item.name not in initializer_names]
    outputs = [describe(item) for item in model.graph.output]
    return {"ir_version": model.ir_version, "opset_imports": [{"domain": item.domain or "ai.onnx", "version": item.version} for item in model.opset_import], "node_count": len(model.graph.node), "initializer_count": len(model.graph.initializer), "inputs": inputs, "outputs": outputs}


def run_onnx(model_path: str, inputs: Mapping[str, Any], *, providers: list[str] | None = None) -> dict[str, np.ndarray]:
    """Run ONNX inference; inputs must already be prepared exactly as in reference runtime."""
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError("Install ONNX support with: pip install 'tradeguard-toolkit[onnx]'") from exc
    session = ort.InferenceSession(model_path, providers=providers)
    expected, supplied = {item.name for item in session.get_inputs()}, set(inputs)
    if expected != supplied:
        raise ValueError(f"ONNX input names mismatch; expected={sorted(expected)}, supplied={sorted(supplied)}")
    feed = {name: np.asarray(value) for name, value in inputs.items()}
    metadata = {item.name: item for item in session.get_inputs()}
    for name, value in feed.items():
        if np.issubdtype(value.dtype, np.number) and not np.isfinite(value).all():
            raise ValueError(f"ONNX input {name!r} contains NaN or infinite values")
        expected_shape = metadata[name].shape
        if len(value.shape) != len(expected_shape):
            raise ValueError(
                f"ONNX input {name!r} rank mismatch; expected={len(expected_shape)}, supplied={len(value.shape)}"
            )
        for axis, (expected_dim, actual_dim) in enumerate(zip(expected_shape, value.shape)):
            if isinstance(expected_dim, int) and expected_dim > 0 and expected_dim != actual_dim:
                raise ValueError(
                    f"ONNX input {name!r} dimension {axis} mismatch; expected={expected_dim}, supplied={actual_dim}"
                )
    outputs = session.run(None, feed)
    return {meta.name: np.asarray(value) for meta, value in zip(session.get_outputs(), outputs)}
