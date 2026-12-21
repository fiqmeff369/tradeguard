import numpy as np
from tradeguard.onnx_tools import compare_outputs

def test_compare_outputs_passes_within_tolerance():
    report = compare_outputs({"prob": np.array([[0.2, 0.8]], dtype=np.float32)}, {"prob": np.array([[0.200001, 0.799999]], dtype=np.float32)})
    assert report.passed
    assert report.outputs_checked == 1

def test_compare_outputs_detects_mismatch():
    report = compare_outputs({"signal": np.array([1.0])}, {"signal": np.array([0.0])})
    assert not report.passed
    assert report.errors
