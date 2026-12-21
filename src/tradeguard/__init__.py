"""TradeGuard: practical validation utilities for trading ML systems."""

from tradeguard.data import DataValidationReport, validate_mtf_alignment, validate_ohlcv
from tradeguard.execution import ExecutionConfig, Quote, RoundTripResult, simulate_round_trip
from tradeguard.onnx_tools import ComparisonReport, compare_outputs, inspect_onnx, run_onnx

__all__ = [
    "ComparisonReport", "DataValidationReport", "ExecutionConfig", "Quote", "RoundTripResult",
    "compare_outputs", "inspect_onnx", "run_onnx", "simulate_round_trip",
    "validate_mtf_alignment", "validate_ohlcv",
]

__version__ = "0.1.0"
