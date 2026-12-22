"""TradeGuard: framework-neutral quality and provenance auditing for ML systems."""

from tradeguard.data import DataValidationReport, validate_mtf_alignment, validate_ohlcv
from tradeguard.execution import ExecutionConfig, Quote, RoundTripResult, simulate_round_trip
from tradeguard.onnx_tools import ComparisonReport, compare_outputs, inspect_onnx, run_onnx
from tradeguard.training import TrainingProvenanceError, TrainingRun, audit_training_manifest
from tradeguard.dataset_formats import (
    DatasetFileInfo,
    DatasetFormatAdapter,
    DatasetFormatError,
    available_dataset_formats,
    get_dataset_format_adapter,
    inspect_dataset_file,
    iter_dataset_records,
    register_dataset_format_adapter,
    registered_dataset_extensions,
)

__all__ = [
    "ComparisonReport", "DataValidationReport", "ExecutionConfig", "Quote",
    "RoundTripResult", "TrainingProvenanceError", "TrainingRun",
    "DatasetFileInfo", "DatasetFormatAdapter", "DatasetFormatError",
    "compare_outputs", "inspect_onnx", "run_onnx", "simulate_round_trip",
    "audit_training_manifest", "available_dataset_formats", "get_dataset_format_adapter",
    "inspect_dataset_file", "iter_dataset_records", "register_dataset_format_adapter",
    "registered_dataset_extensions",
    "validate_mtf_alignment", "validate_ohlcv",
]

__version__ = "0.8.0"
