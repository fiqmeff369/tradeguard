# TradeGuard Studio — Quick Audit Guide

TradeGuard Studio is designed around a project-first workflow. Instead of uploading files one by one, choose the folder containing a trading project and run one Quick Audit.

## Start the desktop application

1. Download the Windows installer from the latest verified TradeGuard GitHub Release or Actions artifact.
2. Run the installer and follow the setup screens.
3. Open TradeGuard Studio from the Windows Start Menu.

The packaged desktop application does not require end users to install Python or run terminal commands.

## Run a Quick Audit

1. Open **Quick Audit**.
2. Click **Choose folder…** and select the top-level project folder.
3. Review the automatic file discovery preview.
4. Click **Run Quick Audit**.
5. Review the PASS, WARNING, FAIL and NOT RUN results.
6. Open **Technical details** on any result when you need the metrics or raw diagnostic data.
7. Use **Export JSON report** to save a copy you can share or archive.

TradeGuard scans supported files inside subfolders while skipping common generated folders such as `.git`, virtual environments, caches, build and distribution folders.

## What it can check automatically

### OHLCV market data

For CSV files with recognizable timestamp, open, high, low and close columns, TradeGuard reads only the required columns in 100,000-row chunks by default. It does not load the entire OHLCV table into memory. It checks:
- invalid or missing timestamps;
- duplicate and out-of-order timestamps;
- non-numeric or missing OHLCV values;
- invalid high/low relationships;
- negative and zero volume, when a volume column exists;
- gaps against a timeframe inferred from common filename tokens such as M1, M5, M15, M30, H1 and H4;
- descriptive price/volume statistics, date coverage and spread percentiles (p50/p90/p95/p99) when a recognized spread column exists.
- exact duplicate timestamp counts using a temporary disk-backed SQLite index, which is deleted after the audit.
- counts, extrema and means over all valid numeric values. Median and spread quantiles use a deterministic bounded sample when the dataset is larger than the sample limit; the report identifies when they are approximate.

Market-session gaps are warnings. They should not automatically be treated as bad data.

### Multi-timeframe timestamp availability

For CSV files containing a decision timestamp and explicitly named availability columns (for example `m15_available_at`), TradeGuard streams the required timestamp columns in chunks and flags a source timestamp later than the decision timestamp.

The availability columns must represent the moment the feature became observable—normally candle close, not candle open. This check does not prove that indicator calculations, labels, scaling or feature-generation code are free from future leakage.

### ONNX graph inspection

Every discovered `.onnx` file is loaded and checked using the ONNX structural checker. The report lists inputs, outputs, dtypes, tensor shapes, nodes, initializers and opset imports.

When input types and dimensions are supported and fully static, TradeGuard also attempts a bounded synthetic zero-input ONNX Runtime smoke test and checks numeric outputs for NaN/Infinity. Dynamic or unsupported input shapes are marked NOT RUN. This synthetic test does not prove representative-input stability or PyTorch/ONNX/MT5 output parity, correct feature order, preprocessing or trading performance.

### Python AST and Jupyter pipeline analysis

When Python source or Jupyter notebooks are present, TradeGuard parses them with Python's AST. Notebook code cells are analyzed in notebook order, with file, line and cell references. The analyzer does not import, execute, or evaluate project code or notebook cells.

The static checks include:
- scaler/transformer fit calls that appear before a split call in the same lexical scope;
- scaler fit calls whose input is not identified as a training-only variable;
- recognizable outputs from `train_test_split` and propagation of training-subset provenance through direct assignments and selected feature transformations;
- random or non-temporal splitters, including the default shuffle behavior of `train_test_split`;
- selected feature engineering operations such as shift, rolling, diff, pct_change, resample, merge/join, backfill/fillna, interpolation and expanding windows;
- explicit target-versus-feature contract checks when `pipeline_audit.target_column` and `pipeline_audit.feature_columns` are provided;
- a bounded direct source-to-output dependency graph for assignments, with call names and lexical scope.

Example:

```json
{
  "pipeline_audit": {
    "target_column": "future_return",
    "feature_columns": ["open", "high", "low", "close", "volume"]
  }
}
```

Potentially unsafe code patterns are **WARNING** findings with file/line/cell evidence. A source scan that finishes without configured findings remains **NOT RUN** at the project-safety level: static analysis cannot prove how dynamic code behaves or which values reach the model at runtime. The analyzer reports direct AST assignment edges (bounded to 20,000 per file), not runtime tensor lineage. It does not resolve arbitrary function calls, dynamic imports, or aliases through complex control flow. A syntactically invalid notebook cell is reported and skipped, while later code cells remain eligible for inspection. A negative shift can be intentional label construction; inspect its data-flow use before deciding.

### Actual row-level train/validation/test audit

For a CSV containing the actual partition assignment for every sample, configure `row_level_temporal_audit` in the project-root `tradeguard_audit.json`:

```json
{
  "row_level_temporal_audit": {
    "dataset_csv": "data/training_rows.csv",
    "timestamp_column": "decision_time",
    "split_column": "split",
    "split_values": {
      "train": "train",
      "validation": "val",
      "test": "test"
    },
    "row_id_column": "sample_id",
    "label_end_time_column": "label_end_time",
    "label_horizon_minutes_column": "label_horizon_minutes",
    "purge_minutes": 90,
    "embargo_minutes": 30,
    "embargo_after_splits": ["validation"]
  }
}
```

The order of keys in `split_values` is the chronological partition order. The CSV is read in chunks. Exact duplicate row-ID and timestamp-overlap indexes are stored temporarily on disk and deleted after the run.

Checks include:
- actual row counts in each partition, missing/unknown partition labels and invalid timestamps;
- chronological partition ranges and timestamp values shared by multiple partitions;
- repeated sample IDs within or across partitions;
- label-end timestamps earlier than decision time;
- per-row or fixed label horizon validation, including comparison against actual label-end timestamps when both are supplied;
- label windows that reach or cross the first decision timestamp in the next partition;
- purge gap and configured embargo gap.

You may provide either a fixed `label_horizon_minutes` or a `label_horizon_minutes_column`. If both a label-end timestamp and a horizon are configured, TradeGuard checks that their durations agree within `label_horizon_tolerance_seconds` (default 1 second).

Purge is measured from the previous partition's latest label end when available; otherwise it uses that partition's latest decision timestamp. Embargo is measured from the previous partition's latest decision timestamp and applies only to split names listed in `embargo_after_splits`. These are explicit, auditable definitions; they are not an implementation of every purged/embargoed cross-validation algorithm.

The configured CSV and split column must be the ones the training run actually consumed. Without a row ID, label-end/horizon metadata, or gap configuration, the corresponding checks remain **NOT RUN**. Even a successful row-level CSV audit cannot prove that a training script used exactly that file, that a scaler was fitted only on those rows, or that feature engineering was causal at runtime.


### Interprocedural provenance across helper functions

TradeGuard 0.6.0 adds bounded interprocedural AST summaries for project-local Python modules. It can follow selected train_test_split training-subset provenance through helper-function parameters, return values, direct assignments and imports between files. It also checks helper functions that fit a scaler/transformer on a parameter and evaluates the visible call sites to see whether the argument can be traced back to a training output.

For example, a pipeline may split in one function, generate features in another, and fit a scaler in a third. TradeGuard can connect those source-level edges without importing or executing any of the project modules. train_test_split outputs are interpreted in their documented alternating order: training output, test/validation output, then training output, test/validation output for each additional array.

The analysis is conservative and bounded. It does not resolve dynamic dispatch, reflection, monkey-patching, arbitrary mutable containers, complex runtime tensor transformations or every branch condition. A static training-provenance path is not proof that the runtime tensor contains only the intended rows.

### Bind the row audit to the training pipeline's exported dataset manifest

A row-level audit can now be connected to a manifest generated by the training pipeline for the exact CSV it passes to its data loader. Export the manifest after the final training-row CSV is materialized, using the same path that the training code loads:

~~~python
from tradeguard.dataset_manifest import export_dataset_manifest

export_dataset_manifest(
    project_folder=PROJECT_ROOT,
    dataset_csv="data/training_rows.csv",
    manifest_json="artifacts/tradeguard_dataset_manifest.json",
    timestamp_column="decision_time",
    split_column="split",
    split_values={
        "train": "train",
        "validation": "val",
        "test": "test",
    },
    row_id_column="sample_id",
    pipeline_run_id=TRAINING_RUN_ID,  # unique ID for this actual training run
    training_entrypoint="train.py",
    model_artifacts=["artifacts/model.onnx"],
)
~~~

pipeline_run_id must be supplied by the training run (for example, a UUID or your experiment tracker run ID). model_artifacts is optional descriptive metadata; the manifest exporter does not load or validate the model files.

Configure both checks in the project's tradeguard_audit.json:

~~~json
{
  "row_level_temporal_audit": {
    "dataset_csv": "data/training_rows.csv",
    "timestamp_column": "decision_time",
    "split_column": "split",
    "split_values": {
      "train": "train",
      "validation": "val",
      "test": "test"
    },
    "row_id_column": "sample_id",
    "label_end_time_column": "label_end_time",
    "label_horizon_minutes_column": "label_horizon_minutes",
    "purge_minutes": 90,
    "embargo_minutes": 30,
    "embargo_after_splits": ["validation"]
  },
  "dataset_manifest_audit": {
    "manifest_json": "artifacts/tradeguard_dataset_manifest.json",
    "require_pipeline_run_id": true,
    "expected_pipeline_run_id": "deepfusion-run-2026-12-22-001"
  }
}
~~~

The manifest records the dataset's raw-file SHA-256, byte size, ordered column schema, total rows, per-split row counts, split mapping, unique pipeline-run ID and an order-independent SHA-256 digest of the row-ID multiset within each split. The row-level audit computes the same per-split identity digests while streaming the CSV. Quick Audit compares these records and fails when the dataset bytes, path, columns, row counts, split contract or row identities do not match.

The row-ID digest preserves duplicate occurrences. TradeGuard also reports duplicate IDs as a row-level issue. Keep sample_id stable and present for every row. When you know the expected training execution, set expected_pipeline_run_id so an older or unrelated manifest cannot silently be accepted. If the data is transformed, filtered, reordered into a new file or regenerated after manifest export, regenerate the manifest against that final file and ensure the training loader uses that exact path.

This establishes a verifiable link between the manifest and the audited CSV. It still cannot prove that an arbitrary Python training process actually loaded that file: the training pipeline must call the exporter on the exact path consumed by its data loader and use the correct run identifier. Manifest equality is strong file/row evidence, not runtime instrumentation or a guarantee of model integrity.

### Explicit execution scenarios

An optional `tradeguard_audit.json` file in the project root can define one or more scenarios. Example:

```json
{
  "temporal_splits": {
    "train": {"start": "2024-01-01", "end": "2025-01-01"},
    "validation": {"start": "2025-01-01T01:30:00Z", "end": "2025-07-01"},
    "test": {"start": "2025-07-01T01:30:00Z", "end": "2026-01-01"},
    "purge_minutes": 90
  },
  "execution_scenarios": [
    {
      "name": "XAUUSD long example",
      "side": "long",
      "entry_bid": 2000.0,
      "entry_ask": 2000.2,
      "exit_bid": 2001.0,
      "exit_ask": 2001.2,
      "lots": 0.01,
      "contract_size": 100,
      "slippage_price": 0.05,
      "commission_per_lot_per_side": 3.5,
      "swap": -0.01
    }
  ]
}
```

All prices and costs must use consistent units. Swap is a signed cash amount for the whole position. This is a simplified round-trip estimate, not broker execution replay. Missing or invalid assumptions are never silently replaced with a profitable default.

### Checkpoint and tensor files

PyTorch checkpoints (`.pt`, `.pth`, `.ckpt`) and NPZ tensor archives are identified, but they are not loaded or compared automatically in this version. Their results are marked **NOT RUN**, not PASS.

## Understanding the results

- **PASS:** the selected automated check completed without finding an issue in its scope.
- **WARNING:** the check completed, but there is something to review, such as market-session gaps.
- **FAIL:** the check found an issue or could not inspect a supported ONNX file.
- **NOT RUN:** the file was found, but the current version does not have enough information or the required check is not implemented.

A project can have passing checks and still require review. TradeGuard never treats an unavailable check as a pass.

## Reports and privacy

Audit history is stored locally in the user's `.tradeguard/reports` folder and can be viewed in **Audit Reports** after restarting the application. The project folder, dataset files and model files are processed locally and are not uploaded to a TradeGuard server.

## Current limitations

- CSV quantiles on large datasets are estimates from a bounded deterministic sample; counts, extrema, means and duplicate timestamp counts use all rows.
- General file inventory evidence records relative source path, size and modification time without hashing every discovered file. The optional dataset-manifest workflow explicitly computes SHA-256 for the selected training CSV and confirms the row-level audit and manifest refer to the same stable bytes.
- Project discovery is capped at 20,000 supported files per audit; reaching the cap is reported as NOT RUN for the unscanned remainder.
- AST, notebook and interprocedural scanning is static and does not execute user code or prove runtime tensor data flow. Clean scans are NOT RUN at the project-safety level.
- Row-level temporal audit validates the configured CSV and split column. Manifest binding adds byte-for-byte and row-identity evidence, but the training pipeline must call the exporter for the exact path its loader consumes. Dynamic preprocessing and runtime scaler inputs still require review.
- ONNX synthetic smoke tests are not representative input tests or PyTorch/ONNX/MT5 parity checks.
- Execution scenarios use supplied assumptions and are not tick-level broker execution replay.
- PyTorch-to-ONNX-to-MT5 parity still needs identical reference tensors and outputs from each runtime.
- PyTorch checkpoints are discovered but not loaded or compared automatically.

TradeGuard is a validation toolkit, not a trading bot, broker connection or profitability guarantee.
