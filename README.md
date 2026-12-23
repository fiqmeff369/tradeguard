# TradeGuard

**The repository, Python package, CLI, desktop application and technical documentation use the TradeGuard name. The GitHub Pages web interface is branded Alpha Fusion Tools.**

**Open-source validation utilities for trading machine-learning systems.**

TradeGuard helps developers inspect four failure points that often get treated separately:

1. **Model deployment:** does an ONNX graph expose the expected inputs and outputs, and do its numerical outputs match a reference implementation?
2. **Market data and leakage:** are OHLCV bars internally consistent, were multi-timeframe features available at decision time, and do declared train/validation/test splits respect chronology and purge gaps?
3. **Execution assumptions:** how do bid/ask spread, adverse slippage, commission, and swap affect a simple round trip?
4. **Training provenance:** can the saved model be traced to the exact registered dataset bytes, split sample IDs, preprocessing fit inputs, run configuration and model artifact?

TradeGuard is a set of composable Python utilities, not an automated trading system, a broker, or a profitability guarantee.

## Current status

0.9.0 — multi-format source provenance and fit-input consistency checks. TradeGuard now streams source identities from CSV, JSONL/NDJSON, SQLite tables/views, Parquet, Feather, Arrow IPC and columnar HDF5 groups. PyArrow and h5py remain optional dependencies. Framework adapters cover PyTorch loops/Lightning, TensorFlow/Keras, scikit-learn, XGBoost, LightGBM, CatBoost and Hugging Face Trainer/Datasets. Where an input's sample count is unambiguous, fit adapters compare it with the supplied sample-ID count and report mismatches rather than accepting inconsistent provenance. See [Generic Training Provenance and Framework Integrations](docs/TRAINING_INTEGRATIONS.md).

## Install

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -e ".[test]"
```

For ONNX graph inspection and inference:

```bash
python -m pip install -e ".[onnx]"
```

Install all optional dependencies:

```bash
python -m pip install -e ".[all]"
```

For Parquet, Feather and Arrow IPC dataset support in a Python environment:

```bash
python -m pip install -e ".[arrow]"
```

For HDF5 source inspection in a Python environment:

~~~bash
python -m pip install -e ".[hdf5]"
~~~

SQLite support uses Python's standard library and needs no extra package. The
native Windows Studio installer bundles PyArrow and h5py for both optional
scientific data formats.

## Native desktop app — TradeGuard Studio

**Recommended for non-technical users:** TradeGuard Studio is packaged as a native Windows desktop application, in the same general download/install/launch flow used by tools such as Netron.

After the Windows desktop build completes, the installer is available as the `TradeGuard-Studio-Windows-Installer` artifact on that workflow run. A public GitHub Release will be published after the release candidate is verified. For the intended end-user flow, download the installer, run it, and open TradeGuard Studio from the Windows Start Menu.

The installer bundles the Python runtime and application dependencies. End users will not need to install Python, use pip, open Command Prompt, or start a browser server. The build pipeline is in [desktop-build.yml](.github/workflows/desktop-build.yml); the installer is not considered released until an actual Windows build has completed and the installer is attached to a GitHub Release.

The native desktop app opens with **Quick Audit**: choose one project folder and run supported checks across market data, Python modules, Jupyter notebooks, ONNX models and optional audit configuration. CSV OHLCV, MTF and row-level temporal checks are processed in bounded chunks. Python and notebook code are parsed, never executed. Row-level audit uses the configured split column and a temporary disk-backed index for exact row-ID and timestamp-overlap checks. Reports include a run ID, timestamps, runtime versions, audit settings and per-check source evidence. Files remain local and are not uploaded to an TradeGuard cloud server.

### Developer options

The Streamlit browser workspace remains available for developers:

```bash
python -m pip install -e ".[studio,onnx]"
tradeguard-studio
```

See [the desktop installation guide](docs/DESKTOP_INSTALL.md) and [the Studio guide](docs/STUDIO_GUIDE.md).

## Web interface — Alpha Fusion Tools (TradeGuard Web)

The Alpha Fusion Tools website provides a GitHub Pages interface for TradeGuard backed by an optional loopback-only
Python connector. The browser exposes CSV OHLCV/MTF checks, generic dataset inspection
(CSV, JSONL, SQLite, Parquet, Feather, Arrow and HDF5), ONNX inspection, and ZIP-based
project audits with training-manifest verification.

The Python engine retains framework-neutral training provenance adapters for
PyTorch, TensorFlow/Keras, scikit-learn, XGBoost, LightGBM, CatBoost, Lightning and
Hugging Face Trainer. These adapters record actual training calls only when a
pipeline explicitly uses TradeGuard' wrappers; the web audit verifies that evidence
and does not execute uploaded code.

See [TradeGuard Web — Hybrid Setup](docs/WEB_HYBRID.md) for installation, optional
dependencies, privacy/security boundaries and GitHub Pages deployment instructions.
Enable **Settings → Pages → Build and deployment → GitHub Actions** if Pages has
not been enabled for the repository.

## Quick start

### 1. Validate OHLCV data

The default column names are `time, open, high, low, close, volume`.

```bash
tradeguard validate-ohlcv examples/ohlcv_sample.csv --interval 1min
```

Use custom column names where needed:

```bash
tradeguard validate-ohlcv bars.csv \\
  --timestamp Time --open Open --high High --low Low --close Close \\
  --volume Volume --interval 1min
```

The validator reports malformed timestamps, duplicate or out-of-order timestamps, invalid OHLC relationships, non-numeric values, negative volume, and optional interval gaps. Market-session gaps are warnings rather than automatic failures.

### 2. Check multi-timeframe availability

Each source-time column must be the timestamp when that feature became observable (usually the candle close/availability time).

```bash
tradeguard validate-mtf examples/mtf_alignment_sample.csv \\
  --decision-time decision_time \\
  --source-time m1_available_at m15_available_at h1_available_at
```

A feature timestamp later than its decision timestamp is reported as a look-ahead violation.

For programmatic alignment, use a backward as-of join:

```python
import pandas as pd
from tradeguard.data import align_asof_no_lookahead

decisions = pd.DataFrame({
    "decision_time": pd.to_datetime(["2026-01-01T00:16:00Z"], utc=True)
})
h1 = pd.DataFrame({
    "available_at": pd.to_datetime(
        ["2026-01-01T00:00:00Z", "2026-01-01T01:00:00Z"], utc=True
    ),
    "h1_close": [2000.0, 2010.0],
})
joined = align_asof_no_lookahead(
    decisions, h1,
    decision_time_col="decision_time",
    source_time_col="available_at",
    prefix="h1_",
)
```

The first decision receives the latest H1 feature available at that time, never a later H1 row.

### 3. Analyze Python and Jupyter training pipelines

TradeGuard v0.5.0 includes a Python AST and Jupyter Notebook analyzer. It parses project source but never imports or executes it. It can identify:

- scaler or transformer fitting before a split call;
- fitting on a variable that is not traceable to a training subset;
- common splitters that shuffle or do not guarantee chronological partitions;
- selected feature-engineering operations such as rolling windows, shifts, differences, resampling, joins and imputations;
- a configured target column appearing in a configured feature list or literal feature selection.

The analyzer traces recognizable outputs from `train_test_split` and carries training-subset provenance through selected assignments. Dynamic Python, custom split functions, function-call behavior, runtime tensor contents and indirect aliases cannot always be resolved. Findings are **WARNING** signals for review. A source scan with no findings is **NOT RUN** at the project-safety level, not PASS.

An optional `pipeline_audit` block in the project-root `tradeguard_audit.json` lets the analyzer check the target/feature contract explicitly:

```json
{
  "pipeline_audit": {
    "target_column": "target",
    "feature_columns": ["open", "high", "low", "close", "volume"]
  }
}
```

### 4. Validate actual row-level train/validation/test assignments

For a dataset with an explicit split column, configure a `row_level_temporal_audit` block. The split-value mapping order defines the chronological order to validate:

```json
{
  "row_level_temporal_audit": {
    "dataset_csv": "data/training_rows.csv",
    "timestamp_column": "decision_time",
    "split_column": "split",
    "split_values": {
      "train": "train",
      "validation": "validation",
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

The auditor reads the configured CSV in chunks and checks actual rows, not just declared date strings. It verifies missing/unknown split labels, empty partitions, invalid timestamps, chronological partition ranges, repeated row IDs across partitions, timestamps present in multiple partitions, label ends before decision time, configured horizon consistency, label windows crossing into the next partition, purge gaps and configured embargo gaps.

You can provide a fixed `label_horizon_minutes` instead of `label_horizon_minutes_column`. When both an actual `label_end_time_column` and a horizon are present, TradeGuard compares them using `label_horizon_tolerance_seconds` (default 1 second). The purge gap is measured from the previous partition's latest label end when available, otherwise from its latest decision timestamp. Embargo is measured from the previous partition's latest decision timestamp and applies only to names in `embargo_after_splits`.

Use actual availability/decision timestamps and stable sample IDs from the dataset that the training pipeline really consumes. Without label metadata or row IDs, the corresponding checks remain NOT RUN; TradeGuard does not silently assume those checks passed. This audit still cannot prove that a training script used exactly this configured CSV or that model.fit received exactly the intended rows.

### 5. Inspect ONNX and compare outputs

```bash
python -m pip install -e ".[onnx]"
tradeguard inspect-onnx model.onnx
```

Programmatic numerical comparison:

```python
import numpy as np
from tradeguard.onnx_tools import run_onnx, compare_outputs

inputs = {"features": np.zeros((1, 128, 44), dtype=np.float32)}
onnx_outputs = run_onnx("model.onnx", inputs)

# Obtain this mapping from the corresponding reference model invocation.
reference_outputs = {"logits": np.zeros((1, 3), dtype=np.float32)}
report = compare_outputs(reference_outputs, onnx_outputs, atol=1e-5, rtol=1e-4)
print(report.to_dict())
```

The example input/output names and shapes are illustrative; inspect your own model and use its exact signature. TradeGuard does not guess feature order, scaling, candle shifts, or sequence construction.

### 6. Estimate execution costs

```bash
tradeguard simulate --side long \\
  --entry-bid 2000.00 --entry-ask 2000.20 \\
  --exit-bid 2001.00 --exit-ask 2001.20 \\
  --lots 0.01 --contract-size 100 \\
  --slippage-price 0.05 \\
  --commission-per-lot-per-side 3.5
```

The simulator buys at ask and sells at bid, then applies adverse slippage. Commission is charged once per side. `--swap` is a signed cash amount for the whole round trip (positive adds to PnL; negative reduces it). For project audits, optional scenarios can be supplied in a `tradeguard_audit.json` file in the project root; see [the Studio guide](docs/STUDIO_GUIDE.md) for the schema.

Python API:

```python
from tradeguard.execution import ExecutionConfig, Quote, simulate_round_trip

result = simulate_round_trip(
    "long",
    Quote(bid=2000.00, ask=2000.20),
    Quote(bid=2001.00, ask=2001.20),
    lots=0.01,
    config=ExecutionConfig(
        slippage_price=0.05,
        commission_per_lot_per_side=3.5,
        contract_size=100,
    ),
)
print(result.to_dict())
```


## Universal training provenance (v0.8.0)

TradeGuard is designed as a universal auditor for machine-learning and trading-AI
projects, not a framework- or model-specific tool. The v0.8.0 runtime recorder
connects dataset snapshots, actual sample IDs from split operations, preprocessing
fit inputs, transformations, feature schemas, training configuration, framework
versions, code revision and model artifact hashes.

Framework adapters are provided for PyTorch custom loops, TensorFlow/Keras,
scikit-learn and XGBoost. Custom pipelines can use the same lifecycle API without
adding a framework dependency. Start with the
[framework integration guide](docs/TRAINING_INTEGRATIONS.md).

The wrappers observe calls explicitly routed through the legacy TradeGuard-compatible package; they do not
patch arbitrary processes or infer hidden sample IDs. For CSV projects,
record_partitions_from_frame() extracts IDs from the actual loaded split table,
and Quick Audit independently recomputes each split digest from the registered
source CSV. Missing identity evidence remains NOT_VERIFIABLE, never PASS.
Parquet, Arrow, database and custom sources can provide exact IDs through the
same hooks, but source-format-specific digest recomputation is not yet available.

The run also hashes its declared training entrypoint and common dependency
files when present. Quick Audit re-checks these, the registered dataset and
model artifacts, run status, split overlap and fit membership. This is integrity
evidence, not a signed attestation or a guarantee that arbitrary uninstrumented
code loaded the registered data. See the framework integration guide for the
complete configuration.

## Training-pipeline provenance and dataset manifests

TradeGuard 0.6.0 includes interprocedural AST summaries across project-local Python imports, helper-function parameters and return values. It can trace selected train_test_split training outputs through simple feature-engineering helpers and evaluate whether visible scaler-fit call sites receive training-derived data. This is static analysis: project code is never imported or executed, and dynamic dispatch or runtime tensor contents are outside its proof scope.

To bind the actual row-level audit to an exported training dataset, call the manifest exporter from the training pipeline after writing its final row CSV:

~~~python
from tradeguard.dataset_manifest import export_dataset_manifest

export_dataset_manifest(
    project_folder=PROJECT_ROOT,
    dataset_csv="data/training_rows.csv",  # exact path passed to the training loader
    manifest_json="artifacts/tradeguard_dataset_manifest.json",
    timestamp_column="decision_time",
    split_column="split",
    split_values={"train": "train", "validation": "val", "test": "test"},
    row_id_column="sample_id",
    pipeline_run_id=TRAINING_RUN_ID,       # unique ID for this training execution
    training_entrypoint="train.py",
)
~~~

Then add dataset_manifest_audit alongside row_level_temporal_audit in tradeguard_audit.json:

~~~json
{
  "dataset_manifest_audit": {
    "manifest_json": "artifacts/tradeguard_dataset_manifest.json",
    "require_pipeline_run_id": true
  }
}
~~~

The manifest records raw-file SHA-256, byte size, ordered columns, row count, per-split counts and order-independent per-split row-ID multiset digests. Quick Audit compares those records with the CSV it streams for the temporal audit. See the [Studio guide](docs/STUDIO_GUIDE.md#bind-the-row-audit-to-the-training-pipelines-exported-dataset-manifest) for the complete combined configuration.

The exporter must be called by the training pipeline on the exact dataset path consumed by its loader. A matching manifest proves file and row-identity consistency, but cannot independently observe which file an arbitrary training process actually loaded.

## Run tests

```bash
python -m pytest
```

## Design boundaries and important cautions

- Dataset profiling is descriptive; it does not prove feed completeness. Gap metrics need market-session context. CSV checks use 100,000-row chunks by default, an exact disk-backed timestamp index, and bounded deterministic samples (20,000 values) for large-file quantiles. Row counts, extrema and means use every valid row; medians and quantiles may be approximate.
- Python leakage scanning uses heuristics. No matches do not prove the dataset is free from future leakage. Temporal split checks validate only the boundaries declared in `tradeguard_audit.json`, not the actual rows selected by training code. Labels, rolling indicators, normalization, and feature engineering still need review.
- An ONNX synthetic zero-input smoke test is not a representative-input test and does not establish PyTorch/ONNX/MT5 parity.
- Execution scenarios are simplified estimates from explicit assumptions, not broker fill guarantees or tick-level replay.
- General file inventory evidence records paths, sizes and modification timestamps without hashing every discovered file. The explicit training dataset manifest does compute SHA-256 for its CSV and binds the row-level audit to the same stable file snapshot.
- For MTF checks, timestamps must mean **availability time**. Using a candle's opening timestamp when its values are only known at candle close can create false confidence.
- Matching ONNX outputs does not prove MT5 uses the same raw data, preprocessing, feature order, or candle shift. Capture and compare the exact tensors passed into inference in each environment.
- The execution model is a simplified calculator. Broker symbol specifications, tick size/value, contract size, account currency, commissions, swap schedules, stop execution, and liquidity differ.
- No backtest or validation result guarantees future performance. Always test on held-out data and use demo/paper trading before live deployment.

## Contributing

Bug reports, test cases, documentation improvements, and adapters are welcome. Please read [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md) before submitting changes.

## Support the project — Traktir Kopi ☕

If TradeGuard is useful to you and you would like to support its development, you can traktir kopi through DANA:

**DANA: `085947305271`**

Support is completely optional. Thank you for helping keep the project moving.

## License

MIT. See [LICENSE](LICENSE).
