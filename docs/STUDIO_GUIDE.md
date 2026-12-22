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

### Python pipeline leakage heuristics

When Python source files are present, TradeGuard scans for selected patterns such as negative shifts, backfills, centered rolling windows, `fit_transform`, random train/test splits and future indexing. Matches are WARNING-level review items with file and line references; some may be intentional label construction. No matches are marked NOT RUN rather than PASS because static pattern scanning cannot prove that a pipeline is leakage-free. If `tradeguard_audit.json` declares temporal split boundaries, TradeGuard also checks train → validation → test chronology and the configured purge gap. This validates declared metadata only; it does not inspect which rows the training code actually assigned or prove scaler fit boundaries.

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
- Audit evidence records relative source path, size and modification time, but does not compute cryptographic SHA-256 checksums by default.
- Project discovery is capped at 20,000 supported files per audit; reaching the cap is reported as NOT RUN for the unscanned remainder.
- Leakage scanning is heuristic and does not prove label, scaling or feature-generation safety. Temporal split validation checks declared boundaries and purge gaps only, not the actual row assignment in training code.
- ONNX synthetic smoke tests are not representative input tests or PyTorch/ONNX/MT5 parity checks.
- Execution scenarios use supplied assumptions and are not tick-level broker execution replay.
- PyTorch-to-ONNX-to-MT5 parity still needs identical reference tensors and outputs from each runtime.
- PyTorch checkpoints are discovered but not loaded or compared automatically.

TradeGuard is a validation toolkit, not a trading bot, broker connection or profitability guarantee.
