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

For CSV files with recognizable timestamp, open, high, low and close columns, TradeGuard checks:
- invalid or missing timestamps;
- duplicate and out-of-order timestamps;
- non-numeric or missing OHLCV values;
- invalid high/low relationships;
- negative volume, when a volume column exists;
- gaps against a timeframe inferred from common filename tokens such as M1, M5, M15, M30, H1 and H4.

Market-session gaps are warnings. They should not automatically be treated as bad data.

### Multi-timeframe timestamp availability

For CSV files containing a decision timestamp and explicitly named availability columns (for example `m15_available_at`), TradeGuard flags a source timestamp later than the decision timestamp.

The availability columns must represent the moment the feature became observable—normally candle close, not candle open. This check does not prove that indicator calculations, labels, scaling or feature-generation code are free from future leakage.

### ONNX graph inspection

Every discovered `.onnx` file is loaded and checked using the ONNX structural checker. The report lists inputs, outputs, dtypes, tensor shapes, nodes, initializers and opset imports.

A valid graph does not prove PyTorch/ONNX/MT5 output parity, correct feature order, correct preprocessing or trading performance.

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

- Full feature-generation, label, scaling and split leakage review needs the training/preprocessing pipeline.
- PyTorch-to-ONNX-to-MT5 parity needs identical reference tensors and outputs from each runtime.
- Execution realism needs broker symbol specifications, quotes, commission, swap and slippage assumptions.
- The current execution calculator is not part of the automatic project Quick Audit.
- PyTorch checkpoints are discovered but not loaded or compared automatically.

TradeGuard is a validation toolkit, not a trading bot, broker connection or profitability guarantee.
