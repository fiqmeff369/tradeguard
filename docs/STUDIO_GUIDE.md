# TradeGuard Studio — user guide

TradeGuard Studio is intended to be a desktop application for users who prefer a normal install-and-launch experience.

## Windows desktop app

When a Windows installer has been published, use this route:

1. Open [TradeGuard Releases](https://github.com/fiqmeff369/tradeguard/releases).
2. Download the latest `TradeGuard-Setup-*.exe`.
3. Run the installer.
4. Launch TradeGuard Studio from the Windows Start Menu.

The native installer is designed to bundle the Python runtime and dependencies. Users should not need to install Python or enter terminal commands. The first installer is not code-signed yet; download it only from the official repository Releases page.

## Workspaces

### Data Integrity

Choose an OHLCV CSV from the file picker. Confirm the timestamp, open, high, low, close and optional volume column mapping, select an expected interval if you want gap checks, then run the audit. The validator reports invalid timestamps, duplicates, out-of-order rows, invalid OHLC relationships, non-numeric values, negative volume and interval gaps. Market-session gaps are warnings, not automatic failures.

The MTF availability workspace accepts a CSV containing a decision timestamp and one feature-availability timestamp per timeframe. Select the decision column and all source availability columns. Source timestamps must represent when values became observable—normally candle close, not candle open. It flags timestamps later than the decision time; it does not prove the feature calculations themselves are leakage-free.

### ONNX Inspector

Choose an ONNX model file and click **Inspect model**. TradeGuard shows graph metadata, inputs, outputs, tensor dtypes/shapes and opset imports. A successful graph check is not a certification that the model will behave identically in MT5 or be profitable.

### Execution Simulator

Enter long/short, lots, contract size, entry/exit bid and ask, adverse slippage, commission per lot per side and signed swap. Click **Calculate round trip** to inspect gross PnL, commissions and the net PnL estimate. Confirm units and symbol specifications against your broker. This is a simplified calculator, not a tick-level broker emulator.

### Audit Reports

The desktop app stores recent results locally in the user's `.tradeguard` folder. The history can be reviewed after restarting the app. Do not include credentials or private account details in reports you share publicly.

## Developer/browser workspace

Developers can still use the Streamlit browser workspace by installing the project with the `studio` extra and running `tradeguard-studio`. This is optional and is not the recommended route for non-technical Windows users.

## Privacy and limits

The desktop app processes selected files locally and does not upload market data or ONNX models to a TradeGuard server. It does not connect to a broker or execute trades. The execution model is simplified and validation results cover only the checks currently implemented.
