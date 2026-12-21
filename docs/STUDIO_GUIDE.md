# TradeGuard Studio user guide

TradeGuard Studio is an optional local graphical interface. It is intended to make the toolkit usable through file pickers, forms and reports instead of requiring users to remember CLI commands.

## Requirements and installation

- Python 3.10 or newer.
- An internet connection for the first package installation.
- For ONNX inspection and inference, install the additional ONNX extra.

From the project folder:

```bash
python -m pip install -e ".[studio,onnx]"
# GUI-only alternative, without model inspection/inference
python -m pip install -e ".[studio]"
```

## Start the app

- **Windows:** double-click `start_tradeguard.bat`.
- **macOS/Linux:** run `sh start_tradeguard.sh`.
- **Any platform:** run `tradeguard-studio` or `python -m streamlit run src/tradeguard/studio.py`.

The interface opens in a browser and the application runs locally. Streamlit binds to localhost by default. Do not expose the app to a public network unless you intentionally configure access controls.

## Workspaces

### Data Integrity

Upload an OHLCV CSV and map timestamp, open, high, low, close and optional volume columns. The selected interval check reports gaps as warnings because market sessions and broker feeds can contain legitimate breaks.

The MTF availability check accepts a CSV with a decision timestamp and one availability timestamp per timeframe feature. Each source timestamp must represent when the feature became observable, normally the candle close time. The check flags source timestamps later than the decision timestamp; it does not prove that feature values were calculated without future information.

### ONNX Inspector

Upload an ONNX file to inspect its graph and input/output tensor names, dtypes, shapes and opset imports. For inference, upload an NPZ archive whose keys match ONNX input names and whose arrays already use the expected dtype, shape and preprocessing. Optionally provide reference outputs in a second NPZ archive to compare numeric outputs.

TradeGuard does not infer feature ordering, normalization, candle shifts or sequence construction. Prepare identical tensors for both runtimes before comparing them.

### Execution Simulator

Enter bid/ask quotes, position direction, lot size, contract size, adverse slippage, per-lot-per-side commission and signed swap. The output is a simplified round-trip estimate—not a complete broker simulator. Confirm units and symbol specifications with your broker.

### Audit Reports

View checks performed during the current browser session and export individual JSON/HTML reports or the full session history. History is held in memory and cleared when the app restarts.

## Privacy and limits

TradeGuard Studio processes selected files locally; it does not send market data or model files to a TradeGuard backend. The first-time install downloads software dependencies from Python package indexes. Keep credentials and private account information out of public issue reports.

This is alpha software. It is not a trading bot, a broker connection, a full tick-level execution simulator, or a certification that a model is profitable or safe for live trading.
