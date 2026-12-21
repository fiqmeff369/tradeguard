# TradeGuard Toolkit

**Open-source validation utilities for trading machine-learning systems.**

TradeGuard helps developers inspect three failure points that often get treated separately:

1. **Model deployment:** does an ONNX graph expose the expected inputs and outputs, and do its numerical outputs match a reference implementation?
2. **Market data:** are OHLCV bars internally consistent, and were multi-timeframe features actually available at the decision timestamp?
3. **Execution assumptions:** how do bid/ask spread, adverse slippage, commission, and swap affect a simple round trip?

TradeGuard is a set of composable Python utilities, not an automated trading system, a broker, or a profitability guarantee.

## Current status

0.1.0 — early development. APIs may change. The ONNX integration is optional. The execution calculator is intentionally a small transparent model, not a full market simulator.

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

## Graphical interface — TradeGuard Studio

An optional local GUI for people who prefer buttons and file pickers over terminal commands. Your CSV and ONNX files are processed by the local Python process; TradeGuard does not provide a hosted upload service.

### Install and launch

```bash
python -m pip install -e ".[studio,onnx]"
tradeguard-studio
```

On Windows, double-click `start_tradeguard.bat`. On macOS/Linux, run `sh start_tradeguard.sh`. The Windows and macOS/Linux launch scripts install the Studio and ONNX dependencies on first run. The first install needs internet access; later launches use the installed packages. For a minimal GUI-only install, use `python -m pip install -e ".[studio]"`.

Studio includes Data Integrity, ONNX Inspector, Execution Simulator and Audit Reports. The interface is alpha software; session reports are held in memory, the execution calculator is simplified, and an ONNX graph passing inspection does not prove MT5 parity or trading performance. See [the Studio guide](docs/STUDIO_GUIDE.md) for details.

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

### 3. Inspect ONNX and compare outputs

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

### 4. Estimate execution costs

```bash
tradeguard simulate --side long \\
  --entry-bid 2000.00 --entry-ask 2000.20 \\
  --exit-bid 2001.00 --exit-ask 2001.20 \\
  --lots 0.01 --contract-size 100 \\
  --slippage-price 0.05 \\
  --commission-per-lot-per-side 3.5
```

The simulator buys at ask and sells at bid, then applies adverse slippage. Commission is charged once per side. `--swap` is a signed cash amount for the whole round trip (positive adds to PnL; negative reduces it).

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

## Run tests

```bash
python -m pytest
```

## Design boundaries and important cautions

- A clean OHLCV report does not prove the dataset is free from every form of leakage. Labels, rolling indicators, normalization, split boundaries, and feature engineering also need review.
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
