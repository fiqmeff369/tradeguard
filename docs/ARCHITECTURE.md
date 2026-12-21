# Architecture

TradeGuard is deliberately split into three small, composable modules.

## 1. ONNX deployment verification

`tradeguard.onnx_tools` inspects ONNX graph metadata, runs inference through ONNX Runtime, and compares named numerical outputs against a reference implementation. It does **not** assume that matching final probabilities prove the whole deployment pipeline is correct. The caller must provide identical, already-prepared tensors. Feature ordering, normalization, candle selection, and sequence construction should be tested separately.

## 2. Market-data integrity

`tradeguard.data` validates OHLCV consistency and point-in-time timestamp availability. For multi-timeframe data, source timestamps must represent when a candle or feature became observable—not merely the candle's opening time. `align_asof_no_lookahead` performs a backward as-of join to attach the most recent source row available at each decision time.

## 3. Execution cost sanity checks

`tradeguard.execution` models a single round trip using bid/ask quotes, adverse price slippage, per-lot per-side commission, contract size, and signed swap. It is a transparent cost calculator, not a complete broker simulator. It does not model queue priority, partial fills, latency distributions, market impact, currency conversion, margin, stop gaps, or broker-specific contract rules.

## Design principles

- Fail visibly on invalid timestamps, shape mismatches, or bad quote inputs.
- Keep optional ONNX dependencies optional.
- Never silently reorder features or normalize tensors.
- Treat gaps as warnings by default because market sessions are not continuous.
- Keep execution assumptions explicit and configurable.
