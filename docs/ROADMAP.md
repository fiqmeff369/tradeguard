# Roadmap

## v0.1 — current starter

- [x] OHLCV integrity checks
- [x] Multi-timeframe point-in-time timestamp checks
- [x] Backward as-of alignment helper
- [x] ONNX graph inspection (optional dependency)
- [x] Reference-vs-ONNX output comparison helper
- [x] Bid/ask, slippage, commission, and swap round-trip calculator
- [x] CLI and unit tests

## Candidate next milestones

- [ ] ONNX-vs-PyTorch end-to-end harness with model adapter interface
- [ ] Feature schema manifests (names, dtypes, units, order, scaling metadata)
- [ ] Candle-close convention and timezone/session validators
- [ ] MT5 integration example that exports inference input/output fixtures
- [ ] Tick-level execution replay with configurable latency and partial fills
- [ ] HTML/JSON audit reports
- [ ] Property-based tests and broker-specific execution adapters

Features should only be marked complete after tests and documented assumptions are added.
