# Roadmap

## Completed milestones

### v0.1 — core validation toolkit
- [x] OHLCV integrity checks
- [x] Multi-timeframe point-in-time timestamp checks
- [x] Backward as-of alignment helper
- [x] ONNX graph inspection (optional dependency)
- [x] Reference-vs-ONNX output comparison helper
- [x] Bid/ask, slippage, commission, and swap round-trip calculator
- [x] CLI and unit tests

### v0.5 — deep leakage and row-level integrity
- [x] Python AST and Jupyter static scanning without executing project code
- [x] Scaler-fit and selected feature-transform risk checks
- [x] Direct AST assignment dependency evidence
- [x] Actual row-level train/validation/test assignment validation
- [x] Label-horizon, label-boundary, purge and embargo checks
- [x] Disk-backed exact row-ID and timestamp-overlap indexes

### v0.6 — interprocedural provenance and training dataset binding
- [x] Bounded function summaries for project-local Python modules
- [x] Training-subset provenance through helper parameters, returns and direct assignments
- [x] Cross-module import and call-edge evidence
- [x] Scaler-fit call-site review using propagated train/non-train provenance
- [x] Training-pipeline dataset manifest exporter
- [x] Dataset raw-file SHA-256 and byte-size verification
- [x] Per-split row counts and order-independent row-ID multiset digests
- [x] Quick Audit binding of manifest identity to row-level temporal audit
- [x] Adversarial tests and scope-limit documentation

### v0.7 — universal training provenance
- [x] Framework-neutral run manifest and dataset/model hash binding
- [x] PyTorch, TensorFlow/Keras, scikit-learn, XGBoost and custom-loop hooks
- [x] Runtime split and preprocessing fit membership evidence
- [x] Reproducibility audit integrated into Quick Audit

### v0.8 — multi-format datasets and expanded framework adapters (validation in progress)
- [ ] Streaming CSV and JSONL/NDJSON dataset adapters
- [ ] Optional PyArrow adapters for Parquet, Feather and Arrow IPC
- [ ] Source-level sample identity re-audit for supported file formats
- [ ] Extensible custom dataset adapter registry and dynamic Quick Audit discovery
- [ ] PyTorch Lightning, LightGBM, CatBoost and Hugging Face integrations
- [ ] TensorFlow dataset and Hugging Face dataset metadata hooks

## Candidate next milestones

- [ ] ONNX-vs-framework end-to-end harness with model adapter interface
- [ ] Feature schema manifests (names, dtypes, units, order, scaling metadata)
- [ ] Candle-close convention and timezone/session validators
- [ ] MT5 integration example that exports inference input/output fixtures
- [ ] Tick-level execution replay with configurable latency and partial fills
- [ ] HTML/JSON audit reports
- [ ] Property-based tests and broker-specific execution adapters

Features should only be marked complete after tests and documented assumptions are added. Static-analysis and manifest evidence must retain explicit scope limits; neither should be presented as proof of runtime model behavior.
