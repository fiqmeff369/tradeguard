#!/usr/bin/env sh
set -eu
cd "$(dirname "$0")"
PYTHON_BIN="${PYTHON_BIN:-python3}"
if ! "$PYTHON_BIN" -c 'import streamlit, onnx, onnxruntime, tradeguard' >/dev/null 2>&1; then
  echo "Installing TradeGuard Studio dependencies (first run)..."
  "$PYTHON_BIN" -m pip install -e '.[studio,onnx]'
fi
exec "$PYTHON_BIN" -m streamlit run src/tradeguard/studio.py
