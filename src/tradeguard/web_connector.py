"""Loopback-only HTTP bridge for the TradeGuard static web client.

The connector never exposes a public server: it binds to 127.0.0.1 by default,
accepts only configured browser origins, limits upload sizes, and never executes
uploaded Python or notebook code.
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse
from io import BytesIO

import pandas as pd

from tradeguard.data import validate_mtf_alignment, validate_ohlcv
from tradeguard.onnx_tools import inspect_onnx

DEFAULT_ORIGINS = (
    "https://fiqmeff369.github.io",
    "http://localhost:5500",
    "http://127.0.0.1:5500",
)
MAX_CSV_BYTES = 50 * 1024 * 1024
MAX_ONNX_BYTES = 200 * 1024 * 1024


def _json_bytes(payload: dict[str, Any]) -> bytes:
    return json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")


def make_handler(allowed_origins: set[str]):
    class Handler(BaseHTTPRequestHandler):
        server_version = "TradeGuardLocalConnector/0.1"

        def _origin_allowed(self) -> bool:
            origin = self.headers.get("Origin")
            return origin is None or origin in allowed_origins

        def _send(self, status: int, payload: dict[str, Any], *, cors: bool = True) -> None:
            body = _json_bytes(payload)
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            if cors and self.headers.get("Origin") in allowed_origins:
                self.send_header("Access-Control-Allow-Origin", self.headers["Origin"])
                self.send_header("Vary", "Origin")
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self) -> None:
            if not self._origin_allowed():
                self._send(403, {"error": "Browser origin is not allowed."}, cors=False)
                return
            self.send_response(204)
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Access-Control-Max-Age", "600")
            origin = self.headers.get("Origin")
            if origin:
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Vary", "Origin")
            self.end_headers()

        def do_GET(self) -> None:
            if not self._origin_allowed():
                self._send(403, {"error": "Browser origin is not allowed."}, cors=False)
                return
            if urlparse(self.path).path == "/health":
                self._send(200, {
                    "ok": True,
                    "service": "TradeGuard Local Connector",
                    "version": "0.1.0",
                    "capabilities": ["ohlcv-csv", "mtf-csv", "onnx-inspection"],
                    "execution_policy": "Uploaded project code is never executed.",
                })
            else:
                self._send(404, {"error": "Endpoint not found."})

        def do_POST(self) -> None:
            if not self._origin_allowed():
                self._send(403, {"error": "Browser origin is not allowed."}, cors=False)
                return
            parsed = urlparse(self.path)
            length_text = self.headers.get("Content-Length", "")
            try:
                length = int(length_text)
            except ValueError:
                self._send(411, {"error": "Content-Length is required."})
                return
            limit = MAX_ONNX_BYTES if parsed.path == "/v1/inspect/onnx" else MAX_CSV_BYTES
            if length < 1 or length > limit:
                self._send(413, {"error": f"Upload must be between 1 byte and {limit} bytes."})
                return
            content_type = self.headers.get_content_type()
            expected_type = "application/octet-stream" if parsed.path == "/v1/inspect/onnx" else "text/csv"
            if content_type not in (expected_type, "application/octet-stream" if expected_type == "text/csv" else expected_type):
                self._send(415, {"error": f"Content-Type must be {expected_type}."})
                return
            raw = self.rfile.read(length)
            if len(raw) != length:
                self._send(400, {"error": "Incomplete request body."})
                return
            params = parse_qs(parsed.query, keep_blank_values=True)
            try:
                if parsed.path == "/v1/audit/ohlcv":
                    frame = pd.read_csv(BytesIO(raw))
                    one = lambda key, default: params.get(key, [default])[0]
                    interval = one("expected_interval", "") or None
                    report = validate_ohlcv(
                        frame,
                        timestamp_col=one("timestamp_col", "time"),
                        open_col=one("open_col", "open"),
                        high_col=one("high_col", "high"),
                        low_col=one("low_col", "low"),
                        close_col=one("close_col", "close"),
                        volume_col=one("volume_col", "volume") or None,
                        expected_interval=interval,
                    )
                    self._send(200, {"status": "PASS" if report.passed else "FAIL", "audit": "ohlcv", "report": report.to_dict()})
                    return
                if parsed.path == "/v1/audit/mtf":
                    frame = pd.read_csv(BytesIO(raw))
                    one = lambda key, default: params.get(key, [default])[0]
                    sources = [value for value in one("source_time_cols", "").split(",") if value]
                    if not sources:
                        self._send(400, {"error": "At least one source_time_cols value is required."})
                        return
                    report = validate_mtf_alignment(
                        frame,
                        decision_time_col=one("decision_time_col", "decision_time"),
                        source_time_cols=sources,
                    )
                    self._send(200, {"status": "PASS" if report.passed else "FAIL", "audit": "mtf", "report": report.to_dict()})
                    return
                if parsed.path == "/v1/inspect/onnx":
                    with tempfile.TemporaryDirectory(prefix="tradeguard-") as folder:
                        model_path = Path(folder) / "uploaded.onnx"
                        model_path.write_bytes(raw)
                        info = inspect_onnx(str(model_path))
                    self._send(200, {"status": "INSPECTED", "audit": "onnx-inspection", "report": info})
                    return
                self._send(404, {"error": "Endpoint not found."})
            except (UnicodeDecodeError, pd.errors.ParserError, ValueError, RuntimeError, OSError, KeyError) as exc:
                self._send(400, {"error": str(exc)})

        def log_message(self, fmt: str, *args: Any) -> None:
            # Keep terminal output concise; never log request bodies or uploaded data.
            print("TradeGuard connector:", fmt % args)

    return Handler


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the local TradeGuard web connector.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1; do not expose publicly).")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--origins", default=os.environ.get("TRADEGUARD_WEB_ORIGINS", ",".join(DEFAULT_ORIGINS)))
    args = parser.parse_args(argv)
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        parser.error("For security, the connector may only bind to loopback addresses.")
    origins = {item.strip() for item in args.origins.split(",") if item.strip()}
    server = ThreadingHTTPServer((args.host, args.port), make_handler(origins))
    print(f"TradeGuard Local Connector listening on http://{args.host}:{args.port}")
    print("Keep this terminal open while using TradeGuard Web. Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nTradeGuard Local Connector stopped.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
