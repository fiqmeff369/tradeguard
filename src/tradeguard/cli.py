"""Command-line interface for TradeGuard."""
from __future__ import annotations
import argparse, json, sys
import pandas as pd
from tradeguard.data import validate_mtf_alignment, validate_ohlcv
from tradeguard.execution import ExecutionConfig, Quote, simulate_round_trip
from tradeguard.onnx_tools import inspect_onnx

def _write_json(payload: dict) -> None: print(json.dumps(payload, indent=2, default=str))

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tradeguard", description="Trading ML validation toolkit")
    sub = parser.add_subparsers(dest="command", required=True)
    data = sub.add_parser("validate-ohlcv", help="Validate an OHLCV CSV file"); data.add_argument("csv"); data.add_argument("--timestamp", default="time"); data.add_argument("--open", dest="open_col", default="open"); data.add_argument("--high", dest="high_col", default="high"); data.add_argument("--low", dest="low_col", default="low"); data.add_argument("--close", dest="close_col", default="close"); data.add_argument("--volume", default="volume"); data.add_argument("--interval", default=None)
    mtf = sub.add_parser("validate-mtf", help="Check MTF source times against decision times"); mtf.add_argument("csv"); mtf.add_argument("--decision-time", default="decision_time"); mtf.add_argument("--source-time", nargs="+", required=True)
    onnx = sub.add_parser("inspect-onnx", help="Inspect an ONNX graph"); onnx.add_argument("model")
    sim = sub.add_parser("simulate", help="Estimate one round-trip execution cost"); sim.add_argument("--side", choices=["long", "short"], required=True); sim.add_argument("--entry-bid", type=float, required=True); sim.add_argument("--entry-ask", type=float, required=True); sim.add_argument("--exit-bid", type=float, required=True); sim.add_argument("--exit-ask", type=float, required=True); sim.add_argument("--lots", type=float, default=0.01); sim.add_argument("--contract-size", type=float, default=100.0); sim.add_argument("--slippage-price", type=float, default=0.0); sim.add_argument("--commission-per-lot-per-side", type=float, default=0.0); sim.add_argument("--swap", type=float, default=0.0)
    return parser

def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "validate-ohlcv":
            report = validate_ohlcv(pd.read_csv(args.csv), timestamp_col=args.timestamp, open_col=args.open_col, high_col=args.high_col, low_col=args.low_col, close_col=args.close_col, volume_col=args.volume or None, expected_interval=args.interval); _write_json(report.to_dict()); return 0 if report.passed else 2
        if args.command == "validate-mtf":
            report = validate_mtf_alignment(pd.read_csv(args.csv), decision_time_col=args.decision_time, source_time_cols=args.source_time); _write_json(report.to_dict()); return 0 if report.passed else 2
        if args.command == "inspect-onnx": _write_json(inspect_onnx(args.model)); return 0
        if args.command == "simulate":
            result = simulate_round_trip(args.side, Quote(args.entry_bid, args.entry_ask), Quote(args.exit_bid, args.exit_ask), lots=args.lots, config=ExecutionConfig(slippage_price=args.slippage_price, commission_per_lot_per_side=args.commission_per_lot_per_side, contract_size=args.contract_size, swap=args.swap)); _write_json(result.to_dict()); return 0
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        print(f"tradeguard: error: {exc}", file=sys.stderr); return 2
    return 1

if __name__ == "__main__": raise SystemExit(main())
