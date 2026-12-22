"""Execution scenario audit driven only by explicit user-supplied assumptions."""

from __future__ import annotations

from typing import Any

from tradeguard.execution import ExecutionConfig, Quote, simulate_round_trip


def audit_execution_scenarios(config: dict[str, Any]) -> dict[str, Any]:
    """Run configured round trips; missing assumptions are NOT RUN, never PASS."""
    scenarios = config.get("execution_scenarios")
    if not isinstance(scenarios, list) or not scenarios:
        return {
            "status": "NOT RUN",
            "summary": "No execution_scenarios were supplied in the TradeGuard audit config.",
            "results": [],
        }

    results = []
    for index, item in enumerate(scenarios):
        label = str(item.get("name") or f"Scenario {index + 1}")
        try:
            required = ("side", "entry_bid", "entry_ask", "exit_bid", "exit_ask")
            missing = [key for key in required if key not in item]
            if missing:
                raise ValueError(f"Missing required assumptions: {', '.join(missing)}")
            execution = ExecutionConfig(
                slippage_price=float(item.get("slippage_price", 0.0)),
                commission_per_lot_per_side=float(item.get("commission_per_lot_per_side", 0.0)),
                contract_size=float(item.get("contract_size", 100.0)),
                swap=float(item.get("swap", 0.0)),
            )
            result = simulate_round_trip(
                item["side"],
                Quote(float(item["entry_bid"]), float(item["entry_ask"])),
                Quote(float(item["exit_bid"]), float(item["exit_ask"])),
                lots=float(item.get("lots", 0.01)),
                config=execution,
            )
            results.append({"name": label, "status": "PASS", "pnl": result.to_dict()})
        except (TypeError, ValueError, KeyError) as exc:
            results.append({"name": label, "status": "FAIL", "error": str(exc)})

    status = "FAIL" if any(item["status"] == "FAIL" for item in results) else "PASS"
    return {
        "status": status,
        "summary": f"Executed {len(results)} configured scenario(s) using supplied assumptions; this is not a broker fill guarantee.",
        "results": results,
    }
