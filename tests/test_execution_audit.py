import pytest

from tradeguard.execution_audit import audit_execution_scenarios


def test_execution_scenario_runs_with_explicit_quotes():
    report = audit_execution_scenarios({
        "execution_scenarios": [{
            "name": "gold long",
            "side": "long",
            "entry_bid": 2000.0,
            "entry_ask": 2000.2,
            "exit_bid": 2001.0,
            "exit_ask": 2001.2,
            "lots": 0.01,
            "slippage_price": 0.05,
            "commission_per_lot_per_side": 3.5,
            "contract_size": 100,
            "swap": -0.01,
        }]
    })
    assert report["status"] == "PASS"
    assert report["results"][0]["pnl"]["net_pnl"] == pytest.approx(0.62)


def test_missing_execution_assumptions_are_not_run():
    report = audit_execution_scenarios({})
    assert report["status"] == "NOT RUN"


def test_invalid_quote_is_a_failed_scenario():
    report = audit_execution_scenarios({
        "execution_scenarios": [{
            "side": "long", "entry_bid": 2, "entry_ask": 1,
            "exit_bid": 2, "exit_ask": 3,
        }]
    })
    assert report["status"] == "FAIL"
