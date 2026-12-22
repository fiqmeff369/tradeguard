import math

import pytest

from tradeguard.execution import ExecutionConfig, Quote, simulate_round_trip


def test_long_round_trip_applies_spread_slippage_and_commission():
    result = simulate_round_trip(
        "long",
        Quote(2000.0, 2000.2),
        Quote(2001.0, 2001.2),
        lots=0.01,
        config=ExecutionConfig(slippage_price=0.05, commission_per_lot_per_side=3.5),
    )
    assert result.entry.fill_price == pytest.approx(2000.25)
    assert result.exit.fill_price == pytest.approx(2000.95)
    assert result.total_commission == pytest.approx(0.07)
    assert result.net_pnl == pytest.approx(0.63)


def test_short_round_trip_uses_bid_then_ask():
    result = simulate_round_trip("short", Quote(2000, 2000.2), Quote(1999, 1999.2), lots=0.1)
    assert result.entry.fill_price == 2000
    assert result.exit.fill_price == pytest.approx(1999.2)
    assert result.gross_pnl == pytest.approx(8.0)


@pytest.mark.parametrize("bid,ask", [(float("nan"), 2.0), (2.0, float("inf")), (float("-inf"), 2.0)])
def test_quote_rejects_non_finite_prices(bid, ask):
    with pytest.raises(ValueError, match="finite"):
        Quote(bid, ask)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"slippage_price": float("nan")},
        {"commission_per_lot_per_side": float("inf")},
        {"contract_size": float("nan")},
        {"swap": float("-inf")},
    ],
)
def test_execution_config_rejects_non_finite_values(kwargs):
    with pytest.raises(ValueError, match="finite"):
        ExecutionConfig(**kwargs)


@pytest.mark.parametrize("lots", [0, -0.1, float("nan"), float("inf")])
def test_round_trip_rejects_invalid_lot_size(lots):
    with pytest.raises(ValueError):
        simulate_round_trip("long", Quote(10, 10.1), Quote(10.2, 10.3), lots=lots)


def test_execution_config_allows_negative_swap_as_cost():
    result = simulate_round_trip(
        "long",
        Quote(10.0, 10.1),
        Quote(10.2, 10.3),
        config=ExecutionConfig(swap=-0.5),
    )
    assert result.swap == -0.5
    assert math.isfinite(result.net_pnl)
