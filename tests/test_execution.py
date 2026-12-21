import pytest
from tradeguard.execution import ExecutionConfig, Quote, simulate_round_trip

def test_long_round_trip_includes_spread_slippage_and_commission():
    result = simulate_round_trip("long", Quote(2000.0, 2000.2), Quote(2001.0, 2001.2), lots=0.1, config=ExecutionConfig(slippage_price=0.05, commission_per_lot_per_side=3.5, contract_size=100))
    assert result.entry.fill_price == pytest.approx(2000.25)
    assert result.exit.fill_price == pytest.approx(2000.95)
    assert result.gross_pnl == pytest.approx(7.0)
    assert result.total_commission == pytest.approx(0.7)
    assert result.net_pnl == pytest.approx(6.3)

def test_short_round_trip_uses_bid_then_ask():
    result = simulate_round_trip("short", Quote(2000, 2000.2), Quote(1999, 1999.2), lots=0.1)
    assert result.entry.fill_price == 2000
    assert result.exit.fill_price == pytest.approx(1999.2)
    assert result.gross_pnl == pytest.approx(8.0)

def test_invalid_quote_is_rejected():
    with pytest.raises(ValueError): Quote(2001, 2000)
