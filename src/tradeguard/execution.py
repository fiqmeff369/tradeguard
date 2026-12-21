"""Small explicit execution-cost calculator, not a full broker emulator."""

from __future__ import annotations
from dataclasses import asdict, dataclass
from typing import Literal

Side = Literal["long", "short"]
OrderSide = Literal["buy", "sell"]

@dataclass(frozen=True)
class Quote:
    bid: float
    ask: float
    def __post_init__(self) -> None:
        if self.bid <= 0 or self.ask <= 0:
            raise ValueError("Bid and ask must be positive")
        if self.ask < self.bid:
            raise ValueError("Ask must be greater than or equal to bid")

@dataclass(frozen=True)
class ExecutionConfig:
    slippage_price: float = 0.0
    commission_per_lot_per_side: float = 0.0
    contract_size: float = 100.0
    swap: float = 0.0
    def __post_init__(self) -> None:
        if self.slippage_price < 0: raise ValueError("slippage_price cannot be negative")
        if self.commission_per_lot_per_side < 0: raise ValueError("commission cannot be negative")
        if self.contract_size <= 0: raise ValueError("contract_size must be positive")

@dataclass(frozen=True)
class Fill:
    order_side: OrderSide
    reference_price: float
    fill_price: float
    lots: float
    commission: float

@dataclass(frozen=True)
class RoundTripResult:
    position_side: Side
    lots: float
    entry: Fill
    exit: Fill
    gross_pnl: float
    total_commission: float
    swap: float
    net_pnl: float
    def to_dict(self) -> dict: return asdict(self)

def _fill(order_side: OrderSide, quote: Quote, lots: float, config: ExecutionConfig) -> Fill:
    if lots <= 0: raise ValueError("lots must be positive")
    reference = quote.ask if order_side == "buy" else quote.bid
    fill_price = reference + config.slippage_price if order_side == "buy" else reference - config.slippage_price
    if fill_price <= 0: raise ValueError("Slippage produced a non-positive fill price")
    return Fill(order_side, reference, fill_price, lots, config.commission_per_lot_per_side * lots)

def simulate_round_trip(side: Side, entry_quote: Quote, exit_quote: Quote, *, lots: float = 0.01, config: ExecutionConfig | None = None) -> RoundTripResult:
    """Estimate net PnL. Swap is a signed cash amount for the whole position."""
    if side not in ("long", "short"): raise ValueError("side must be 'long' or 'short'")
    if lots <= 0: raise ValueError("lots must be positive")
    cfg = config or ExecutionConfig()
    entry_order: OrderSide = "buy" if side == "long" else "sell"
    exit_order: OrderSide = "sell" if side == "long" else "buy"
    entry, exit = _fill(entry_order, entry_quote, lots, cfg), _fill(exit_order, exit_quote, lots, cfg)
    direction = 1.0 if side == "long" else -1.0
    gross = (exit.fill_price - entry.fill_price) * direction * lots * cfg.contract_size
    commissions = entry.commission + exit.commission
    return RoundTripResult(side, lots, entry, exit, gross, commissions, cfg.swap, gross - commissions + cfg.swap)
