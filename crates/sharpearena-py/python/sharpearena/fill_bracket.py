"""Paper PnL as a bracket between two fill models, reported and never scored.

A paper fill is an assumption. A resting order at a limit price fills in paper accounting
whenever the price reaches it, but in a live queue an order at the touch may never fill:
the price can visit the level, trade the queue ahead of it, and leave. One paper PnL
number hides which assumption produced it.

This module computes the same resting orders under two fill models and reports both ends:

``strict_through``
    A buy fills only on a bar whose low is strictly below the limit; a sell only on a bar
    whose high is strictly above it. Each bar fills at most ``participation_cap`` times
    the volume that bar traded, so the remainder carries to later bars or stays unfilled.
    Every fill pays the fee and the slippage, at the limit price moved against the order.

``touch``
    A buy fills on the first bar whose low reaches the limit (``low <= limit``); a sell on
    the first bar whose high reaches it. The whole remaining quantity fills at the limit,
    with no slippage and no volume cap. The fee is still charged: it is a contract term,
    not a fill assumption.

Both ends are marked to the last bar's close. They are not ordered by construction: the
touch end fills more often, and an order that fills on a touch and then sees the price run
against it loses more than the strict end that never filled. The report therefore names
each end by its fill model, never as a lower or upper bound, and never reduces the pair to
one number (no midpoint, no maximum, no difference).

Nothing here reads or writes a score, a rank, the native engine or any random stream.
Invalid input is refused with a typed :class:`FillBracketRefused` reason, never read as an
empty fill.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

from .paper_trading import MarketBar, _checked_symbol

FILL_BRACKET_SCHEMA = "sharpearena.paper-fill-bracket.v1"
STRICT_THROUGH = "strict_through"
TOUCH = "touch"
FILL_MODELS = (STRICT_THROUGH, TOUCH)

#: Refusal codes. Each names one way the input cannot be bracketed.
REFUSAL_INVALID_ORDER = "invalid_order"
REFUSAL_INVALID_COSTS = "invalid_costs"
REFUSAL_NO_BARS = "no_bars_after_decision"
REFUSAL_SYMBOL_MISMATCH = "bar_symbol_mismatch"
REFUSAL_NO_ORDERS = "no_orders"
REFUSAL_DUPLICATE_ORDER_ID = "duplicate_order_id"
REFUSAL_CODES = (
    REFUSAL_INVALID_ORDER,
    REFUSAL_INVALID_COSTS,
    REFUSAL_NO_BARS,
    REFUSAL_SYMBOL_MISMATCH,
    REFUSAL_NO_ORDERS,
    REFUSAL_DUPLICATE_ORDER_ID,
)


class FillBracketRefused(ValueError):
    """The input cannot be bracketed. ``code`` is one of :data:`REFUSAL_CODES`."""

    def __init__(self, code: str, detail: str):
        if code not in REFUSAL_CODES:
            raise ValueError(f"unknown fill-bracket refusal code {code!r}")
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


def _finite_number(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
    )


@dataclass(frozen=True)
class RestingOrder:
    """One limit order resting from the decision onward."""

    order_id: str
    symbol: str
    side: str
    quantity: float
    limit_price: float

    def __post_init__(self) -> None:
        if not isinstance(self.order_id, str) or not self.order_id:
            raise FillBracketRefused(REFUSAL_INVALID_ORDER, "order_id must be non-empty")
        try:
            _checked_symbol(self.symbol)
        except ValueError as error:
            raise FillBracketRefused(REFUSAL_INVALID_ORDER, str(error)) from error
        if self.side not in {"buy", "sell"}:
            raise FillBracketRefused(REFUSAL_INVALID_ORDER, "side must be buy or sell")
        if not _finite_number(self.quantity) or self.quantity <= 0.0:
            raise FillBracketRefused(
                REFUSAL_INVALID_ORDER, "quantity must be finite and positive"
            )
        if not _finite_number(self.limit_price) or self.limit_price <= 0.0:
            raise FillBracketRefused(
                REFUSAL_INVALID_ORDER, "limit_price must be finite and positive"
            )


@dataclass(frozen=True)
class BracketCosts:
    """Costs and the volume cap. Slippage and the cap apply to the strict end only."""

    fee_bps: float
    slippage_bps: float
    participation_cap: float

    def __post_init__(self) -> None:
        for name in ("fee_bps", "slippage_bps"):
            value = getattr(self, name)
            if not _finite_number(value) or value < 0.0:
                raise FillBracketRefused(
                    REFUSAL_INVALID_COSTS, f"{name} must be finite and non-negative"
                )
        cap = self.participation_cap
        if not _finite_number(cap) or not 0.0 < cap <= 1.0:
            raise FillBracketRefused(
                REFUSAL_INVALID_COSTS, "participation_cap must be in (0, 1]"
            )


@dataclass(frozen=True)
class BracketFill:
    bar_index: int
    quantity: float
    price: float

    def as_record(self) -> dict[str, Any]:
        return {"bar_index": self.bar_index, "quantity": self.quantity, "price": self.price}


@dataclass(frozen=True)
class FillModelEnd:
    """One order under one fill model."""

    model: str
    fills: tuple[BracketFill, ...]
    filled_quantity: float
    unfilled_quantity: float
    #: ``None`` when nothing filled; an absent price is not zero.
    average_fill_price: Optional[float]
    fees: float
    slippage_cost: float
    mark_price: float
    pnl: float

    def as_record(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "fills": [fill.as_record() for fill in self.fills],
            "filled_quantity": self.filled_quantity,
            "unfilled_quantity": self.unfilled_quantity,
            "average_fill_price": self.average_fill_price,
            "fees": self.fees,
            "slippage_cost": self.slippage_cost,
            "mark_price": self.mark_price,
            "pnl": self.pnl,
        }


@dataclass(frozen=True)
class OrderBracket:
    order: RestingOrder
    strict_through: FillModelEnd
    touch: FillModelEnd

    def as_record(self) -> dict[str, Any]:
        return {
            "order_id": self.order.order_id,
            "symbol": self.order.symbol,
            "side": self.order.side,
            "quantity": self.order.quantity,
            "limit_price": self.order.limit_price,
            STRICT_THROUGH: self.strict_through.as_record(),
            TOUCH: self.touch.as_record(),
        }


@dataclass(frozen=True)
class PaperPnlBracket:
    """Per-order brackets and one total per fill model. Report-only."""

    orders: tuple[OrderBracket, ...]
    costs: BracketCosts
    strict_through_pnl: float
    touch_pnl: float

    def as_record(self) -> dict[str, Any]:
        return {
            "schema": FILL_BRACKET_SCHEMA,
            "rank_effect": "none",
            "valuation": "mark_to_last_close",
            "ends": list(FILL_MODELS),
            "ends_ordered": False,
            "costs": {
                "fee_bps": self.costs.fee_bps,
                "slippage_bps": self.costs.slippage_bps,
                "participation_cap": self.costs.participation_cap,
                "applies_to": {
                    "fee_bps": list(FILL_MODELS),
                    "slippage_bps": [STRICT_THROUGH],
                    "participation_cap": [STRICT_THROUGH],
                },
            },
            "totals": {
                STRICT_THROUGH: {"pnl": self.strict_through_pnl},
                TOUCH: {"pnl": self.touch_pnl},
            },
            "orders": [order.as_record() for order in self.orders],
        }


def _reaches(order: RestingOrder, bar: MarketBar, *, strictly: bool) -> bool:
    if order.side == "buy":
        return bar.low < order.limit_price if strictly else bar.low <= order.limit_price
    return bar.high > order.limit_price if strictly else bar.high >= order.limit_price


def _end(
    model: str,
    order: RestingOrder,
    bars: Sequence[MarketBar],
    costs: BracketCosts,
) -> FillModelEnd:
    strict = model == STRICT_THROUGH
    direction = 1.0 if order.side == "buy" else -1.0
    slip = costs.slippage_bps / 10_000.0 if strict else 0.0
    price = order.limit_price * (1.0 + direction * slip)
    remaining = order.quantity
    fills: list[BracketFill] = []
    for index, bar in enumerate(bars):
        if remaining <= 0.0:
            break
        if not _reaches(order, bar, strictly=strict):
            continue
        quantity = (
            min(remaining, costs.participation_cap * bar.volume) if strict else remaining
        )
        if quantity <= 0.0:
            continue
        fills.append(BracketFill(bar_index=index, quantity=quantity, price=price))
        remaining -= quantity
    filled = math.fsum(fill.quantity for fill in fills)
    notional = math.fsum(fill.quantity * fill.price for fill in fills)
    fees = math.fsum(
        fill.quantity * fill.price * costs.fee_bps / 10_000.0 for fill in fills
    )
    slippage_cost = math.fsum(
        fill.quantity * abs(fill.price - order.limit_price) for fill in fills
    )
    mark = bars[-1].close
    pnl = direction * (filled * mark - notional) - fees
    return FillModelEnd(
        model=model,
        fills=tuple(fills),
        filled_quantity=filled,
        unfilled_quantity=max(order.quantity - filled, 0.0),
        average_fill_price=(notional / filled) if filled > 0.0 else None,
        fees=fees,
        slippage_cost=slippage_cost,
        mark_price=mark,
        pnl=pnl,
    )


def bracket_order(
    order: RestingOrder, bars: Sequence[MarketBar], costs: BracketCosts
) -> OrderBracket:
    """Bracket one order over the bars that follow its decision, oldest first."""
    if not isinstance(order, RestingOrder):
        raise FillBracketRefused(REFUSAL_INVALID_ORDER, "order must be a RestingOrder")
    if not isinstance(costs, BracketCosts):
        raise FillBracketRefused(REFUSAL_INVALID_COSTS, "costs must be BracketCosts")
    bars = tuple(bars)
    if not bars:
        raise FillBracketRefused(
            REFUSAL_NO_BARS, f"no bars after the decision for {order.order_id}"
        )
    for bar in bars:
        if not isinstance(bar, MarketBar) or bar.symbol != order.symbol:
            raise FillBracketRefused(
                REFUSAL_SYMBOL_MISMATCH,
                f"order {order.order_id} is for {order.symbol}; every bar must be too",
            )
    return OrderBracket(
        order=order,
        strict_through=_end(STRICT_THROUGH, order, bars, costs),
        touch=_end(TOUCH, order, bars, costs),
    )


def bracket_paper_pnl(
    orders: Sequence[RestingOrder],
    bars_by_symbol: Mapping[str, Sequence[MarketBar]],
    costs: BracketCosts,
) -> PaperPnlBracket:
    """Bracket every order and total each fill model separately."""
    orders = tuple(orders)
    if not orders:
        raise FillBracketRefused(REFUSAL_NO_ORDERS, "nothing to bracket")
    seen: set[str] = set()
    brackets = []
    for order in orders:
        if not isinstance(order, RestingOrder):
            raise FillBracketRefused(REFUSAL_INVALID_ORDER, "order must be a RestingOrder")
        if order.order_id in seen:
            raise FillBracketRefused(REFUSAL_DUPLICATE_ORDER_ID, order.order_id)
        seen.add(order.order_id)
        brackets.append(bracket_order(order, bars_by_symbol.get(order.symbol, ()), costs))
    return PaperPnlBracket(
        orders=tuple(brackets),
        costs=costs,
        strict_through_pnl=math.fsum(b.strict_through.pnl for b in brackets),
        touch_pnl=math.fsum(b.touch.pnl for b in brackets),
    )
