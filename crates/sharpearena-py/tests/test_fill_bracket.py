"""Paper PnL bracket between a strict trade-through fill model and a touch fill model.

Every fixture is a hand-written synthetic bar path; no market data and no engine call.
"""

from __future__ import annotations

import json
import math

import pytest
from sharpearena.fill_bracket import (
    FILL_BRACKET_SCHEMA,
    REFUSAL_DUPLICATE_ORDER_ID,
    REFUSAL_INVALID_COSTS,
    REFUSAL_INVALID_ORDER,
    REFUSAL_NO_BARS,
    REFUSAL_NO_ORDERS,
    REFUSAL_SYMBOL_MISMATCH,
    STRICT_THROUGH,
    TOUCH,
    BracketCosts,
    FillBracketRefused,
    RestingOrder,
    bracket_order,
    bracket_paper_pnl,
)
from sharpearena.paper_trading import MarketBar


def _bar(i, low, high, close, volume=1_000.0, symbol="AAA"):
    return MarketBar(
        symbol=symbol,
        timestamp=f"2026-01-01T00:{i:02d}:00Z",
        open=close,
        high=high,
        low=low,
        close=close,
        volume=volume,
        source="fixture",
    )


FREE = BracketCosts(fee_bps=0.0, slippage_bps=0.0, participation_cap=1.0)


def _buy(quantity=10.0, limit=100.0, order_id="o1", symbol="AAA"):
    return RestingOrder(order_id, symbol, "buy", quantity, limit)


def test_a_touch_fills_only_the_touch_end():
    bars = [_bar(0, low=100.0, high=101.0, close=101.0)]
    result = bracket_order(_buy(), bars, FREE)
    assert result.strict_through.filled_quantity == 0.0
    assert result.strict_through.average_fill_price is None
    assert result.strict_through.pnl == 0.0
    assert result.touch.filled_quantity == 10.0
    assert result.touch.average_fill_price == 100.0
    assert result.touch.pnl == pytest.approx(10.0)


def test_a_trade_through_fills_both_ends_and_strict_pays_slippage_and_fee():
    costs = BracketCosts(fee_bps=10.0, slippage_bps=50.0, participation_cap=1.0)
    bars = [_bar(0, low=99.0, high=101.0, close=102.0)]
    result = bracket_order(_buy(), bars, costs)
    strict, touch = result.strict_through, result.touch
    assert strict.filled_quantity == touch.filled_quantity == 10.0
    assert strict.average_fill_price == pytest.approx(100.5)
    assert touch.average_fill_price == 100.0
    assert strict.slippage_cost == pytest.approx(5.0)
    assert touch.slippage_cost == 0.0
    assert strict.fees == pytest.approx(10.0 * 100.5 * 0.001)
    assert touch.fees == pytest.approx(10.0 * 100.0 * 0.001)
    assert strict.pnl == pytest.approx(10.0 * (102.0 - 100.5) - 1.005)
    assert touch.pnl == pytest.approx(10.0 * (102.0 - 100.0) - 1.0)


def test_the_strict_end_is_capped_by_traded_volume_and_carries_the_rest():
    costs = BracketCosts(fee_bps=0.0, slippage_bps=0.0, participation_cap=0.1)
    bars = [
        _bar(0, low=99.0, high=100.5, close=100.0, volume=40.0),
        _bar(1, low=100.2, high=101.0, close=100.8, volume=500.0),
        _bar(2, low=99.5, high=100.4, close=100.0, volume=30.0),
    ]
    result = bracket_order(_buy(), bars, costs)
    strict = result.strict_through
    assert [(f.bar_index, f.quantity) for f in strict.fills] == [(0, 4.0), (2, 3.0)]
    assert strict.filled_quantity == pytest.approx(7.0)
    assert strict.unfilled_quantity == pytest.approx(3.0)
    assert [(f.bar_index, f.quantity) for f in result.touch.fills] == [(0, 10.0)]
    assert result.touch.unfilled_quantity == 0.0


def test_a_bar_with_no_volume_fills_nothing_strictly():
    bars = [_bar(0, low=90.0, high=101.0, close=95.0, volume=0.0)]
    result = bracket_order(_buy(), bars, FREE)
    assert result.strict_through.filled_quantity == 0.0
    assert result.touch.filled_quantity == 10.0


def test_sell_orders_mirror_buys():
    order = RestingOrder("s1", "AAA", "sell", 5.0, 100.0)
    touch_only = bracket_order(order, [_bar(0, low=98.0, high=100.0, close=98.0)], FREE)
    assert touch_only.strict_through.filled_quantity == 0.0
    assert touch_only.touch.pnl == pytest.approx(5.0 * (100.0 - 98.0))
    costs = BracketCosts(fee_bps=0.0, slippage_bps=100.0, participation_cap=1.0)
    through = bracket_order(order, [_bar(0, low=98.0, high=100.5, close=98.0)], costs)
    assert through.strict_through.average_fill_price == pytest.approx(99.0)
    assert through.strict_through.pnl == pytest.approx(5.0 * (99.0 - 98.0))


def test_the_ends_are_not_ordered_by_construction():
    # The price touches the bid and then falls: only the touch end bought, so it loses
    # more. Neither end is a lower or upper bound on the other.
    bars = [
        _bar(0, low=100.0, high=101.0, close=100.5),
        _bar(1, low=94.0, high=100.5, close=95.0, volume=0.0),
    ]
    result = bracket_order(_buy(), bars, FREE)
    assert result.strict_through.pnl == 0.0
    assert result.touch.pnl == pytest.approx(-50.0)
    assert result.touch.pnl < result.strict_through.pnl


def test_the_report_shows_both_ends_and_never_one_number():
    bars = {
        "AAA": [_bar(0, low=99.0, high=101.0, close=101.0)],
        "BBB": [_bar(0, low=49.0, high=50.0, close=49.0, symbol="BBB")],
    }
    orders = [_buy(), RestingOrder("o2", "BBB", "sell", 2.0, 50.0)]
    report = bracket_paper_pnl(orders, bars, FREE)
    record = report.as_record()
    assert record["schema"] == FILL_BRACKET_SCHEMA
    assert record["rank_effect"] == "none"
    assert record["ends_ordered"] is False
    assert set(record["totals"]) == {STRICT_THROUGH, TOUCH}
    for key in ("pnl", "score", "midpoint", "mid", "lower", "upper", "bracket_width"):
        assert key not in record
    assert record["totals"][STRICT_THROUGH]["pnl"] == pytest.approx(10.0)
    assert record["totals"][TOUCH]["pnl"] == pytest.approx(10.0 + 2.0)
    assert [row["order_id"] for row in record["orders"]] == ["o1", "o2"]
    assert all(STRICT_THROUGH in row and TOUCH in row for row in record["orders"])
    first = json.dumps(record, sort_keys=True, allow_nan=False)
    again = json.dumps(
        bracket_paper_pnl(orders, bars, FREE).as_record(), sort_keys=True, allow_nan=False
    )
    assert first == again


@pytest.mark.parametrize(
    "kwargs",
    [
        {"quantity": 0.0},
        {"quantity": -1.0},
        {"quantity": math.nan},
        {"limit": math.inf},
        {"limit": 0.0},
        {"order_id": ""},
        {"symbol": "bad symbol"},
    ],
)
def test_invalid_orders_are_refused(kwargs):
    with pytest.raises(FillBracketRefused) as error:
        _buy(**kwargs)
    assert error.value.code == REFUSAL_INVALID_ORDER


def test_a_boolean_quantity_is_refused():
    with pytest.raises(FillBracketRefused) as error:
        RestingOrder("o", "AAA", "buy", True, 100.0)
    assert error.value.code == REFUSAL_INVALID_ORDER


@pytest.mark.parametrize(
    "kwargs",
    [
        {"fee_bps": -1.0, "slippage_bps": 0.0, "participation_cap": 1.0},
        {"fee_bps": 0.0, "slippage_bps": math.nan, "participation_cap": 1.0},
        {"fee_bps": 0.0, "slippage_bps": 0.0, "participation_cap": 0.0},
        {"fee_bps": 0.0, "slippage_bps": 0.0, "participation_cap": 1.5},
    ],
)
def test_invalid_costs_are_refused(kwargs):
    with pytest.raises(FillBracketRefused) as error:
        BracketCosts(**kwargs)
    assert error.value.code == REFUSAL_INVALID_COSTS


def test_missing_bars_are_refused_not_read_as_no_fill():
    with pytest.raises(FillBracketRefused) as error:
        bracket_order(_buy(), [], FREE)
    assert error.value.code == REFUSAL_NO_BARS
    with pytest.raises(FillBracketRefused) as error:
        bracket_paper_pnl([_buy(symbol="BBB")], {"AAA": [_bar(0, 99, 101, 100)]}, FREE)
    assert error.value.code == REFUSAL_NO_BARS


def test_bars_for_another_symbol_are_refused():
    with pytest.raises(FillBracketRefused) as error:
        bracket_order(_buy(), [_bar(0, 99.0, 101.0, 100.0, symbol="BBB")], FREE)
    assert error.value.code == REFUSAL_SYMBOL_MISMATCH


def test_empty_and_duplicate_order_sets_are_refused():
    bars = {"AAA": [_bar(0, 99.0, 101.0, 100.0)]}
    with pytest.raises(FillBracketRefused) as error:
        bracket_paper_pnl([], bars, FREE)
    assert error.value.code == REFUSAL_NO_ORDERS
    with pytest.raises(FillBracketRefused) as error:
        bracket_paper_pnl([_buy(), _buy()], bars, FREE)
    assert error.value.code == REFUSAL_DUPLICATE_ORDER_ID
