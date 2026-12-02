# Paper PnL fill bracket

`sharpearena.fill_bracket` reports the paper PnL of resting limit orders under two fill
models at once. It is report-only: no score, rank, gate, evidence file or engine path reads
it, and its record says `"rank_effect": "none"`.

## Why two numbers

A paper fill is an assumption. When the price reaches a resting order's limit, paper
accounting fills it. A live queue may not: the price can visit the level, trade the
orders ahead in the queue, and leave. A single paper PnL hides which assumption made it,
so this report gives both.

| End | A buy fills when | Quantity per bar | Fill price | Costs |
|---|---|---|---|---|
| `strict_through` | the bar's low is strictly below the limit | at most `participation_cap` times the bar's volume; the rest carries to later bars or stays unfilled | the limit moved against the order by `slippage_bps` | fee and slippage |
| `touch` | the bar's low reaches the limit (`low <= limit`) | the whole remaining quantity on the first such bar | the limit | fee only |

Sells mirror buys on the bar's high. Both ends are marked to the last bar's close.

## Reading the two ends

The ends are named by fill model, not as a lower and an upper bound, because they are not
ordered by construction. The touch end fills more often. An order that fills on a touch
and then sees the price run against it loses money the strict end never risked, so the
touch end can be the worse one. The record states `"ends_ordered": false`.

The report never reduces the pair to one number: there is no midpoint, maximum, width or
difference field. A reader who needs one figure has to choose a fill model and say which.

A strict end that filled nothing has `average_fill_price: null` and PnL `0.0`: no position
was taken. That is a measured outcome, not a missing one.

## Refusals

Invalid input raises `FillBracketRefused` with a typed `code`, and nothing is reported:

| Code | Cause |
|---|---|
| `invalid_order` | empty id, unsupported symbol, side other than buy or sell, quantity or limit not finite and positive |
| `invalid_costs` | a negative or non-finite fee or slippage, or a participation cap outside (0, 1] |
| `no_bars_after_decision` | no bars for the order's symbol; an order with no bars is not read as unfilled |
| `bar_symbol_mismatch` | a bar for a different symbol than the order |
| `no_orders` | an empty order set |
| `duplicate_order_id` | two orders with one id |

## Use

```python
from sharpearena.fill_bracket import BracketCosts, RestingOrder, bracket_paper_pnl

report = bracket_paper_pnl(
    [RestingOrder("o1", "AAA", "buy", 10.0, 100.0)],
    {"AAA": bars_after_decision},  # sharpearena.paper_trading.MarketBar, oldest first
    BracketCosts(fee_bps=10.0, slippage_bps=5.0, participation_cap=0.1),
)
record = report.as_record()  # schema sharpearena.paper-fill-bracket.v1
```

The caller supplies the bars that follow the decision. The module does not fetch data and
does not check bar timestamps against the decision time.

## Scope

The forward paper path in `paper_trading.py` submits market orders only and records the
broker's fill price; this report does not change that path or its evidence. It answers a
different question: what resting orders at a decision price would have earned under each
fill assumption. The native limit order book behind `LOBMarketEnv` matches with price-time priority and
needs no bracket.
