"""Cost-adjusted run-metrics for a SharpeArena rollout.

:class:`RunMetrics` is a **diagnostic** block — separate from the env reward and from the
SharpeBench score, never a scored signal. It tracks the cheap, deterministic facts about a
run (step count, invalid decisions, agent-supplied token / byte / latency budgets, realized
return, max drawdown) so a leaderboard can rank **cost-adjusted, process-checked**
performance rather than raw Sharpe.

:func:`cost_adjusted_score` combines the authoritative SharpeBench composite with a bounded
efficiency penalty. The SharpeBench score stays authoritative; the penalty only ever shrinks
a positive score (and, symmetrically, makes a negative score worse), so a cheaper run with
the same edge ranks above an expensive one — but no amount of frugality can manufacture
edge that the kernel did not credit.

:meth:`RunMetrics.behaviour_diagnostics` adds a report-only behaviour panel: the effective
number of names (``1 / HHI`` of absolute weights) and the cash weight, per step and per
episode. It is a separate report under its own schema, it never enters :meth:`to_dict` or
:func:`cost_adjusted_score`, and it reads the weights :meth:`RunMetrics.record_step` already
receives. A closet indexer, a book spread across nearly the whole universe with small tilts,
shows an effective number of names close to the universe size; a return earned while
mostly in cash shows a high cash weight.

Determinism: this module never reads a wall clock. ``time_to_decision`` durations are
accepted as inputs (seconds), so a replay reproduces the same metrics.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

# Per-unit fee estimate (fraction of turnover) used only for the diagnostic ``cost_drag``.
_DEFAULT_FEE_RATE = 0.001


class RunMetrics:
    """Per-run diagnostic counters, with normalized initial NAV 1.0.

    ``nav`` observations are post-step wealth in units of initial capital, not
    absolute account balances. Downside risk uses zero-target RMS over all bars.
    Undefined Sortino/Calmar ratios retain the documented zero display sentinel.
    Update via :meth:`record_step`; read via :meth:`to_dict`.
    """

    def __init__(self) -> None:
        self.steps = 0
        self.invalid_decisions = 0
        self.decision_durations: list[float] = []  # seconds, agent-supplied
        self.tokens = 0
        self.tool_response_bytes = 0
        self._navs: list[float] = []
        self._returns: list[float] = []
        self._prev_weights: Optional[np.ndarray] = None
        self._behaviour: list[dict] = []
        self.realized_return = 0.0
        self.max_drawdown = 0.0
        self.volatility = 0.0
        self.downside_deviation = 0.0
        self.sortino = 0.0
        self.calmar = 0.0
        self.var_95 = 0.0
        self.cvar_95 = 0.0
        self.tail_ratio = 0.0
        self.turnover = 0.0

    def record_step(
        self,
        *,
        reward: float = 0.0,
        nav: Optional[float] = None,
        invalid: bool = False,
        duration: Optional[float] = None,
        tokens: int = 0,
        tool_response_bytes: int = 0,
        weights: Optional[Sequence[float]] = None,
    ) -> None:
        self.steps += 1
        if invalid:
            self.invalid_decisions += 1
        if duration is not None:
            self.decision_durations.append(float(duration))
        self.tokens += int(tokens)
        self.tool_response_bytes += int(tool_response_bytes)
        if nav is not None:
            prev = self._navs[-1] if self._navs else 1.0
            self._returns.append(float(nav) / prev - 1.0 if prev else 0.0)
            self._navs.append(float(nav))
        else:
            prev = self._navs[-1] if self._navs else 1.0
            self._navs.append(prev * (1.0 + float(reward)))
            self._returns.append(float(reward))
        self._behaviour.append(_behaviour_row(weights))
        if weights is not None:
            w = np.asarray(weights, dtype=float).ravel()
            base = (
                self._prev_weights
                if self._prev_weights is not None and self._prev_weights.shape == w.shape
                else np.zeros_like(w)
            )
            self.turnover += float(np.abs(w - base).sum())
            self._prev_weights = w.copy()
        self._recompute()

    def _recompute(self) -> None:
        if not self._navs:
            return
        self.realized_return = self._navs[-1] - 1.0
        peak = 1.0
        mdd = 0.0
        for v in self._navs:
            peak = max(peak, v)
            if peak > 0.0:
                mdd = max(mdd, (peak - v) / peak)
        self.max_drawdown = mdd

        r = np.asarray(self._returns, dtype=float)
        if r.size == 0:
            return
        self.volatility = float(np.std(r))
        shortfalls = np.minimum(r, 0.0)
        self.downside_deviation = float(np.sqrt(np.mean(np.square(shortfalls))))
        self.sortino = (
            float(r.mean() / self.downside_deviation)
            if self.downside_deviation > 0.0
            else 0.0
        )
        self.calmar = (
            self.realized_return / self.max_drawdown if self.max_drawdown > 0.0 else 0.0
        )
        p5 = float(np.percentile(r, 5))
        p95 = float(np.percentile(r, 95))
        self.var_95 = p5
        tail = r[r <= p5]
        self.cvar_95 = float(tail.mean()) if tail.size else 0.0
        self.tail_ratio = p95 / abs(p5) if p5 != 0.0 else 0.0

    @property
    def time_to_decision(self) -> float:
        """Mean agent-supplied decision latency (seconds); ``0.0`` if none supplied."""
        return (
            sum(self.decision_durations) / len(self.decision_durations)
            if self.decision_durations
            else 0.0
        )

    def behaviour_diagnostics(self) -> dict:
        """The report-only behaviour panel: per-step rows and an episode summary.

        Each step row has a ``status``: ``"ok"``, ``"no_position"`` (finite weights, all
        zero, so concentration is undefined and the cash weight is 1), ``"missing"`` (no
        weights were recorded) or ``"non_finite"``. ``effective_names`` and
        ``breadth_share`` are ``None`` unless the status is ``"ok"``; ``cash_weight`` is
        ``None`` for ``"missing"`` and ``"non_finite"``. Nothing unknown is read as zero.

        The summary means are ``None`` unless every step's weights were recorded and finite
        (``complete``), so a mean over part of an episode never stands for the whole. The
        effective-names mean is over ``"ok"`` steps only and says how many there were.
        """
        rows = [dict(row) for row in self._behaviour]
        counts = {
            status: sum(1 for row in rows if row["status"] == status)
            for status in ("ok", "no_position", "missing", "non_finite")
        }
        complete = bool(rows) and counts["missing"] == 0 and counts["non_finite"] == 0

        def mean(key: str) -> Optional[float]:
            values = [row[key] for row in rows if row[key] is not None]
            if not complete or not values:
                return None
            return float(np.mean(values))

        return {
            "schema": BEHAVIOUR_SCHEMA,
            "role": "report_only_not_scored",
            "steps": rows,
            "summary": {
                "steps": len(rows),
                "complete": complete,
                **{f"steps_{status}": n for status, n in counts.items()},
                "mean_effective_names": mean("effective_names"),
                "mean_breadth_share": mean("breadth_share"),
                "mean_cash_weight": mean("cash_weight"),
            },
        }

    def to_dict(self) -> dict:
        return {
            "steps": self.steps,
            "invalid_decisions": self.invalid_decisions,
            "time_to_decision": self.time_to_decision,
            "total_decision_seconds": sum(self.decision_durations),
            "tokens": self.tokens,
            "tool_response_bytes": self.tool_response_bytes,
            "realized_return": self.realized_return,
            "max_drawdown": self.max_drawdown,
            "volatility": self.volatility,
            "downside_deviation": self.downside_deviation,
            "sortino": self.sortino,
            "calmar": self.calmar,
            "var_95": self.var_95,
            "cvar_95": self.cvar_95,
            "tail_ratio": self.tail_ratio,
            "turnover": self.turnover,
            "cost_drag": self.turnover * _DEFAULT_FEE_RATE,
        }


BEHAVIOUR_SCHEMA = "sharpearena.behaviour-diagnostics.v1"


def _behaviour_row(weights: Optional[Sequence[float]]) -> dict:
    """One step of the behaviour panel from the target weights, failing closed.

    ``gross`` is the sum of absolute weights; ``cash_weight = 1 - gross`` is the share of
    capital in no position, long or short (negative when levered). ``effective_names`` is
    ``1 / sum(p_i^2)`` with ``p_i = |w_i| / gross``, between 1 (one name) and the number of
    names (an equal-weight book), and ``breadth_share`` divides it by that number.
    """
    if weights is None:
        return _empty_row("missing")
    w = np.asarray(weights, dtype=float).ravel()
    if w.size == 0:
        return _empty_row("missing")
    if not np.all(np.isfinite(w)):
        return _empty_row("non_finite")
    a = np.abs(w)
    gross = float(a.sum())
    if gross == 0.0:
        row = _empty_row("no_position")
        row["cash_weight"] = 1.0
        row["n_names"] = int(w.size)
        return row
    p = a / gross
    effective = float(1.0 / np.sum(p * p))
    return {
        "status": "ok",
        "n_names": int(w.size),
        "effective_names": effective,
        "breadth_share": effective / w.size,
        "cash_weight": 1.0 - gross,
    }


def _empty_row(status: str) -> dict:
    return {
        "status": status,
        "n_names": None,
        "effective_names": None,
        "breadth_share": None,
        "cash_weight": None,
    }


# Default per-unit cost weights. ``invalid`` is punished hardest (a malformed decision is a
# process failure); token/byte/latency are gentle so they only break ties between agents of
# comparable edge.
_DEFAULT_WEIGHTS = {
    "invalid": 1.0,
    "token": 1e-4,
    "byte": 1e-6,
    "time": 0.1,
    "turnover": 0.0,  # diagnostic by default; operators may opt turnover into the penalty
}


def cost_adjusted_score(
    composite_score: dict,
    metrics: RunMetrics,
    *,
    base_key: str = "deflated_sharpe",
    weights: Optional[dict] = None,
) -> float:
    """Combine the authoritative SharpeBench composite with a bounded efficiency penalty.

    ``base = composite_score[base_key]`` (the deflated Sharpe the benchmark ranks on).
    ``cost`` is a per-step average of the weighted invalid-decision / token / byte / latency
    budgets; ``penalty = 1 / (1 + cost) ∈ (0, 1]``. Nonnegative bases use
    ``base * penalty``. Negative bases use ``base * (2 - penalty)``: greater
    cost makes the result worse, bounded between ``2 * base`` and ``base``.
    This is an opt-in diagnostic ordering, not the official eligibility/rank key.
    """
    w = {**_DEFAULT_WEIGHTS, **(weights or {})}
    base = float(composite_score.get(base_key, 0.0)) if composite_score else 0.0

    steps = max(metrics.steps, 1)
    raw_cost = (
        w["invalid"] * metrics.invalid_decisions
        + w["token"] * metrics.tokens
        + w["byte"] * metrics.tool_response_bytes
        + w["time"] * sum(metrics.decision_durations)
        + w["turnover"] * metrics.turnover
    )
    cost = max(raw_cost, 0.0) / steps
    penalty = 1.0 / (1.0 + cost)  # ∈ (0, 1]
    return base * penalty if base >= 0.0 else base * (2.0 - penalty)


__all__ = [
    "BEHAVIOUR_SCHEMA",
    "RunMetrics",
    "cost_adjusted_score",
]
