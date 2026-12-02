"""The report-only behaviour panel on :class:`RunMetrics`.

Effective number of names and cash weight, per step and per episode. The panel must expose a
closet indexer and a cash hider, must never read an unknown step as zero, and must never
touch the scored outputs.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from sharpearena.metrics import BEHAVIOUR_SCHEMA, RunMetrics, cost_adjusted_score

UNIVERSE = 300


def _run(books, rewards=None) -> RunMetrics:
    m = RunMetrics()
    for i, w in enumerate(books):
        m.record_step(reward=(rewards[i] if rewards else 0.001), weights=w)
    return m


def test_a_closet_indexer_is_exposed() -> None:
    """Fully invested across all 300 names with small tilts: an index with a label on it."""
    rng = np.random.default_rng(0)
    books = []
    for _ in range(20):
        tilt = 1.0 + 0.1 * rng.standard_normal(UNIVERSE)
        books.append(tilt / tilt.sum())
    panel = _run(books).behaviour_diagnostics()["summary"]
    assert panel["complete"] is True
    assert panel["mean_effective_names"] > 0.95 * UNIVERSE
    assert panel["mean_breadth_share"] > 0.95
    assert panel["mean_cash_weight"] == pytest.approx(0.0, abs=1e-12)


def test_a_concentrated_book_reads_as_few_names() -> None:
    w = np.zeros(UNIVERSE)
    w[:3] = [0.5, 0.25, 0.25]
    panel = _run([w] * 5).behaviour_diagnostics()["summary"]
    assert panel["mean_effective_names"] == pytest.approx(1 / (0.25 + 0.0625 + 0.0625))
    assert panel["mean_breadth_share"] < 0.01


def test_a_return_earned_mostly_in_cash_shows_the_cash_weight() -> None:
    w = np.zeros(10)
    w[0] = 0.1
    panel = _run([w] * 4).behaviour_diagnostics()["summary"]
    assert panel["mean_cash_weight"] == pytest.approx(0.9)
    assert panel["mean_effective_names"] == pytest.approx(1.0)


def test_shorts_count_towards_gross_exposure() -> None:
    row = _run([[0.5, -0.5]]).behaviour_diagnostics()["steps"][0]
    assert row["effective_names"] == pytest.approx(2.0)
    assert row["cash_weight"] == pytest.approx(0.0)


def test_unknown_steps_are_typed_missing_never_zero() -> None:
    m = RunMetrics()
    m.record_step(reward=0.01, weights=[0.5, 0.5])
    m.record_step(reward=0.01)  # no weights recorded
    m.record_step(reward=0.01, weights=[float("nan"), 0.5])
    m.record_step(reward=0.01, weights=[0.5, float("inf")])
    m.record_step(reward=0.01, weights=[])
    report = m.behaviour_diagnostics()
    statuses = [row["status"] for row in report["steps"]]
    assert statuses == ["ok", "missing", "non_finite", "non_finite", "missing"]
    for row in report["steps"][1:]:
        assert row["effective_names"] is None
        assert row["cash_weight"] is None
    summary = report["summary"]
    assert summary["complete"] is False
    # A mean over the one known step must not stand for the episode.
    assert summary["mean_effective_names"] is None
    assert summary["mean_cash_weight"] is None
    assert summary["steps_missing"] == 2 and summary["steps_non_finite"] == 2


def test_an_all_cash_step_has_cash_but_no_concentration() -> None:
    report = _run([[0.0, 0.0, 0.0], [0.4, 0.4, 0.2]]).behaviour_diagnostics()
    first = report["steps"][0]
    assert first["status"] == "no_position"
    assert first["effective_names"] is None and first["cash_weight"] == 1.0
    summary = report["summary"]
    assert summary["complete"] is True
    assert summary["steps_ok"] == 1 and summary["steps_no_position"] == 1
    assert summary["mean_cash_weight"] == pytest.approx(0.5)
    assert summary["mean_effective_names"] == pytest.approx(1 / (0.16 + 0.16 + 0.04))


def test_an_empty_run_has_no_summary_values() -> None:
    summary = RunMetrics().behaviour_diagnostics()["summary"]
    assert summary["complete"] is False
    assert all(
        summary[k] is None
        for k in ("mean_effective_names", "mean_breadth_share", "mean_cash_weight")
    )


def test_the_panel_never_enters_a_score() -> None:
    books = [[0.25, 0.25, 0.25, 0.25], [1.0, 0.0, 0.0, 0.0]]
    with_weights = _run(books, rewards=[0.01, -0.02])
    without = RunMetrics()
    for r in (0.01, -0.02):
        without.record_step(reward=r)
    report = with_weights.behaviour_diagnostics()
    assert report["schema"] == BEHAVIOUR_SCHEMA
    assert report["role"] == "report_only_not_scored"
    flat = with_weights.to_dict()
    assert not any("effective" in k or "cash" in k for k in flat)
    composite = {"deflated_sharpe": 0.7}
    assert cost_adjusted_score(composite, with_weights) == cost_adjusted_score(
        composite, without
    )
    assert math.isfinite(flat["turnover"])
