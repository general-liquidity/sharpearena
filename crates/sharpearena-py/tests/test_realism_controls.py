"""Negative controls and fit labels for the realism statistics.

``realism_controls`` records what a Gaussian, a flat-volatility and a shuffled market score
on every stylized fact, and ``fit_labels`` says which facts a tier was tuned to. The held-out
check runs ``martingale_v1`` on seeds no fit, report, stress or realism-study band touched.
It is synthetic: the repository holds no real held-out tape, so validation against real
held-out windows is a scope disclosure (``EVALUATION.md``), not something these tests show.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from sharpearena import certify_realism, fit_labels, realism_controls, stylized_facts
from sharpearena.realism import CONTROL_ARMS, FIT_LABELS
from sharpearena.sharpearena_py import generate_scenario_json

# Disjoint from the martingale_v1 fit [0, 128), report [128, 256) and stress
# [40000, 44096) bands, and from the realism study's 20000, 21000 and 29000 bands.
HELD_OUT_SEEDS = range(90_000, 90_032)


def _closes(seed: int, mode: str = "martingale_v1") -> np.ndarray:
    data = json.loads(generate_scenario_json(seed, 4, 120, mode))
    closes = data["closes"]
    return np.stack([np.asarray(closes[s], dtype=np.float64) for s in sorted(closes)], axis=1)


def _garch_panel(seed: int, n: int = 240, k: int = 4) -> np.ndarray:
    """Returns with clustered volatility and fat tails by construction."""
    rng = np.random.default_rng(seed)
    out = np.empty((n, k))
    for c in range(k):
        var, prev = 1e-4, 0.0
        for t in range(n):
            var = 2e-6 + 0.12 * prev * prev + 0.86 * var
            prev = np.sqrt(var) * rng.standard_t(5) / np.sqrt(5 / 3)
            out[t, c] = prev
    return out


def test_the_fact_list_matches_stylized_facts() -> None:
    facts = stylized_facts(_garch_panel(1), kind="return")
    assert set(fit_labels("calm")) == set(facts)


def test_every_fact_gets_every_control_and_a_label() -> None:
    out = realism_controls(_garch_panel(2), kind="return", tier="martingale_v1", replicates=8)
    assert set(out) == set(stylized_facts(_garch_panel(2), kind="return"))
    for fact, row in out.items():
        assert set(row["controls"]) == set(CONTROL_ARMS)
        assert set(row["above_control_q95"]) == set(CONTROL_ARMS)
        assert row["fit"] == ("fitted" if fact in FIT_LABELS["martingale_v1"] else "out_of_fit")


def test_a_clustered_fat_tailed_panel_beats_the_controls_a_gaussian_panel_does_not() -> None:
    garch = realism_controls(_garch_panel(3, n=1000), kind="return", replicates=32)
    assert garch["abs_return_autocorr"]["above_control_q95"] == {
        "gaussian": True,
        "flat_volatility": True,
        "shuffled": True,
    }
    assert garch["excess_kurtosis"]["above_control_q95"]["gaussian"] is True
    # Shuffling keeps the marginal, so kurtosis cannot separate from it. That is the point
    # of recording the shuffled control: a kurtosis "pass" says nothing about ordering.
    assert garch["excess_kurtosis"]["above_control_q95"]["shuffled"] is False

    iid = np.random.default_rng(4).standard_normal((1000, 4)) * 0.01
    gauss = realism_controls(iid, kind="return", replicates=32)
    assert gauss["abs_return_autocorr"]["above_control_q95"]["shuffled"] is False
    assert gauss["excess_kurtosis"]["above_control_q95"]["gaussian"] is False


def test_an_undefined_fact_is_never_read_as_above_a_control() -> None:
    constant = np.full((40, 1), 0.001)
    with np.errstate(all="ignore"):
        out = realism_controls(constant, kind="return", replicates=4)
    for row in out.values():
        assert all(v is None for v in row["above_control_q95"].values())


def test_bad_inputs_are_refused() -> None:
    with pytest.raises(ValueError, match="unknown tier"):
        fit_labels("martingale_v2")
    with pytest.raises(ValueError, match="unknown tier"):
        realism_controls(_garch_panel(6), kind="return", tier="calmm", replicates=2)
    with pytest.raises(ValueError, match="replicates"):
        realism_controls(_garch_panel(6), kind="return", replicates=1)
    bad = _garch_panel(6)
    bad[3, 1] = np.nan
    with pytest.raises(ValueError, match="finite"):
        realism_controls(bad, kind="return", replicates=2)


def test_controls_do_not_change_the_certificate() -> None:
    panel = _closes(90_000)
    before = certify_realism(panel)
    realism_controls(panel, tier="martingale_v1", replicates=4)
    after = certify_realism(panel)
    assert before == after


def test_martingale_v1_fitted_facts_separate_from_controls_on_held_out_seeds() -> None:
    above: dict[tuple[str, str], int] = {}
    for seed in HELD_OUT_SEEDS:
        out = realism_controls(_closes(seed), tier="martingale_v1", replicates=32)
        for fact, row in out.items():
            for arm, flag in row["above_control_q95"].items():
                above[(fact, arm)] = above.get((fact, arm), 0) + bool(flag)
    n = len(HELD_OUT_SEEDS)
    # Fitted facts, on seeds the fit never saw. Measured when written: 30, 29 and 32 of 32.
    assert above[("abs_return_autocorr", "shuffled")] >= 0.75 * n
    assert above[("abs_return_autocorr", "gaussian")] >= 0.75 * n
    assert above[("excess_kurtosis", "gaussian")] >= 0.75 * n
    # The shuffled control keeps the marginal, so fat tails alone never beat it (1 of 32).
    assert above[("excess_kurtosis", "shuffled")] <= 0.25 * n
