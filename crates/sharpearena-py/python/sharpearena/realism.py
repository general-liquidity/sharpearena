"""Stylized-facts realism diagnostic for generated market panels.

A market simulator is only useful if the tapes it emits *look like* real markets. This
module is the diagnostic that certifies exactly that: given a returns/price panel it
computes the canonical empirical stylized facts of financial returns (Cont 2001) and
grades each against a believability threshold.

The facts computed by :func:`stylized_facts`:

* **excess_kurtosis**: leptokurtosis. Real return distributions are fat-tailed (positive
  excess kurtosis over the Gaussian's 3); a Gaussian scores ~0.
* **abs_return_autocorr**: volatility clustering. Signed returns are ~uncorrelated but
  ``|return|`` is positively autocorrelated and decays slowly; the mean of that
  autocorrelation over the first few lags is a one-number clustering score.
* **zumbach_asymmetry**: time-reversal asymmetry (Zumbach 2009). Past coarse-grained
  volatility predicts future fine-grained volatility better than the reverse, so the
  coarse->fine minus fine->coarse correlation gap is positive in real markets and ~0 for a
  time-symmetric process. Computed at a lag equal to the coarse window so the two vol
  measures never share a return.
* **gain_loss_skew**: the gain/loss asymmetry of the return distribution (its skewness);
  equities are typically left-skewed (fatter loss tail).
* **aggregational_gaussianity**: as returns are summed over longer horizons the
  distribution drifts back toward Gaussian.  The fact is the reduction in *absolute*
  excess kurtosis (distance from Gaussian), not merely a signed-kurtosis difference:
  a platykurtic series becoming less platykurtic is convergence too.
* **fano_factor**: an exploratory intermittency proxy, the Bessel-corrected sample
  variance/mean of large-move exceedance counts, divided by its exact conditional-IID
  finite-panel expectation.  Conditioning on the observed total exceedance count makes
  the estimated threshold harmless for this null; ratio 1 is neutral, although the
  small number of windows still makes it too noisy to gate the default certificate.

:func:`certify_realism` grades a panel against :data:`DEFAULT_THRESHOLDS` (or caller
overrides) and returns a :class:`RealismReport` with a per-fact pass/fail and an overall
verdict.

This is a **test gate / diagnostic**, not part of the byte-identical generation hot path,
so it is free to use ``log``/``sqrt`` and other transcendentals. It is pure over an
injected panel: it never touches the native engine or any RNG.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Optional

import numpy as np


def _as_returns(panel, kind: str) -> np.ndarray:
    """Coerce ``panel`` to a 2-D ``(T, n_series)`` returns array.

    ``kind="price"`` takes log returns of a strictly-positive price panel; ``kind="return"``
    treats the panel as returns already. A 1-D panel is read as a single series.
    """
    a = np.asarray(panel, dtype=np.float64)
    if a.ndim == 1:
        a = a.reshape(-1, 1)
    if a.ndim != 2:
        raise ValueError("panel must be 1-D or 2-D (time on axis 0, series on axis 1)")
    if kind == "return":
        r = a
    elif kind == "price":
        if a.shape[0] < 2:
            raise ValueError("a price panel needs at least 2 rows to form a return")
        if not np.all(a > 0.0):
            raise ValueError("a price panel must be strictly positive to take log returns")
        r = np.diff(np.log(a), axis=0)
    else:
        raise ValueError("kind must be 'price' or 'return'")
    if r.shape[0] < 2:
        raise ValueError("need at least 2 returns to compute stylized facts")
    return r


def _columns(r: np.ndarray):
    return (r[:, c] for c in range(r.shape[1]))


def _excess_kurtosis_series(x: np.ndarray) -> float:
    x = x - x.mean()
    s = x.std()
    if s == 0.0:
        return np.nan
    return float(np.mean(x**4) / s**4 - 3.0)


def _excess_kurtosis(r: np.ndarray) -> float:
    return float(np.nanmean([_excess_kurtosis_series(x) for x in _columns(r)]))


def _abs_return_autocorr(r: np.ndarray, lags: int) -> float:
    """Mean autocorrelation of ``|return|`` over lags ``1..lags`` (volatility clustering)."""
    vals: list[float] = []
    for x in _columns(r):
        a = np.abs(x)
        a = a - a.mean()
        denom = float(np.sum(a * a))
        if denom == 0.0:
            continue
        for k in range(1, min(lags, len(a) - 1) + 1):
            vals.append(float(np.sum(a[k:] * a[:-k]) / denom))
    return float(np.nanmean(vals)) if vals else np.nan


@lru_cache(maxsize=32)
def _abs_acf_iid_upper(n_returns: int, n_series: int, lags: int) -> float:
    """Reproducible 95th-percentile IID null for the actual mean-|r|-ACF estimator.

    The familiar zero population ACF is not the null of this short-panel estimator:
    finite samples, demeaning and averaging ten lags make a raw ``> 0`` check reject
    IID panels far more often than its name suggests.  We therefore pre-calibrate the
    *estimator* against 20,000 independent Gaussian panels of exactly the requested
    geometry.  The seed, number of replicates and quantile are fixed constants, never
    fitted to a generated market panel.  Chunking bounds memory and the cache means a
    paper sweep pays the calibration once per geometry.
    """
    if n_returns < 3 or n_series < 1 or lags < 1:
        return float("nan")
    rng = np.random.default_rng(0xA11CE_2026 + 1009 * n_returns + 31 * n_series + lags)
    draws: list[np.ndarray] = []
    n_rep, chunk = 20_000, 1_000
    effective_lags = min(lags, n_returns - 1)
    for start in range(0, n_rep, chunk):
        x = np.abs(rng.standard_normal((min(chunk, n_rep - start), n_returns, n_series)))
        x -= x.mean(axis=1, keepdims=True)
        denom = np.sum(x * x, axis=1)
        acfs = []
        for k in range(1, effective_lags + 1):
            acfs.append(np.sum(x[:, k:, :] * x[:, :-k, :], axis=1) / denom)
        draws.append(np.mean(np.stack(acfs, axis=1), axis=(1, 2)))
    return float(np.quantile(np.concatenate(draws), 0.95))


def _zumbach_asymmetry(r: np.ndarray, window: int) -> float:
    """Coarse->fine minus fine->coarse volatility-correlation gap at lag == ``window``.

    ``fine`` is instantaneous ``|return|``; ``coarse`` is its trailing ``window``-bar mean.
    The lag equals the window so the coarse measure and the lagged fine measure never share
    a return (which would inject a spurious contemporaneous correlation).
    """
    lag = window
    vals: list[float] = []
    kernel = np.ones(window) / window
    for x in _columns(r):
        fine = np.abs(x)
        if len(fine) <= lag + 1:
            continue
        coarse = np.convolve(fine, kernel, mode="full")[: len(fine)]  # trailing MA
        cf = np.corrcoef(coarse[:-lag], fine[lag:])[0, 1]
        fc = np.corrcoef(fine[:-lag], coarse[lag:])[0, 1]
        vals.append(float(cf - fc))
    return float(np.nanmean(vals)) if vals else np.nan


def _gain_loss_skew(r: np.ndarray) -> float:
    vals: list[float] = []
    for x in _columns(r):
        x = x - x.mean()
        s = x.std()
        if s == 0.0:
            continue
        vals.append(float(np.mean(x**3) / s**3))
    return float(np.nanmean(vals)) if vals else np.nan


def _aggregational_gaussianity(r: np.ndarray, horizon: int) -> float:
    """Reduction in absolute excess-kurtosis distance from Gaussian on aggregation.

    A signed difference misclassifies a platykurtic panel that moves from, for example,
    -1.0 to -0.3 as moving *away* from Gaussian.  ``abs(k_1) - abs(k_h)`` is positive
    exactly when the horizon-aggregated series is closer to zero excess kurtosis.
    """
    n_blocks = r.shape[0] // horizon
    if n_blocks < 2:
        return np.nan
    agg = r[: n_blocks * horizon].reshape(n_blocks, horizon, r.shape[1]).sum(axis=1)
    return float(abs(_excess_kurtosis(r)) - abs(_excess_kurtosis(agg)))


def _fano_factor(r: np.ndarray, window: int, z: float) -> float:
    """Finite-panel-calibrated exploratory Fano ratio of large-move counts.

    For each series, condition on the observed number ``M`` of exceedances among ``N``
    bars.  Under IID placement of those events, the block counts are multivariate
    hypergeometric and the exact expectation of the Bessel-corrected sample Fano is
    ``N * (1 - M/N) / (N - 1)``.  Dividing by that quantity makes the reported ratio
    neutral at one for the *actual finite-panel estimator*, rather than comparing a
    Bernoulli count process to an inapplicable Poisson limit.  This remains descriptive:
    with only twelve ten-bar blocks it is not a stable certificate statistic.
    """
    vals: list[float] = []
    for x in _columns(r):
        a = np.abs(x)
        thr = a.mean() + z * a.std()
        events = (a > thr).astype(np.float64)
        n_blocks = len(events) // window
        if n_blocks < 2:
            continue
        counts = events[: n_blocks * window].reshape(n_blocks, window).sum(axis=1)
        mean = counts.mean()
        if mean > 0.0:
            n_obs = n_blocks * window
            p = float(counts.sum()) / n_obs
            conditional_iid_fano = n_obs * (1.0 - p) / (n_obs - 1.0)
            if conditional_iid_fano > 0.0:
                vals.append(float((counts.var(ddof=1) / mean) / conditional_iid_fano))
    return float(np.nanmean(vals)) if vals else np.nan


def stylized_facts(
    panel,
    *,
    kind: str = "price",
    abs_acf_lags: int = 10,
    coarse_window: int = 5,
    agg_horizon: int = 4,
    fano_window: int = 10,
    fano_z: float = 2.0,
) -> dict[str, float]:
    """Compute the stylized-facts vector of a returns/price ``panel``.

    ``panel`` is a 1-D series or a 2-D ``(T, n_series)`` array; per-series facts are
    averaged. ``kind="price"`` (default) takes log returns of a positive price panel,
    ``kind="return"`` treats the panel as returns. Returns a dict of the six facts described
    in the module docstring. Any fact that is undefined for the given panel (too few bars,
    a constant series) is returned as ``nan`` rather than raising.
    """
    r = _as_returns(panel, kind)
    return {
        "excess_kurtosis": _excess_kurtosis(r),
        "abs_return_autocorr": _abs_return_autocorr(r, abs_acf_lags),
        "zumbach_asymmetry": _zumbach_asymmetry(r, coarse_window),
        "gain_loss_skew": _gain_loss_skew(r),
        "aggregational_gaussianity": _aggregational_gaussianity(r, agg_horizon),
        "fano_factor": _fano_factor(r, fano_window, fano_z),
    }


# Directional believability bounds for a real market, ``fact -> (low, high)`` inclusive
# (``None`` == unbounded). A fact with no entry here is reported but not gated. Defaults
# encode the sign of each empirical stylized fact; skew and Zumbach asymmetry are left
# informational because their sign is asset- and regime-dependent.
DEFAULT_THRESHOLDS: dict[str, tuple[Optional[float], Optional[float]]] = {
    "excess_kurtosis": (0.0, None),            # fat-tailed / leptokurtic
    "abs_return_autocorr": (0.0, None),        # volatility clustering present
    "aggregational_gaussianity": (0.0, None),  # kurtosis decays on aggregation
}


# A reproducible Calm calibration candidate.  It passed the earlier raw-positive-ACF
# screen, but fails the subsequent finite-panel-calibrated ACF confirmation; it is not a
# certified preset.  Mirrors ``ScenarioSpec::calm_calibration_candidate()`` in the crate.
# The default (all-zero) Calm tape is unchanged and remains uncertified.
CALM_CALIBRATION_CANDIDATE_KNOBS: dict[str, float] = {
    "vol_clustering": 0.5,
    "jump_burst_probability": 0.02,
    "jump_burst_persistence": 0.0,
    "jump_burst_size": 0.015,
}


@dataclass(frozen=True)
class RealismReport:
    """The graded output of :func:`certify_realism`.

    ``facts`` is the full stylized-facts vector; ``checks`` maps each *gated* fact to its
    pass/fail; ``passed`` is the conjunction over ``checks`` (a panel with no gated facts
    trivially passes). ``thresholds`` records the bounds actually applied.
    """

    facts: dict[str, float]
    checks: dict[str, bool]
    passed: bool
    thresholds: dict[str, tuple[Optional[float], Optional[float]]] = field(default_factory=dict)


def certify_realism(
    panel,
    thresholds: Optional[dict[str, tuple[Optional[float], Optional[float]]]] = None,
    **facts_kwargs,
) -> RealismReport:
    """Grade a ``panel`` against believability ``thresholds`` (defaults merged in).

    ``thresholds`` maps a fact name to an inclusive ``(low, high)`` band (either bound may
    be ``None``). Provided entries override :data:`DEFAULT_THRESHOLDS`; a fact whose value is
    ``nan`` fails its check. Extra keyword args flow through to :func:`stylized_facts`.
    """
    merged = dict(DEFAULT_THRESHOLDS)
    if thresholds is not None:
        merged.update(thresholds)
    facts = stylized_facts(panel, **facts_kwargs)
    returns = _as_returns(panel, facts_kwargs.get("kind", "price"))
    checks: dict[str, bool] = {}
    applied = dict(merged)
    for name, (low, high) in merged.items():
        value = facts.get(name, np.nan)
        ok = np.isfinite(value)
        if name == "abs_return_autocorr" and (thresholds is None or name not in thresholds):
            # A one-sided 5% IID-null calibration of this finite-panel estimator.
            low = _abs_acf_iid_upper(
                returns.shape[0], returns.shape[1], int(facts_kwargs.get("abs_acf_lags", 10))
            )
            applied[name] = (low, None)
        if ok and low is not None:
            ok = value >= low
        if ok and high is not None:
            ok = value <= high
        checks[name] = bool(ok)
    return RealismReport(
        facts=facts,
        checks=checks,
        passed=all(checks.values()),
        thresholds=applied,
    )


# ---------------------------------------------------------------------------------------
# Negative controls and fit labels
# ---------------------------------------------------------------------------------------
#
# A realism statistic that a wrong market also scores well on proves nothing. For every
# fact, :func:`realism_controls` records what three known-wrong markets score on the same
# geometry, beside the panel's own value:
#
# * ``gaussian``: each series replaced by IID Gaussian draws at its own mean and standard
#   deviation. No fat tails, no clustering, no asymmetry.
# * ``flat_volatility``: every series replaced by IID Gaussian draws at one pooled standard
#   deviation, so volatility is flat across symbols and time.
# * ``shuffled``: each series independently permuted. The marginal distribution is the
#   panel's own; every time-ordering fact is destroyed.
#
# The controls are seeded and fixed, never fitted to the panel beyond its own moments, and
# they never enter :func:`certify_realism`, whose output is unchanged.

CONTROL_ARMS: tuple[str, ...] = ("gaussian", "flat_volatility", "shuffled")

DEFAULT_CONTROL_REPLICATES = 64
DEFAULT_CONTROL_SEED = 0x5EA1_C0DE

# Which facts a tier's parameters were chosen to reproduce. A fitted fact passing shows the
# fit holds; only an ``out_of_fit`` fact is evidence the generator reproduces something it
# was not tuned to. A tier absent here was never fitted to any fact, so every fact is
# ``out_of_fit`` for it; a name that is not a shipped tier is refused.
#
# * ``martingale_v1``: fitted by simulated moments to excess kurtosis and mean ``|r|``
#   autocorrelation (and daily volatility, not a fact here) on seeds ``[0, 128)``
#   (``studies/generator-calibration/PROTOCOL.md``).
# * ``calm_calibration_candidate``: the knob cell was selected by the realism gate's own
#   pass count, so the three gated facts are fitted.
FIT_LABELS: dict[str, frozenset[str]] = {
    "martingale_v1": frozenset({"excess_kurtosis", "abs_return_autocorr"}),
    "calm_calibration_candidate": frozenset(DEFAULT_THRESHOLDS),
}

SHIPPED_TIERS: frozenset[str] = frozenset(
    {
        "calm",
        "hard",
        "extreme",
        "cointegrated_pairs",
        "regime_shift",
        "martingale_v1",
        "calm_calibration_candidate",
    }
)

_FACT_NAMES: tuple[str, ...] = (
    "excess_kurtosis",
    "abs_return_autocorr",
    "zumbach_asymmetry",
    "gain_loss_skew",
    "aggregational_gaussianity",
    "fano_factor",
)


def fit_labels(tier: str) -> dict[str, str]:
    """``fact -> "fitted" | "out_of_fit"`` for a shipped generator ``tier``.

    Raises ``ValueError`` for a name that is not a shipped tier, so a typo cannot read as
    "never fitted".
    """
    if tier not in SHIPPED_TIERS:
        raise ValueError(f"unknown tier {tier!r}; expected one of {sorted(SHIPPED_TIERS)}")
    fitted = FIT_LABELS.get(tier, frozenset())
    return {fact: ("fitted" if fact in fitted else "out_of_fit") for fact in _FACT_NAMES}


def _control_panel(arm: str, r: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    if arm == "gaussian":
        mean = r.mean(axis=0, keepdims=True)
        sd = r.std(axis=0, keepdims=True)
        return mean + sd * rng.standard_normal(r.shape)
    if arm == "flat_volatility":
        return r.mean() + r.std() * rng.standard_normal(r.shape)
    if arm == "shuffled":
        out = r.copy()
        for c in range(out.shape[1]):
            out[:, c] = out[rng.permutation(out.shape[0]), c]
        return out
    raise ValueError(f"unknown control arm {arm!r}")


def _summary(values: list[float]) -> dict[str, float | int]:
    v = np.asarray(values, dtype=np.float64)
    finite = v[np.isfinite(v)]
    if finite.size == 0:
        return {"n": 0, "n_undefined": int(v.size)}
    q05, median, q95 = np.quantile(finite, [0.05, 0.5, 0.95])
    return {
        "n": int(finite.size),
        "n_undefined": int(v.size - finite.size),
        "q05": float(q05),
        "median": float(median),
        "q95": float(q95),
    }


def realism_controls(
    panel,
    *,
    tier: Optional[str] = None,
    replicates: int = DEFAULT_CONTROL_REPLICATES,
    seed: int = DEFAULT_CONTROL_SEED,
    **facts_kwargs,
) -> dict[str, dict]:
    """Score ``panel`` and three known-wrong markets built from it on every stylized fact.

    Returns ``{fact: {"observed": value, "controls": {arm: summary}, "above_control_q95":
    {arm: bool | None}, "fit": label}}``. Each ``summary`` holds the 5th, 50th and 95th
    percentiles over ``replicates`` seeded draws of that control, plus how many draws left
    the fact undefined. ``above_control_q95`` says whether the observed value exceeds the
    control's 95th percentile by more than summation rounding, and is ``None`` when either side is undefined: an
    unanswerable comparison is never read as a pass. ``fit`` is the :func:`fit_labels`
    entry for ``tier``, or ``"not_a_generated_tier"`` when ``tier`` is ``None`` (a real
    tape). Extra keyword args flow through to :func:`stylized_facts`.
    """
    if not isinstance(replicates, int) or replicates < 2:
        raise ValueError("replicates must be an integer >= 2")
    labels = fit_labels(tier) if tier is not None else None
    kind = facts_kwargs.pop("kind", "price")
    r = _as_returns(panel, kind)
    if not np.all(np.isfinite(r)):
        raise ValueError("panel returns must be finite to build controls")
    observed = stylized_facts(r, kind="return", **facts_kwargs)
    rng = np.random.default_rng(seed)
    draws: dict[str, dict[str, list[float]]] = {
        arm: {fact: [] for fact in observed} for arm in CONTROL_ARMS
    }
    for _ in range(replicates):
        for arm in CONTROL_ARMS:
            facts = stylized_facts(_control_panel(arm, r, rng), kind="return", **facts_kwargs)
            for fact, value in facts.items():
                draws[arm][fact].append(value)
    out: dict[str, dict] = {}
    for fact, value in observed.items():
        controls = {arm: _summary(draws[arm][fact]) for arm in CONTROL_ARMS}
        above = {}
        for arm, summary in controls.items():
            if not np.isfinite(value) or summary["n"] == 0:
                above[arm] = None
            else:
                # A tolerance on the order of summation error: a fact the control leaves
                # invariant (kurtosis under a shuffle) must not "beat" it by rounding.
                q95 = summary["q95"]
                above[arm] = bool(value > q95 + 1e-9 * max(1.0, abs(q95)))
        out[fact] = {
            "observed": float(value),
            "controls": controls,
            "above_control_q95": above,
            "fit": labels[fact] if labels is not None else "not_a_generated_tier",
        }
    return out


__all__ = [
    "stylized_facts",
    "certify_realism",
    "realism_controls",
    "fit_labels",
    "RealismReport",
    "DEFAULT_THRESHOLDS",
    "CALM_CALIBRATION_CANDIDATE_KNOBS",
    "CONTROL_ARMS",
    "FIT_LABELS",
]
