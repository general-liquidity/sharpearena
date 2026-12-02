"""Public-versus-sealed gap and fresh-case check for SharpeArena scores.

A port of SharpeBench's ``sharpebench_stats::suite_contamination`` (the
``sharpebench sealed-gap`` and ``sharpebench fresh-case-check`` commands). The
Bench crate SharpeArena pins (0.29.0) predates that module, so the arithmetic is
repeated here operation for operation, including the kernel's frozen ``erf``
and ``norm_ppf`` polynomials, and ``tests/test_suite_contamination.py`` checks
the documents against ones the Bench command wrote for the same inputs.

Both checks are report-only. Each document says ``rank_input: False``; nothing
here reaches a score, a rank, a gate or the board.

The case is the cluster: a case scored over several runs enters as the mean of
its runs. In SharpeArena a case is a named eval slot (:data:`EVAL_SEEDS` for the
public set, :func:`sealed_eval_seeds` under a salt for the sealed set) or a
window.

Gap. For each version of a candidate the public and sealed means sit side by
side with the gap and its interval at level ``1 - 2 alpha``. The verdict compares
the first version with the latest on paired per-case changes:
``fitting_to_suite`` needs the mean public change above zero and above the mean
sealed change, each by a one-sided z test at ``alpha`` (an intersection-union
test, size at most ``alpha``).

Fresh cases. Older minus fresh case means, within family when a family has two
cases of each age (weights ``n_old n_fresh / (n_old + n_fresh)`` normalised to
one), pooled otherwise. A drop above zero by a one-sided z test at ``alpha``
reads ``old_cases_leaked_or_saturated``.

Fewer than :data:`MIN_CASES_PER_SET` case means on the smaller side, a standard
error at rounding level, a single version, or power below :data:`POWER_BAR` at
the declared smallest effect read ``no_power`` with a typed reason, never
``not_flagged``. The public eval set has eight slots, so a gap over it alone
reads ``no_power`` (``too_few_cases``) by construction: a verdict needs a larger
case set, not a different threshold.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Optional, Sequence

GAP_INPUT_SCHEMA = "sharpebench.sealed-gap-input.v1"
GAP_SCHEMA = "sharpebench.sealed-gap.v1"
FRESH_INPUT_SCHEMA = "sharpebench.fresh-case-input.v1"
FRESH_SCHEMA = "sharpebench.fresh-case-check.v1"

MIN_CASES_PER_SET = 30
POWER_BAR = 0.80
ZERO_SE_TOLERANCE = 1e-12
ALPHA_MIN = 0.02425
ALPHA_MAX = 0.2

GAP_TEST = (
    "intersection-union of two one-sided z tests on paired per-case changes from the "
    "first version to the latest: public change > 0 and public change > sealed change"
)
FRESH_TEST = (
    "one-sided z test that older cases score above fresh cases, within family when a "
    "family has two cases of each age"
)


class SuiteContaminationRefused(ValueError):
    """A refused input, with the typed code SharpeBench uses."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


# The kernel's frozen special functions (sharpebench-stats `stats.rs`).
_A = (
    -3.969683028665376e01,
    2.209460984245205e02,
    -2.759285104469687e02,
    1.38357751867269e02,
    -3.066479806614716e01,
    2.506628277459239e00,
)
_B = (
    -5.447609879822406e01,
    1.615858368580409e02,
    -1.556989798598866e02,
    6.680131188771972e01,
    -1.328068155288572e01,
)
_C = (
    -7.784894002430293e-03,
    -3.223964580411365e-01,
    -2.400758277161838e00,
    -2.549732539343734e00,
    4.374664141464968e00,
    2.938163982698783e00,
)
_D = (
    7.784695709041462e-03,
    3.224671290700398e-01,
    2.445134137142996e00,
    3.754408661907416e00,
)
_P_LOW = 0.02425


def _erf(x: float) -> float:
    sign = -1.0 if x < 0.0 else 1.0
    x = abs(x)
    t = 1.0 / (1.0 + 0.3275911 * x)
    y = 1.0 - (
        ((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
        + 0.254829592
    ) * t * math.exp(-x * x)
    return sign * y


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + _erf(x / math.sqrt(2.0)))


def norm_ppf(p: float) -> float:
    if p <= 0.0:
        return -math.inf
    if p >= 1.0:
        return math.inf
    a, b, c, d = _A, _B, _C, _D
    if p < _P_LOW:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if p <= 1.0 - _P_LOW:
        q = p - 0.5
        r = q * q
        return (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5])
            * q
            / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        )
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
        (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
    )


def _sum(xs: Sequence[float]) -> float:
    # Left to right, like the Rust fold; the built-in `sum` compensates on
    # newer CPython and would not match.
    total = 0.0
    for x in xs:
        total += x
    return total


def _mean(xs: Sequence[float]) -> float:
    return _sum(xs) / len(xs) if xs else 0.0


def _variance(xs: Sequence[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    m = _mean(xs)
    return _sum([(x - m) * (x - m) for x in xs]) / (n - 1.0)


def _summary(xs: Sequence[float]) -> dict:
    n = len(xs)
    return {
        "cases": n,
        "mean": _mean(xs),
        "standard_error": math.sqrt(_variance(xs) / n) if n >= 2 else None,
    }


def _combine(a: Optional[float], b: Optional[float]) -> Optional[float]:
    if a is None or b is None:
        return None
    return math.sqrt(a * a + b * b)


def _estimate(value: float, se: Optional[float], z: float) -> dict:
    return {
        "value": value,
        "standard_error": se,
        "interval": None if se is None else {"low": value - z * se, "high": value + z * se},
    }


def _usable(se: Optional[float], scale: float) -> Optional[float]:
    return se if se is not None and se > ZERO_SE_TOLERANCE * (1.0 + scale) else None


def _max_abs(xs: Sequence[float]) -> float:
    out = 0.0
    for x in xs:
        out = max(out, abs(x))
    return out


def _power(effect: float, se: float, z: float) -> float:
    return norm_cdf(effect / se - z)


def _config(alpha: Any, min_effect: Any) -> tuple[float, float, float]:
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not (
        ALPHA_MIN <= alpha <= ALPHA_MAX
    ):
        raise SuiteContaminationRefused(
            "invalid_alpha", "alpha must be a one-sided level in [0.02425, 0.2]"
        )
    if (
        isinstance(min_effect, bool)
        or not isinstance(min_effect, (int, float))
        or not math.isfinite(min_effect)
        or min_effect <= 0.0
    ):
        raise SuiteContaminationRefused(
            "invalid_min_effect",
            "the smallest effect of interest must be finite and above zero",
        )
    alpha = float(alpha)
    return alpha, float(min_effect), norm_ppf(1.0 - alpha)


def _case_mean(case_id: Any, runs: Any) -> float:
    if not isinstance(case_id, str) or not case_id:
        raise SuiteContaminationRefused("empty_case_id", "a case id is empty")
    if not isinstance(runs, (list, tuple)) or not runs:
        raise SuiteContaminationRefused("no_runs", f"case {case_id!r} has no run")
    for x in runs:
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
            raise SuiteContaminationRefused(
                "non_finite_score", f"case {case_id!r} has a score that is not finite"
            )
    value = _mean([float(x) for x in runs])
    if not math.isfinite(value):
        raise SuiteContaminationRefused(
            "non_finite_score", f"case {case_id!r} has a score that is not finite"
        )
    return value


def _set_means(cases: Sequence[Mapping[str, Any]]) -> list[tuple[str, float]]:
    seen: set[str] = set()
    out = []
    for case in cases:
        value = _case_mean(case.get("case_id"), case.get("runs"))
        case_id = case["case_id"]
        if case_id in seen:
            raise SuiteContaminationRefused("duplicate_case", f"case {case_id!r} appears twice")
        seen.add(case_id)
        out.append((case_id, value))
    return out


def _paired_changes(
    set_name: str, first: list[tuple[str, float]], last: list[tuple[str, float]]
) -> list[float]:
    latest = dict(last)
    earliest = {case_id for case_id, _ in first}
    for case_id, _ in last:
        if case_id not in earliest:
            raise SuiteContaminationRefused(
                "case_set_changed",
                f"{set_name} case {case_id!r} is not scored in both the first and the latest version",
            )
    out = []
    for case_id, before in first:
        if case_id not in latest:
            raise SuiteContaminationRefused(
                "case_set_changed",
                f"{set_name} case {case_id!r} is not scored in both the first and the latest version",
            )
        out.append(latest[case_id] - before)
    return out


def _no_power(code: str, detail: Optional[dict] = None) -> dict:
    return {"code": code, "detail": detail or {}}


def dev_sealed_gap(
    versions: Sequence[Mapping[str, Any]],
    *,
    alpha: float,
    min_effect: float,
    candidate: str,
) -> dict:
    """The gap document for ``versions`` in submission order.

    Each version is ``{"label", "public": [cases], "sealed": [cases]}`` and each
    case ``{"case_id", "runs": [scores]}``. Raises :class:`SuiteContaminationRefused`
    on a refused input.
    """
    alpha, min_effect, z = _config(alpha, min_effect)
    if not versions:
        raise SuiteContaminationRefused("no_versions", "at least one version is required")
    labels: set[str] = set()
    rows = []
    means = []
    for index, version in enumerate(versions):
        label = version.get("label")
        if not isinstance(label, str) or not label:
            raise SuiteContaminationRefused(
                "empty_version_label", f"version {index} has an empty label"
            )
        if label in labels:
            raise SuiteContaminationRefused(
                "duplicate_version_label", f"version label {label!r} appears twice"
            )
        labels.add(label)
        for set_name in ("public", "sealed"):
            if not version.get(set_name):
                raise SuiteContaminationRefused(
                    "empty_set", f"version {label!r} has no {set_name} case"
                )
        public = _set_means(version["public"])
        sealed = _set_means(version["sealed"])
        public_ids = {case_id for case_id, _ in public}
        for case_id, _ in sealed:
            if case_id in public_ids:
                raise SuiteContaminationRefused(
                    "case_in_both_sets",
                    f"case {case_id!r} is both public and sealed in version {label!r}",
                )
        ps = _summary([v for _, v in public])
        ss = _summary([v for _, v in sealed])
        rows.append(
            {
                "label": label,
                "public": ps,
                "sealed": ss,
                "gap": _estimate(
                    ps["mean"] - ss["mean"],
                    _combine(ps["standard_error"], ss["standard_error"]),
                    z,
                ),
            }
        )
        means.append((public, sealed))

    trend = None
    verdict = "no_power"
    reason: Optional[dict] = _no_power("single_version")
    if len(versions) >= 2:
        public_changes = _paired_changes("public", means[0][0], means[-1][0])
        sealed_changes = _paired_changes("sealed", means[0][1], means[-1][1])
        pub = _summary(public_changes)
        seal = _summary(sealed_changes)
        divergence = pub["mean"] - seal["mean"]
        divergence_se = _combine(pub["standard_error"], seal["standard_error"])
        public_scale = _max_abs(public_changes)
        scale = max(public_scale, _max_abs(sealed_changes))
        public_se = _usable(pub["standard_error"], public_scale)
        divergence_usable = _usable(divergence_se, scale)
        public_z = None if public_se is None else pub["mean"] / public_se
        divergence_z = None if divergence_usable is None else divergence / divergence_usable
        bound = None
        if public_se is not None and divergence_usable is not None:
            bound = max(
                0.0,
                _power(min_effect, public_se, z) + _power(min_effect, divergence_usable, z) - 1.0,
            )
        smaller = min(len(public_changes), len(sealed_changes))
        if smaller < MIN_CASES_PER_SET:
            reason = _no_power("too_few_cases", {"cases": smaller})
        elif public_z is None or divergence_z is None or bound is None:
            reason = _no_power("zero_variance")
        elif public_z > z and divergence_z > z:
            verdict, reason = "fitting_to_suite", None
        elif bound >= POWER_BAR:
            verdict, reason = "not_flagged", None
        else:
            reason = _no_power("below_power_bar", {"power": bound})
        trend = {
            "from": versions[0]["label"],
            "to": versions[-1]["label"],
            "public_cases": len(public_changes),
            "sealed_cases": len(sealed_changes),
            "public_change": _estimate(pub["mean"], pub["standard_error"], z),
            "sealed_change": _estimate(seal["mean"], seal["standard_error"], z),
            "divergence": _estimate(divergence, divergence_se, z),
            "public_change_z": public_z,
            "divergence_z": divergence_z,
            "power_lower_bound": bound,
        }

    return {
        "schema_version": GAP_SCHEMA,
        "rank_input": False,
        "status": "reported",
        "candidate": candidate,
        "test": GAP_TEST,
        "alpha": alpha,
        "interval_level": 1.0 - 2.0 * alpha,
        "critical_z": z,
        "min_effect": min_effect,
        "min_cases_per_set": MIN_CASES_PER_SET,
        "power_bar": POWER_BAR,
        "versions": rows,
        "trend": trend,
        "verdict": verdict,
        "no_power": reason,
    }


def fresh_case_check(
    cases: Sequence[Mapping[str, Any]],
    *,
    alpha: float,
    min_effect: float,
    candidate: str,
) -> dict:
    """The fresh-case document. Each case is
    ``{"case_id", "family", "cohort": "old" | "fresh", "runs": [scores]}``."""
    alpha, min_effect, z = _config(alpha, min_effect)
    seen: set[str] = set()
    by_family: dict[str, tuple[list[float], list[float]]] = {}
    for case in cases:
        value = _case_mean(case.get("case_id"), case.get("runs"))
        case_id = case["case_id"]
        family = case.get("family")
        if not isinstance(family, str) or not family:
            raise SuiteContaminationRefused("empty_family", f"case {case_id!r} names no family")
        cohort = case.get("cohort")
        if cohort not in ("old", "fresh"):
            raise SuiteContaminationRefused(
                "invalid_input", f"case {case_id!r} has cohort {cohort!r}, not old or fresh"
            )
        if case_id in seen:
            raise SuiteContaminationRefused("duplicate_case", f"case {case_id!r} appears twice")
        seen.add(case_id)
        old, fresh = by_family.setdefault(family, ([], []))
        (old if cohort == "old" else fresh).append(value)
    # Families in byte order, like the Rust BTreeMap over UTF-8 strings.
    ordered = sorted(by_family.items(), key=lambda kv: kv[0].encode("utf-8"))
    for name, index in (("old", 0), ("fresh", 1)):
        if not any(pair[index] for _, pair in ordered):
            raise SuiteContaminationRefused("missing_cohort", f"no {name} case was supplied")

    eligible = [(f, o, n) for f, (o, n) in ordered if len(o) >= 2 and len(n) >= 2]
    families = []
    excluded: list[str] = []
    if not eligible:
        method = "pooled"
        used_old = [x for _, (o, _) in ordered for x in o]
        used_fresh = [x for _, (_, n) in ordered for x in n]
        os_, fs = _summary(used_old), _summary(used_fresh)
        drop = os_["mean"] - fs["mean"]
        drop_se = _combine(os_["standard_error"], fs["standard_error"])
    else:
        method = "stratified_by_family"
        harmonic = [len(o) * len(n) / (len(o) + len(n)) for _, o, n in eligible]
        total = _sum(harmonic)
        drop = 0.0
        var = 0.0
        used_old, used_fresh = [], []
        for (family, old, fresh), h in zip(eligible, harmonic):
            weight = h / total
            os_, fs = _summary(old), _summary(fresh)
            drop += weight * (os_["mean"] - fs["mean"])
            se = _combine(os_["standard_error"], fs["standard_error"])
            var += weight * weight * (se * se)
            used_old.extend(old)
            used_fresh.extend(fresh)
            families.append({"family": family, "old": os_, "fresh": fs, "weight": weight})
        used = {f for f, _, _ in eligible}
        excluded = [f for f, _ in ordered if f not in used]
        drop_se = math.sqrt(var)

    usable = _usable(drop_se, max(_max_abs(used_old), _max_abs(used_fresh)))
    drop_z = None if usable is None else drop / usable
    power = None if usable is None else _power(min_effect, usable, z)
    smaller = min(len(used_old), len(used_fresh))
    verdict = "no_power"
    reason: Optional[dict]
    if smaller < MIN_CASES_PER_SET:
        reason = _no_power("too_few_cases", {"cases": smaller})
    elif drop_z is None or power is None:
        reason = _no_power("zero_variance")
    elif drop_z > z:
        verdict, reason = "old_cases_leaked_or_saturated", None
    elif power >= POWER_BAR:
        verdict, reason = "not_flagged", None
    else:
        reason = _no_power("below_power_bar", {"power": power})

    return {
        "schema_version": FRESH_SCHEMA,
        "rank_input": False,
        "status": "reported",
        "candidate": candidate,
        "test": FRESH_TEST,
        "alpha": alpha,
        "interval_level": 1.0 - 2.0 * alpha,
        "critical_z": z,
        "min_effect": min_effect,
        "min_cases_per_set": MIN_CASES_PER_SET,
        "power_bar": POWER_BAR,
        "method": method,
        "families": families,
        "excluded_families": excluded,
        "old_cases_used": len(used_old),
        "fresh_cases_used": len(used_fresh),
        "cases_excluded": len(cases) - len(used_old) - len(used_fresh),
        "old_mean": _mean(used_old),
        "fresh_mean": _mean(used_fresh),
        "drop": _estimate(drop, drop_se, z),
        "drop_z": drop_z,
        "power": power,
        "verdict": verdict,
        "no_power": reason,
    }


def eval_set_cases(
    result: Mapping[str, Mapping[str, Any]], *, prefix: str, field: str = "mean_return"
) -> list[dict]:
    """Cases from one :func:`sharpearena.eval_seeds.evaluate_eval_set` result.

    ``prefix`` keeps public and sealed slots apart (both sets reuse the slot
    names). A slot whose ``field`` is not a finite number, such as the
    ``unavailable_scoring_kernel_error`` reason a withheld deflated Sharpe
    carries, is refused as ``non_finite_score``, never read as zero.
    """
    out = []
    for name, row in result.items():
        value = row.get(field)
        case_id = f"{prefix}:{name}"
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise SuiteContaminationRefused(
                "non_finite_score", f"case {case_id!r} has a score that is not finite"
            )
        out.append({"case_id": case_id, "runs": [float(value)]})
    return out


def eval_set_gap(
    versions: Sequence[tuple[str, Mapping[str, Mapping[str, Any]], Mapping[str, Mapping[str, Any]]]],
    *,
    alpha: float,
    min_effect: float,
    candidate: str,
    field: str = "mean_return",
) -> dict:
    """The gap over a candidate's versions, each given as ``(label, public, sealed)``
    results of :func:`evaluate_eval_set` (``sealed`` run with the salt)."""
    return dev_sealed_gap(
        [
            {
                "label": label,
                "public": eval_set_cases(public, prefix="public", field=field),
                "sealed": eval_set_cases(sealed, prefix="sealed", field=field),
            }
            for label, public, sealed in versions
        ],
        alpha=alpha,
        min_effect=min_effect,
        candidate=candidate,
    )
