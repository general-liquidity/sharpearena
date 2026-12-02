"""The public-versus-sealed gap and the fresh-case check.

`data/suite_contamination_parity.json` holds synthetic inputs and the documents
the SharpeBench CLI (`sharpebench sealed-gap`, `sharpebench fresh-case-check`)
wrote for them. The port must reproduce every field: strings, counts and
verdicts exactly, numbers to 1e-12 (the kernel's `exp` is its own deterministic
routine, Python's is the platform's).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from sharpearena import suite_contamination as sc

PARITY = json.loads(
    (Path(__file__).parent / "data" / "suite_contamination_parity.json").read_text(encoding="utf-8")
)


def assert_same(actual, expected, path="$"):
    if isinstance(expected, dict):
        assert isinstance(actual, dict), path
        assert set(actual) == set(expected), f"{path}: {set(actual) ^ set(expected)}"
        for key in expected:
            assert_same(actual[key], expected[key], f"{path}.{key}")
    elif isinstance(expected, list):
        assert isinstance(actual, list) and len(actual) == len(expected), path
        for i, (a, e) in enumerate(zip(actual, expected)):
            assert_same(a, e, f"{path}[{i}]")
    elif isinstance(expected, float) and not isinstance(expected, bool):
        assert isinstance(actual, (int, float)) and not isinstance(actual, bool), path
        assert math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12), (
            f"{path}: {actual!r} != {expected!r}"
        )
    elif isinstance(expected, int) and not isinstance(expected, bool) and isinstance(actual, float):
        assert actual == expected, path
    else:
        assert actual == expected, f"{path}: {actual!r} != {expected!r}"


def run(command, payload):
    kwargs = dict(
        alpha=payload["alpha"], min_effect=payload["min_effect"], candidate=payload["candidate"]
    )
    if command == "sealed-gap":
        return sc.dev_sealed_gap(payload["versions"], **kwargs)
    return sc.fresh_case_check(payload["cases"], **kwargs)


@pytest.mark.parametrize("row", PARITY["rows"], ids=[r["name"] for r in PARITY["rows"]])
def test_port_reproduces_the_bench_document(row):
    assert_same(run(row["command"], row["input"]), row["expected"])


def test_parity_rows_cover_every_verdict():
    verdicts = {(r["command"], r["expected"]["verdict"]) for r in PARITY["rows"]}
    assert verdicts == {
        ("sealed-gap", "fitting_to_suite"),
        ("sealed-gap", "not_flagged"),
        ("sealed-gap", "no_power"),
        ("fresh-case-check", "old_cases_leaked_or_saturated"),
        ("fresh-case-check", "not_flagged"),
        ("fresh-case-check", "no_power"),
    }
    reasons = {r["expected"]["no_power"]["code"] for r in PARITY["rows"] if r["expected"]["no_power"]}
    assert {"too_few_cases", "below_power_bar", "single_version"} <= reasons


def test_documents_are_not_rank_inputs():
    for row in PARITY["rows"]:
        assert run(row["command"], row["input"])["rank_input"] is False


def test_frozen_special_functions_match_the_kernel_quantile():
    # norm_ppf(0.95) through the kernel's Acklam branch, as every gap document
    # carries it in `critical_z`.
    gap = next(r for r in PARITY["rows"] if r["command"] == "sealed-gap")
    assert sc.norm_ppf(0.95) == pytest.approx(gap["expected"]["critical_z"], abs=1e-15)
    # The kernel's erf is Abramowitz and Stegun 7.1.26, not math.erf: at zero it
    # leaves a residue of 1e-9 that an exact erf would not.
    assert sc.norm_cdf(0.0) == pytest.approx(0.5000000005, abs=1e-12)


def _versions(n, public_shift, sealed_shift):
    def cases(prefix, shift):
        return [
            {"case_id": f"{prefix}{i}", "runs": [0.5 + 0.2 * math.sin(i * 1.7) + shift]}
            for i in range(n)
        ]

    return [
        {"label": "v1", "public": cases("p", 0.0), "sealed": cases("s", 0.0)},
        {"label": "v2", "public": cases("p", public_shift), "sealed": cases("s", sealed_shift)},
    ]


def test_identical_changes_read_zero_variance_not_a_huge_z():
    versions = [
        {"label": "v1", "public": [{"case_id": f"p{i}", "runs": [0.1 * i]} for i in range(40)],
         "sealed": [{"case_id": f"s{i}", "runs": [0.1 * i]} for i in range(40)]},
        {"label": "v2", "public": [{"case_id": f"p{i}", "runs": [0.1 * i + 0.1]} for i in range(40)],
         "sealed": [{"case_id": f"s{i}", "runs": [0.1 * i + 0.1]} for i in range(40)]},
    ]
    doc = sc.dev_sealed_gap(versions, alpha=0.05, min_effect=0.05, candidate="c")
    assert doc["verdict"] == "no_power"
    assert doc["no_power"]["code"] == "zero_variance"


@pytest.mark.parametrize(
    "mutate, code",
    [
        (lambda v: v.clear(), "no_versions"),
        (lambda v: v[0].update(label=""), "empty_version_label"),
        (lambda v: v[1].update(label="v1"), "duplicate_version_label"),
        (lambda v: v[0].update(sealed=[]), "empty_set"),
        (lambda v: v[0]["public"][1].update(case_id="p0"), "duplicate_case"),
        (lambda v: v[0]["sealed"][0].update(case_id="p3"), "case_in_both_sets"),
        (lambda v: v[0]["public"][0].update(runs=[]), "no_runs"),
        (lambda v: v[0]["public"][0].update(runs=[float("nan")]), "non_finite_score"),
        (lambda v: v[0]["public"][0].update(runs=["0.5"]), "non_finite_score"),
        (lambda v: v[0]["public"][0].update(case_id=""), "empty_case_id"),
        (lambda v: v[1]["sealed"][2].update(case_id="s-new"), "case_set_changed"),
        (lambda v: v[1]["public"].pop(), "case_set_changed"),
    ],
)
def test_gap_refusals_are_typed(mutate, code):
    versions = _versions(5, 0.0, 0.0)
    mutate(versions)
    with pytest.raises(sc.SuiteContaminationRefused) as err:
        sc.dev_sealed_gap(versions, alpha=0.05, min_effect=0.05, candidate="c")
    assert err.value.code == code


@pytest.mark.parametrize(
    "alpha, min_effect, code",
    [
        (0.5, 0.05, "invalid_alpha"),
        (0.01, 0.05, "invalid_alpha"),
        (True, 0.05, "invalid_alpha"),
        (0.05, 0.0, "invalid_min_effect"),
        (0.05, float("inf"), "invalid_min_effect"),
        (0.05, -1.0, "invalid_min_effect"),
    ],
)
def test_config_refusals_are_typed(alpha, min_effect, code):
    with pytest.raises(sc.SuiteContaminationRefused) as err:
        sc.dev_sealed_gap(_versions(5, 0, 0), alpha=alpha, min_effect=min_effect, candidate="c")
    assert err.value.code == code


def _fresh(n_old=3, n_new=3):
    return [
        {"case_id": f"o{i}", "family": "f", "cohort": "old", "runs": [0.5]} for i in range(n_old)
    ] + [{"case_id": f"n{i}", "family": "f", "cohort": "fresh", "runs": [0.4]} for i in range(n_new)]


@pytest.mark.parametrize(
    "cases, code",
    [
        (_fresh(3, 0), "missing_cohort"),
        (_fresh(0, 3), "missing_cohort"),
        ([], "missing_cohort"),
        (_fresh()[:1] + [dict(_fresh()[0])], "duplicate_case"),
        ([dict(_fresh()[0], family="")], "empty_family"),
        ([dict(_fresh()[0], cohort="ancient")], "invalid_input"),
        ([dict(_fresh()[0], runs=[float("inf")])], "non_finite_score"),
    ],
)
def test_fresh_case_refusals_are_typed(cases, code):
    with pytest.raises(sc.SuiteContaminationRefused) as err:
        sc.fresh_case_check(cases, alpha=0.05, min_effect=0.05, candidate="c")
    assert err.value.code == code


def test_eval_set_gap_on_the_eight_slot_sets_reads_no_power():
    # The public set has eight slots, below the 30-case floor, so the gap over
    # it alone has no power whatever the scores.
    public = {f"held_out_{i:02d}": {"mean_return": 0.001 * i} for i in range(8)}
    sealed = {f"held_out_{i:02d}": {"mean_return": 0.0005 * i} for i in range(8)}
    later = {name: {"mean_return": row["mean_return"] + 0.01} for name, row in public.items()}
    doc = sc.eval_set_gap(
        [("v1", public, sealed), ("v2", later, sealed)],
        alpha=0.05,
        min_effect=0.001,
        candidate="c",
    )
    assert doc["versions"][0]["public"]["cases"] == 8
    assert doc["verdict"] == "no_power"
    assert doc["no_power"] == {"code": "too_few_cases", "detail": {"cases": 8}}


def test_eval_set_cases_refuse_a_withheld_kernel_score():
    result = {"held_out_00": {"deflated_sharpe": "unavailable_scoring_kernel_error: x"}}
    with pytest.raises(sc.SuiteContaminationRefused) as err:
        sc.eval_set_cases(result, prefix="sealed", field="deflated_sharpe")
    assert err.value.code == "non_finite_score"


def test_eval_set_cases_keep_public_and_sealed_slots_apart():
    row = {"held_out_00": {"mean_return": 0.1}}
    public = sc.eval_set_cases(row, prefix="public")
    sealed = sc.eval_set_cases(row, prefix="sealed")
    assert public[0]["case_id"] != sealed[0]["case_id"]
