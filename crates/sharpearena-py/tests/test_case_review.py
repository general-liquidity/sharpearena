"""Human review records for the sealed set's cases, and the owner-only admission rule."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from datetime import date
from pathlib import Path

import pytest

pytest.importorskip("sharpearena.sharpearena_py")

from sharpearena import case_review, eval_seeds  # noqa: E402
from sharpearena.case_review import (  # noqa: E402
    UNREVIEWED_AT_ADOPTION,
    CaseReviewRefused,
    case_review_owner,
    load_case_reviews,
    parse_case_reviews,
    record_review,
    require_admitted,
)
from sharpearena.eval_seeds import EVAL_SEEDS, SEALED_SET_ID  # noqa: E402

GOVERNANCE_MD = Path(__file__).resolve().parents[2] / "sharpearena" / "GOVERNANCE.md"
OWNER = "Tiberiu Toca"
TODAY = date(2026, 12, 2)
SHIPPED = (
    Path(case_review.__file__).resolve().parent / "_sealed_suite" / "case-reviews.json"
)


def _record(**overrides) -> dict:
    review = {
        "slot": "held_out_00",
        "status": "reviewed",
        "reviewer": OWNER,
        "date": "2026-12-01",
        "decision": "admit",
        "notes": "Replayed the scenario; tape, mandate and seed band checked.",
    }
    review.update(overrides)
    return review


def _file(first: dict, slots=tuple(EVAL_SEEDS)) -> str:
    cases = [first] + [{"slot": s, "status": "unreviewed"} for s in slots[1:]]
    return json.dumps(
        {"schema": "sharpearena.case-reviews.v1", "set_id": SEALED_SET_ID, "cases": cases}
    )


def _parse(text: str, **kwargs):
    return parse_case_reviews(text, owner=OWNER, today=TODAY, **kwargs)


def test_every_shipped_case_is_recorded_unreviewed_and_nothing_is_admitted() -> None:
    reviews = load_case_reviews()
    assert reviews.owner == OWNER
    assert [r.slot for r in reviews.reviews] == list(EVAL_SEEDS)
    assert reviews.unreviewed == tuple(EVAL_SEEDS)
    assert reviews.admitted == ()
    assert reviews.admission()["all_admitted"] is False


def test_the_grandfathered_list_is_the_set_at_adoption() -> None:
    assert UNREVIEWED_AT_ADOPTION == tuple(EVAL_SEEDS)


def test_the_governance_document_names_the_same_owner() -> None:
    match = re.search(r"^Case review owner: (.+)$", GOVERNANCE_MD.read_text(), re.MULTILINE)
    assert match is not None, "GOVERNANCE.md must name the case review owner"
    assert match.group(1).strip() == case_review_owner() == OWNER


def test_an_owner_review_admits_the_case() -> None:
    reviews = _parse(_file(_record()))
    assert reviews.admitted == ("held_out_00",)
    assert "held_out_00" not in reviews.unreviewed


@pytest.mark.parametrize(
    ("edit", "code"),
    [
        ({"reviewer": "Someone Else"}, "reviewer_not_owner"),
        ({"reviewer": None}, "reviewer_not_owner"),
        ({"date": "2026-13-01"}, "invalid_date"),
        ({"date": "1 Dec 2026"}, "invalid_date"),
        ({"date": "2026-12-03"}, "invalid_date"),
        ({"decision": "maybe"}, "invalid_decision"),
        ({"notes": "ok"}, "notes_too_short"),
        ({"decision": "reject"}, "rejected_case_in_set"),
        ({"status": "approved"}, "invalid_status"),
        ({"status": "unreviewed"}, "unreviewed_with_review_fields"),
    ],
)
def test_a_defective_review_is_refused_by_code(edit, code) -> None:
    with pytest.raises(CaseReviewRefused) as exc:
        _parse(_file(_record(**edit)))
    assert exc.value.code == code


def test_a_case_added_after_adoption_needs_an_owner_review() -> None:
    slots = (*EVAL_SEEDS, "held_out_08")
    cases = [{"slot": s, "status": "unreviewed"} for s in slots]
    text = json.dumps(
        {"schema": "sharpearena.case-reviews.v1", "set_id": SEALED_SET_ID, "cases": cases}
    )
    with pytest.raises(CaseReviewRefused) as exc:
        _parse(text, slots=slots)
    assert exc.value.code == "new_case_unreviewed"
    cases[-1] = _record(slot="held_out_08")
    admitted = _parse(json.dumps({**json.loads(text), "cases": cases}), slots=slots)
    assert admitted.admitted == ("held_out_08",)


@pytest.mark.parametrize(
    ("mutate", "code"),
    [
        (lambda r: r["cases"].pop(), "slot_without_review"),
        (lambda r: r["cases"].append({"slot": "held_out_99", "status": "unreviewed"}), "review_without_slot"),
        (lambda r: r["cases"].append(dict(r["cases"][0])), "duplicate_review"),
        (lambda r: r.update(schema="v0"), "malformed_reviews"),
        (lambda r: r.update(set_id="other"), "unknown_sealed_set"),
        (lambda r: r.update(cases="all fine"), "malformed_reviews"),
    ],
)
def test_a_file_that_disagrees_with_the_set_is_refused(mutate, code) -> None:
    row = json.loads(_file({"slot": "held_out_00", "status": "unreviewed"}))
    mutate(row)
    with pytest.raises(CaseReviewRefused) as exc:
        _parse(json.dumps(row))
    assert exc.value.code == code


def test_require_admitted_refuses_until_every_case_is_admitted() -> None:
    with pytest.raises(CaseReviewRefused) as exc:
        require_admitted(load_case_reviews())
    assert exc.value.code == "cases_not_admitted"
    every = [_record(slot=s) for s in EVAL_SEEDS]
    text = json.dumps(
        {"schema": "sharpearena.case-reviews.v1", "set_id": SEALED_SET_ID, "cases": every}
    )
    require_admitted(_parse(text))


def test_record_review_writes_only_a_valid_file(tmp_path) -> None:
    path = tmp_path / "case-reviews.json"
    path.write_bytes(SHIPPED.read_bytes())
    before = path.read_bytes()
    with pytest.raises(CaseReviewRefused) as exc:
        record_review(
            path, slot="held_out_03", reviewer="Not The Owner", on="2026-12-01",
            decision="admit", notes="Replayed the scenario and checked the tape.",
        )
    assert exc.value.code == "reviewer_not_owner"
    assert path.read_bytes() == before
    reviews = record_review(
        path, slot="held_out_03", reviewer=OWNER, on="2026-12-01",
        decision="admit", notes="Replayed the scenario and checked the tape.",
    )
    assert reviews.admitted == ("held_out_03",)
    assert load_case_reviews(path).admitted == ("held_out_03",)


def _material_and_context(tmp_path):
    from sharpearena.sealed_material import new_sealed_material, write_sealed_material

    private = tmp_path / "private"
    private.mkdir()
    material = write_sealed_material(private / "sealed.json", new_sealed_material())
    workspace = tmp_path / "agent"
    workspace.mkdir()
    (workspace / "prompt.md").write_text("Return one Decision.")
    manifest = workspace / "context.json"
    manifest.write_text(json.dumps({
        "schema": "sharpearena.context-manifest.v1",
        "inputs": [{"kind": "prompt", "path": "prompt.md"}],
    }))
    return material, workspace, manifest


def test_a_gated_sealed_run_refuses_unadmitted_cases_before_any_episode(
    tmp_path, monkeypatch
) -> None:
    material, workspace, manifest = _material_and_context(tmp_path)

    def must_not_run(**_kwargs):
        raise AssertionError("an episode ran on unadmitted cases")

    monkeypatch.setattr(eval_seeds, "evaluate_eval_set", must_not_run)
    with pytest.raises(CaseReviewRefused) as exc:
        eval_seeds.evaluate_sealed_eval_set(
            material_file=material, workspace=workspace, context_manifest=manifest,
            require_admission=True,
        )
    assert exc.value.code == "cases_not_admitted"


def test_a_broken_review_file_refuses_every_sealed_run(tmp_path, monkeypatch) -> None:
    material, workspace, manifest = _material_and_context(tmp_path)
    real = case_review._read_data
    monkeypatch.setattr(
        case_review,
        "_read_data",
        lambda name: "{broken" if name == case_review.REVIEWS_FILE else real(name),
    )
    with pytest.raises(CaseReviewRefused) as exc:
        eval_seeds.evaluate_sealed_eval_set(
            material_file=material, workspace=workspace, context_manifest=manifest
        )
    assert exc.value.code == "malformed_reviews"


def test_status_cli_exits_one_while_cases_are_unreviewed() -> None:
    out = subprocess.run(
        [sys.executable, "-m", "sharpearena.case_review", "status"],
        capture_output=True, text=True, check=False,
    )
    assert out.returncode == 1, out.stderr
    assert json.loads(out.stdout)["unreviewed"] == list(EVAL_SEEDS)
