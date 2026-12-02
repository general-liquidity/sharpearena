"""Human review records for the cases of the sealed eval set, and the admission rule.

Every slot of the sealed set (:data:`sharpearena.eval_seeds.EVAL_SEEDS`, seeded from the
private salt) has one record in ``_sealed_suite/case-reviews.json``, shipped with the package.
A record is either ``unreviewed`` or a review: who reviewed the case, on what date, the
decision (``admit`` or ``reject``) and notes. The owner who may admit a case is named once,
in ``_sealed_suite/governance.json``, and the same name appears in
``crates/sharpearena/GOVERNANCE.md``; a test keeps the two in step.

The admission rule: a case is admitted only by a review whose reviewer is that owner and
whose decision is ``admit``. The eight slots the set had when this rule arrived are recorded
``unreviewed`` (:data:`UNREVIEWED_AT_ADOPTION`); nobody reviewed them, and the record says
so rather than inventing a review. Any slot added later must arrive with an owner review,
and :func:`parse_case_reviews` refuses a set whose slots and records disagree.

What a record proves. It is a declared, attributable entry in a reviewed repository, like
the operator decision in :mod:`sharpearena.trace_promotion`. It is not a signature and does
not authenticate a person; the repository's own review and history are what make it
trustworthy.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from datetime import date
from importlib import resources
from pathlib import Path
from typing import Optional, Sequence

CASE_REVIEWS_SCHEMA = "sharpearena.case-reviews.v1"
GOVERNANCE_SCHEMA = "sharpearena.sealed-suite-governance.v1"

_DATA = "_sealed_suite"
REVIEWS_FILE = "case-reviews.json"
GOVERNANCE_FILE = "governance.json"

#: The slots the sealed set held when the review rule arrived. They were written by code
#: (seeded scenario generation), never reviewed by a person, and are recorded as such.
UNREVIEWED_AT_ADOPTION = (
    "held_out_00",
    "held_out_01",
    "held_out_02",
    "held_out_03",
    "held_out_04",
    "held_out_05",
    "held_out_06",
    "held_out_07",
)

_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
MIN_NOTES_CHARS = 20


class CaseReviewRefused(ValueError):
    """A refused review file or admission, with a stable ``code``."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code


@dataclass(frozen=True)
class CaseReview:
    """One case's record. ``status`` is ``unreviewed`` or ``reviewed``."""

    slot: str
    status: str
    reviewer: Optional[str] = None
    date: Optional[str] = None
    decision: Optional[str] = None
    notes: Optional[str] = None

    @property
    def admitted(self) -> bool:
        return self.status == "reviewed" and self.decision == "admit"

    def as_record(self) -> dict:
        if self.status == "unreviewed":
            return {"slot": self.slot, "status": "unreviewed"}
        return {
            "slot": self.slot,
            "status": "reviewed",
            "reviewer": self.reviewer,
            "date": self.date,
            "decision": self.decision,
            "notes": self.notes,
        }


def _refuse(code: str, message: str) -> None:
    raise CaseReviewRefused(code, message)


def _read_data(name: str) -> str:
    return resources.files("sharpearena").joinpath(_DATA, name).read_text(encoding="utf-8")


def case_review_owner(text: Optional[str] = None) -> str:
    """The one person who may admit a case, from the governance record."""
    try:
        row = json.loads(_read_data(GOVERNANCE_FILE) if text is None else text)
    except json.JSONDecodeError as exc:
        raise CaseReviewRefused("malformed_governance", exc.msg) from exc
    if not isinstance(row, dict) or row.get("schema") != GOVERNANCE_SCHEMA:
        _refuse("malformed_governance", f"expected schema {GOVERNANCE_SCHEMA!r}")
    owner = row.get("case_review_owner")
    if not isinstance(owner, str) or not owner.strip():
        _refuse("malformed_governance", "the governance record names no case-review owner")
    return owner


def _check_review(entry: dict, owner: str, today: date) -> CaseReview:
    slot = entry.get("slot")
    status = entry.get("status")
    fields = ("reviewer", "date", "decision", "notes")
    if status == "unreviewed":
        if any(k in entry for k in fields):
            _refuse(
                "unreviewed_with_review_fields",
                f"{slot}: an unreviewed record carries no reviewer, date, decision or notes",
            )
        if slot not in UNREVIEWED_AT_ADOPTION:
            _refuse(
                "new_case_unreviewed",
                f"{slot} joined the sealed set after the review rule; it needs an owner "
                "review before it is admitted",
            )
        return CaseReview(slot, "unreviewed")
    if status != "reviewed":
        _refuse("invalid_status", f"{slot}: status {status!r} is not unreviewed or reviewed")
    reviewer, when, decision, notes = (entry.get(k) for k in fields)
    if reviewer != owner:
        _refuse(
            "reviewer_not_owner",
            f"{slot}: reviewer {reviewer!r} is not the case-review owner {owner!r}",
        )
    if not isinstance(when, str) or not _DATE.match(when):
        _refuse("invalid_date", f"{slot}: date {when!r} is not YYYY-MM-DD")
    try:
        on = date.fromisoformat(when)
    except ValueError:
        _refuse("invalid_date", f"{slot}: date {when!r} is not a calendar date")
    if on > today:
        _refuse("invalid_date", f"{slot}: date {when} is in the future")
    if decision not in ("admit", "reject"):
        _refuse("invalid_decision", f"{slot}: decision {decision!r} is not admit or reject")
    if not isinstance(notes, str) or len(notes.strip()) < MIN_NOTES_CHARS:
        _refuse(
            "notes_too_short",
            f"{slot}: notes must say what was checked, at least {MIN_NOTES_CHARS} characters",
        )
    if decision == "reject":
        _refuse(
            "rejected_case_in_set",
            f"{slot} was rejected on review; remove it from the sealed set",
        )
    return CaseReview(slot, "reviewed", reviewer, when, decision, notes)


@dataclass(frozen=True)
class CaseReviews:
    """Every sealed slot's record, in slot order, and the owner who may admit."""

    owner: str
    reviews: tuple[CaseReview, ...]

    @property
    def admitted(self) -> tuple[str, ...]:
        return tuple(r.slot for r in self.reviews if r.admitted)

    @property
    def unreviewed(self) -> tuple[str, ...]:
        return tuple(r.slot for r in self.reviews if r.status == "unreviewed")

    def admission(self) -> dict:
        """What a sealed result records about its cases."""
        return {
            "owner": self.owner,
            "admitted": list(self.admitted),
            "unreviewed": list(self.unreviewed),
            "all_admitted": not self.unreviewed,
        }


def parse_case_reviews(
    text: str,
    *,
    slots: Optional[Sequence[str]] = None,
    owner: Optional[str] = None,
    today: Optional[date] = None,
) -> CaseReviews:
    """Check a review file against the sealed set's slots and the governance owner."""
    from .eval_seeds import EVAL_SEEDS, SEALED_SET_ID

    owner = case_review_owner() if owner is None else owner
    expected = list(EVAL_SEEDS) if slots is None else list(slots)
    try:
        row = json.loads(text)
    except json.JSONDecodeError as exc:
        raise CaseReviewRefused("malformed_reviews", exc.msg) from exc
    if not isinstance(row, dict) or row.get("schema") != CASE_REVIEWS_SCHEMA:
        _refuse("malformed_reviews", f"expected schema {CASE_REVIEWS_SCHEMA!r}")
    if row.get("set_id") != SEALED_SET_ID:
        _refuse("unknown_sealed_set", f"set {row.get('set_id')!r} is not {SEALED_SET_ID!r}")
    entries = row.get("cases")
    if not isinstance(entries, list) or not all(isinstance(e, dict) for e in entries):
        _refuse("malformed_reviews", "cases must be a list of objects")
    named = [e.get("slot") for e in entries]
    if len(set(named)) != len(named):
        _refuse("duplicate_review", "a slot has more than one record")
    missing = [s for s in expected if s not in named]
    if missing:
        _refuse("slot_without_review", f"no record for sealed slot(s) {missing}")
    extra = [s for s in named if s not in expected]
    if extra:
        _refuse("review_without_slot", f"record(s) for slot(s) not in the set: {extra}")
    today = date.today() if today is None else today
    by_slot = {e["slot"]: e for e in entries}
    return CaseReviews(owner, tuple(_check_review(by_slot[s], owner, today) for s in expected))


def load_case_reviews(path: Optional[Path] = None) -> CaseReviews:
    """The shipped review records (or ``path``), checked."""
    text = _read_data(REVIEWS_FILE) if path is None else Path(path).read_text(encoding="utf-8")
    return parse_case_reviews(text)


def require_admitted(reviews: CaseReviews) -> None:
    """Refuse a gated run while any sealed case lacks an owner's admission."""
    if reviews.unreviewed:
        _refuse(
            "cases_not_admitted",
            f"sealed case(s) {list(reviews.unreviewed)} have no review by the owner "
            f"{reviews.owner!r}; a gated run needs every case admitted",
        )


def record_review(
    path: Path, *, slot: str, reviewer: str, on: str, decision: str, notes: str
) -> CaseReviews:
    """Replace one slot's record with a review and rewrite ``path``; the result is checked.

    Nothing is written unless the whole file, with the new record, passes the checks.
    """
    path = Path(path)
    row = json.loads(path.read_text(encoding="utf-8"))
    entries = row.get("cases", [])
    if slot not in [e.get("slot") for e in entries]:
        _refuse("review_without_slot", f"{slot} is not a sealed slot in {path}")
    new = {
        "slot": slot,
        "status": "reviewed",
        "reviewer": reviewer,
        "date": on,
        "decision": decision,
        "notes": notes,
    }
    row["cases"] = [new if e.get("slot") == slot else e for e in entries]
    text = json.dumps(row, indent=2) + "\n"
    checked = parse_case_reviews(text)
    path.write_text(text, encoding="utf-8", newline="\n")
    return checked


def _main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m sharpearena.case_review",
        description="Check the sealed set's case reviews, or record one.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status", help="print admitted and unreviewed slots; exit 1 if any unreviewed")
    rec = sub.add_parser("record", help="record a review in a case-reviews file")
    rec.add_argument("--file", required=True, type=Path)
    rec.add_argument("--slot", required=True)
    rec.add_argument("--reviewer", required=True)
    rec.add_argument("--date", required=True)
    rec.add_argument("--decision", required=True, choices=("admit", "reject"))
    rec.add_argument("--notes", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "record":
            reviews = record_review(
                args.file,
                slot=args.slot,
                reviewer=args.reviewer,
                on=args.date,
                decision=args.decision,
                notes=args.notes,
            )
        else:
            reviews = load_case_reviews()
    except CaseReviewRefused as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(reviews.admission(), indent=2))
    return 0 if not reviews.unreviewed else 1


__all__ = [
    "CASE_REVIEWS_SCHEMA",
    "GOVERNANCE_SCHEMA",
    "MIN_NOTES_CHARS",
    "UNREVIEWED_AT_ADOPTION",
    "CaseReview",
    "CaseReviewRefused",
    "CaseReviews",
    "case_review_owner",
    "load_case_reviews",
    "parse_case_reviews",
    "record_review",
    "require_admitted",
]


if __name__ == "__main__":
    raise SystemExit(_main())
