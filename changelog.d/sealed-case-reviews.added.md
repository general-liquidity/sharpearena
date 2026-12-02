- py: `sharpearena.case_review` records a human review per sealed case (reviewer, date,
  decision, notes) in `_sealed_suite/case-reviews.json`, shipped with the package, and
  admits a case only on an `admit` by the owner named in `_sealed_suite/governance.json`
  and `GOVERNANCE.md` section 5. The eight existing slots are recorded `unreviewed`;
  no review was invented for them. A slot added later without an owner review, a
  reviewer other than the owner, a future date, a rejected case left in the set and a
  slot without a record are refused by code. Every sealed run checks the file, and
  `evaluate_sealed_eval_set(..., require_admission=True)` refuses until every case is
  admitted. `python -m sharpearena.case_review record` writes a review only if the whole
  file still passes.
