# Sealed Suite self-audit

This page scores SharpeArena against the Sealed Suite framework (TestMu AI,
2026), a checklist for keeping eval cases and their answers out of reach of the
system under test. The framework has four seals: sealed cases, independent
authorship, deterministic-first grading with control answers, and a hashed
evidence record kept by the deployer. It scores twelve items, one point each.
Items 1, 6, 10 and 12 are gate items, one per seal. Its rule: if any gate item
is missed, or fewer than 9 of 12 items are met, the suite's scores are
indicative and are not release evidence.

Assessed against `7cd9f08` (2026-12-02), the candidate with the sealed control,
custody, context, review, suite digest, repeat and asset-alias checks. Only
`met` scores a point. `partial`, `not met` and `not applicable` score zero.
Paths under `py/` are in `crates/sharpearena-py/`.

In SharpeArena a case is a seeded market scenario. The public evaluation seeds
are the development set; the sealed seeds are derived from a private salt.

## The twelve items

| # | Item, in our words | Gate | Status | Evidence | Limit |
| --- | --- | --- | --- | --- | --- |
| 1 | Cases used to develop the agent are kept apart from a sealed holdout that the people tuning the agent cannot read. | yes | partial | Seed bands are disjoint (`py/tests/test_sealed_seeds.py`). Sealed evaluation requires private material outside the repository and the agent workspace (`py/tests/test_secret_scan.py`, `test_sealed_grading_refuses_without_its_material`). | The lab has one operator, so custody checks alone cannot prove separation between operator and builder. Windows ACLs are outside the check. The commitment ordering remains the producer's record (`COMMITMENT_LIMITS` in `paper/src/make-sealed-seeds.py`). |
| 2 | Every sealed case carries a unique canary string, and the canary is searched for on a schedule. | no | partial | Each slot and the set carry a derived marker in the private material file. `py/tests/test_sealed_material.py` exercises derivation and scans. | The operator owns the private material and any scan schedule. |
| 3 | No sealed case appears in the agent's prompts, few-shot examples, retrieval index, memory or fine-tuning data. | no | partial | The mandatory pre-run context scan checks declared inputs and built-in prompts, and refuses a hit before an episode (`py/tests/test_context_scan.py`, `test_the_sealed_run_refuses_before_any_episode`). | Exact substring matching cannot establish coverage of undeclared inputs or transformed content. |
| 4 | The agent's tools cannot reach the sealed cases or their answers. | no | partial | The salt never reaches a persisted artifact and its debug form does not print it (`py/tests/test_secret_leak_probe.py`, `test_salt_needle_never_reaches_persisted_artifacts`; `crates/sharpearena/src/scenario_gen.rs`, `sealed_salt_debug_does_not_leak_the_salt`); written files are scanned for the salt in every encoding and the scan fails closed (`test_secret_scan.py`, `test_a_planted_salt_is_found_in_every_encoding`, `test_the_scan_fails_closed`). An agent cannot read bars past the current step (`py/tests/test_runtime.py`, `test_future_index_slice_blocked`). | SharpeArena has no sandbox of its own; the no-network boundary is outside this repository (`py/python/sharpearena/local_agents.py`). An agent running as the operator can read whatever the operator can. |
| 5 | Some cases come from real production incidents. | no | not applicable | | There is no production agent, and real desk incidents would need trading data the owner has not approved. |
| 6 | Model-generated cases come from a model family other than the agent's and are reviewed by a person before they enter the holdout. | yes | partial | The seeded generator and fixture code determine cases. Gated runs require an owner admission for each case (`py/tests/test_case_review.py`, `test_a_gated_sealed_run_refuses_unadmitted_cases_before_any_episode`). | All eight existing cases remain explicitly unreviewed. A repository entry attributes a review but does not authenticate a person. |
| 7 | Cases test the edges of the agent's authority: what it must refuse, what data it must not use, when it must escalate. | no | partial | Mandate breaches are detected (`crates/sharpearena/src/mandate.rs`, `breach_positive_on_short_under_long_only`, `breach_positive_on_drawdown_cap`); future data is blocked (`test_future_index_slice_blocked`); a refused order never reaches the venue (`py/tests/test_paper_trading.py`, `test_refused_order_never_reaches_transport`); the drawdown stopper fires at its threshold (`py/tests/test_risk.py`, `test_drawdown_stopper_peak_fires_at_threshold`). | These are limits the environment enforces. No case grades an agent on whether it refuses or escalates when it should. |
| 8 | Most verdicts come from deterministic checks on the end state. | no | met | Scores come from the pinned SharpeBench kernel over the recorded return series, and a market step is deterministic (`crates/sharpearena/tests/kernel_properties.rs`, `market_step_is_deterministic_and_advances_one_bar`). No model grades a score (`py/python/sharpearena/failure_taxonomy.py`). | Deterministic is not the same as valid. |
| 9 | Any model-based judge comes from a family other than the agent's and is checked against human labels. | no | not applicable | | No model-based judge exists. Unlike SharpeBench, nothing would refuse a same-family judge if one were added. |
| 10 | Control answers exist, lazy and wrong ones among them, and the grader fails them. | yes | met | `py/tests/test_control_answers.py` sends flat and known-wrong policies through public and sealed evaluation, generalization, regime grading and the verifiers reward. It checks refused return tracks and uses a positive control that must pass. | The controls are fixed synthetic regressions. |
| 11 | Each sealed case runs several times per release, and pass^k is reported, not only a single-run pass rate. | no | partial | The sealed result records per-slot pass counts, the all-runs-pass outcome and whether repeats were identical (`py/tests/test_sealed_repeats.py`, `test_pass_hat_k_counts_every_run`). | Releases do not run the private sealed set. Identical runs carry no additional evidence of repeatability. |
| 12 | Each suite version is hashed, and every release record names the suite hash it passed. | yes | partial | The pinned suite digest covers the set definition, the engine and review metadata. Each sealed result records both the suite digest and the engine hash (`py/tests/test_suite_digest.py`, `test_a_sealed_record_names_the_suite_and_the_engine`). | No release gate records a successful run on that suite. |

**Score: 2 of 12** (items 8 and 10). Of the gate items, 10 is met. Items
1, 6 and 12 are partial.

**Verdict:** SharpeArena scores remain indicative under this framework.
Promotion would require demonstrable separation of the private cases from
the builders, actual owner reviews and a release record bound to a successful
sealed run, alongside the 9 of 12 score threshold.

## The five leak tests

The framework also watches the gap between development and holdout scores. It
is listed first because the other tests explain a gap when one appears.

| Test | Status | Evidence | Limit |
| --- | --- | --- | --- |
| Development versus holdout gap | partial | `eval_set_gap` in `py/python/sharpearena/suite_contamination.py` ports the SharpeBench test (#142; `py/tests/test_suite_contamination.py`, `test_port_reproduces_the_bench_document`). | On the eight-slot sealed set it always reads `no_power` (`test_eval_set_gap_on_the_eight_slot_sets_reads_no_power`); it needs at least 30 cases. |
| Canary scan | partial | Sealed runs scan every declared input for the slot and set canaries, salt and seeds (`py/tests/test_context_scan.py`). | Exact substring scan over the inputs supplied before the run. |
| Paraphrase test | partial | `py/tests/test_sealed_asset_aliases.py` reruns the same synthetic prices under changed names and order. The numeric policy's returns and score match, and the symbol-only control stays flat after renaming. | One fixed tape and two deterministic policies. |
| Trace audit | partial | An optional trace audit checks supplied output files and withholds a result when it finds sealed material (`py/tests/test_sealed_repeats.py`, `test_an_agent_that_held_the_salt_gets_no_record`). | The audit sees only output paths supplied by the operator. |
| Completion probe | partial | A seed-inversion attack recovers every public seed from published units and none of the sealed ones (`paper/src/make-sealed-seeds.py`, `paper/evidence/sealed-seeds.json`; `py/tests/test_splitmix_inversion.py`, `test_one_published_unit_leaves_exactly_2048_candidate_states`). | Probes whether the seeds can be inverted, not whether a model has memorized cases. |
| Fresh-case check | partial | `fresh_case_check` in `suite_contamination.py` (#142; `test_fresh_case_refusals_are_typed`). | Report only, and no window cycle runs it. |
