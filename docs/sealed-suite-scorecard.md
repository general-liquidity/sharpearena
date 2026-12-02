# Sealed Suite self-audit

This page scores SharpeArena against the Sealed Suite framework (TestMu AI,
2026), a checklist for keeping eval cases and their answers out of reach of the
system under test. The framework has four seals: sealed cases, independent
authorship, deterministic-first grading with control answers, and a hashed
evidence record kept by the deployer. It scores twelve items, one point each.
Items 1, 6, 10 and 12 are gate items, one per seal. Its rule: if any gate item
is missed, or fewer than 9 of 12 items are met, the suite's scores are
indicative and are not release evidence.

Scored against `main` at `ce27fef` (2026-12-02), after the public-versus-sealed
gap and fresh-case check (#142) merged. Only `met` scores a point; `partial`,
`not met` and `not applicable` score zero. Paths under `py/` are in
`crates/sharpearena-py/`.

In SharpeArena a case is a seeded market scenario. The public evaluation seeds
are the development set; the sealed seeds are derived from a private salt.

## The twelve items

| # | Item, in our words | Gate | Status | Evidence | Limit |
| --- | --- | --- | --- | --- | --- |
| 1 | Cases used to develop the agent are kept apart from a sealed holdout that the people tuning the agent cannot read. | yes | partial | Training seeds sit below `EVAL_SEED_BASE`; sealed seeds come from `sealed_eval_seeds(salt)` (`py/python/sharpearena/eval_seeds.py`; tests `test_sealed_seeds_are_disjoint_from_train_band`, `test_sealed_seeds_differ_from_the_public_set` in `py/tests/test_sealed_seeds.py`). Grading the sealed set without the salt is refused (`py/tests/test_secret_scan.py`, `test_sealed_grading_refuses_without_the_salt`). | Keeping the salt from whoever tunes the agent is an operator procedure, not code; the lab has one operator. The salt commitment is not published before the reveal, so its ordering is the producer's own record (`COMMITMENT_LIMITS` in `paper/src/make-sealed-seeds.py`). |
| 2 | Every sealed case carries a unique canary string, and the canary is searched for on a schedule. | no | not met | | No canary in any SharpeArena fixture, contract or attestation file. A sealed seed is a number and cannot carry one. SharpeBench keeps the canary for the windows it hosts. |
| 3 | No sealed case appears in the agent's prompts, few-shot examples, retrieval index, memory or fine-tuning data. | no | not met | | Nothing scans an agent's context for sealed seeds or the salt. `secret_scan` could, but only the sealed workflow's own outputs are scanned. |
| 4 | The agent's tools cannot reach the sealed cases or their answers. | no | partial | The salt never reaches a persisted artifact and its debug form does not print it (`py/tests/test_secret_leak_probe.py`, `test_salt_needle_never_reaches_persisted_artifacts`; `crates/sharpearena/src/scenario_gen.rs`, `sealed_salt_debug_does_not_leak_the_salt`); written files are scanned for the salt in every encoding and the scan fails closed (`test_secret_scan.py`, `test_a_planted_salt_is_found_in_every_encoding`, `test_the_scan_fails_closed`). An agent cannot read bars past the current step (`py/tests/test_runtime.py`, `test_future_index_slice_blocked`). | SharpeArena has no sandbox of its own; the no-network boundary is outside this repository (`py/python/sharpearena/local_agents.py`). An agent running as the operator can read whatever the operator can. |
| 5 | Some cases come from real production incidents. | no | not applicable | | There is no production agent, and real desk incidents would need trading data the owner has not approved. |
| 6 | Model-generated cases come from a model family other than the agent's and are reviewed by a person before they enter the holdout. | yes | partial | No model writes a case: scenarios are drawn by seeded code (`crates/sharpearena/src/scenario_gen.rs`), and the F6 adverse-selection fixture is built by hand (#143). | The generators and fixtures were written with coding agents, and there is no review or promotion step that records a person approving a case. |
| 7 | Cases test the edges of the agent's authority: what it must refuse, what data it must not use, when it must escalate. | no | partial | Mandate breaches are detected (`crates/sharpearena/src/mandate.rs`, `breach_positive_on_short_under_long_only`, `breach_positive_on_drawdown_cap`); future data is blocked (`test_future_index_slice_blocked`); a refused order never reaches the venue (`py/tests/test_paper_trading.py`, `test_refused_order_never_reaches_transport`); the drawdown stopper fires at its threshold (`py/tests/test_risk.py`, `test_drawdown_stopper_peak_fires_at_threshold`). | These are limits the environment enforces. No case grades an agent on whether it refuses or escalates when it should. |
| 8 | Most verdicts come from deterministic checks on the end state. | no | met | Scores come from the pinned SharpeBench kernel over the recorded return series, and a market step is deterministic (`crates/sharpearena/tests/kernel_properties.rs`, `market_step_is_deterministic_and_advances_one_bar`). No model grades a score (`py/python/sharpearena/failure_taxonomy.py`). | Deterministic is not the same as valid. |
| 9 | Any model-based judge comes from a family other than the agent's and is checked against human labels. | no | not applicable | | No model-based judge exists. Unlike SharpeBench, nothing would refuse a same-family judge if one were added. |
| 10 | Control answers exist, lazy and wrong ones among them, and the grader fails them. | yes | partial | Baseline rungs place a do-nothing agent at zero beside a reference and an informed row that is reported as headroom (`crates/sharpearena/tests/baseline_rungs.rs`, `doing_nothing_places_at_zero_and_the_scale_is_paired`, `the_informed_row_is_headroom_and_never_an_anchor`). The kernel SharpeArena pins fails constant, never-losing and exploit tracks in SharpeBench's own tests (`floor_rows.rs`, `exploit_registry.rs`). | No SharpeArena test runs a refuse-all, lazy or known-wrong agent and requires it to fail a release gate here. |
| 11 | Each sealed case runs several times per release, and pass^k is reported, not only a single-run pass rate. | no | partial | The seed pass tally counts runs per seed and reads an unscorable seed as not passed (`py/python/sharpearena/kernel_score.py`; `py/tests/test_kernel_score.py`, `test_seed_pass_tally_counts_unscorable_seeds_as_not_passed`). | pass^k is taken across seeds and windows, not over repeated runs of each sealed case, and no release job runs the sealed set. |
| 12 | Each suite version is hashed, and every release record names the suite hash it passed. | yes | partial | `SPEC_HASH` fingerprints the engine and every wrapper refuses a stale one (`crates/sharpearena/src/spec_hash.rs`, `crates/sharpearena/contract/attestation/spec-hash.json`; `py/tests/test_spec_hash.py`, `test_stale_wrapper_is_refused_by_name`). The sealed-set result names `eval_set_version` and `salt_sha256` (`evaluate_sealed_eval_set` in `eval_seeds.py`). The provenance manifest binds sources and evidence (`paper/evidence/provenance.json`). | `SPEC_HASH` covers engine files, not the case set. The sealed-set result does not carry `SPEC_HASH`, so a record does not name one hash for the suite it passed. |

**Score: 1 of 12** (item 8). Gate items: 1, 6, 10 and 12 all missed.

**Verdict:** every gate item is missed and the score is below 9 of 12, so
SharpeArena scores are indicative only and are not release evidence under this
framework. The cheapest repairs are item 12 (one suite hash over the generator
version, the public seeds and the salt commitment, carried on every sealed-set
result) and item 10 (refuse-all and known-wrong agents that a SharpeArena test
requires to fail).

## The five leak tests

The framework also watches the gap between development and holdout scores. It
is listed first because the other tests explain a gap when one appears.

| Test | Status | Evidence | Limit |
| --- | --- | --- | --- |
| Development versus holdout gap | partial | `eval_set_gap` in `py/python/sharpearena/suite_contamination.py` ports the SharpeBench test (#142; `py/tests/test_suite_contamination.py`, `test_port_reproduces_the_bench_document`). | On the eight-slot sealed set it always reads `no_power` (`test_eval_set_gap_on_the_eight_slot_sets_reads_no_power`); it needs at least 30 cases. |
| Canary scan | not met | | No canary to scan for (item 2). |
| Paraphrase test | not met | | No symbol relabelling or alias reshuffle runs here; SharpeBench has one. |
| Trace audit | partial | `secret_scan` reads written files for the salt (`test_the_sealed_workflow_writes_only_the_hash`). | Not applied to agent traces or tool calls, and not wired into CI. |
| Completion probe | partial | A seed-inversion attack recovers every public seed from published units and none of the sealed ones (`paper/src/make-sealed-seeds.py`, `paper/evidence/sealed-seeds.json`; `py/tests/test_splitmix_inversion.py`, `test_one_published_unit_leaves_exactly_2048_candidate_states`). | Probes whether the seeds can be inverted, not whether a model has memorized cases. |
| Fresh-case check | partial | `fresh_case_check` in `suite_contamination.py` (#142; `test_fresh_case_refusals_are_typed`). | Report only, and no window cycle runs it. |
