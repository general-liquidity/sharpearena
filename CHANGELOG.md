# Changelog

All notable changes to SharpeArena are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). One workspace
version covers the Rust crates, the npm package and the PyPI package; each
section is one `v*` tag and links the commits it was built from. The wire
contract has stayed at `CONTRACT_VERSION` 1.0 throughout.

[Unreleased]: https://github.com/general-liquidity/sharpearena/compare/v0.32.0...HEAD

## [Unreleased]

### Added

- py: `evaluate_sealed_eval_set(..., repeats=k)` runs each sealed case `k` times with a
  fresh policy and records per slot the passes and `pass_hat_k`, with `runs_identical`
  so `k` identical runs of a deterministic policy are not read as `k` trials.
  `trace_paths=` scans what the agent produced during the run for the set's canaries,
  seeds and salt after the last episode, and withholds the record with `trace_burned`
  on a hit. Both are fields of the unreleased `sealed-eval-result.v2` record.

- py: `sharpearena.suite_digest` hashes the sealed suite: `SPEC_HASH`, the public eval
  set, the sealed set's slots, seed derivation and schemas, the canary construction, the
  case reviews and the governance owner, as one canonical-JSON document
  (`sharpearena.sealed-suite-digest.v1`). The digest is pinned in
  `_sealed_suite/suite-digest.json`; a test fails when the definition and the pin
  disagree, and a sealed run refuses as `suite_digest_stale`. `SPEC_HASH` and its golden
  bytes are unchanged.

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

- py: `sharpearena.context_scan` scans what an agent is given before a sealed run.
  A context manifest (`sharpearena.context-manifest.v1`) declares each input by kind
  (`prompt`, `few_shot`, `context`, `retrieval`, `memory`, `fine_tuning`), and every
  declared file plus SharpeArena's own system prompts, prompt variants and decision
  examples is searched for the sealed set's canaries, seeds and salt.
  `evaluate_sealed_eval_set` now requires `context_manifest=` and refuses the run before
  any episode with `context_burned`, naming every path, kind, marker kind and slot.
  Manifest defects are typed refusals. Exact substring search over declared inputs only;
  the tests pin near misses and an undeclared file as passing.

- py: `sharpearena.sealed_material` gives the sealed eval set a canary for the set and
  one for each slot, stored with the salt in the private sealed-material file
  (`sharpearena.sealed-material.v1`) beside the set's marker line. The construction is
  SharpeBench's `sharpebench_attest::make_canary`, matched byte for byte;
  `crates/sharpearena/tests/sealed_canary.rs` calls the published crate on the shared
  fixture `contract/attestation/canary.json`. Loading re-derives every canary from the
  salt and refuses an altered record by code. `scan_for_canaries` (and
  `python -m sharpearena.sealed_material scan`) looks for every token, every derived
  seed and the salt in every `secret_scan` encoding and names the file, the marker kind
  and the slot of each hit, never the value; it fails closed. Exact substring search
  only: the tests pin case-folded, split and reversed tokens as passing. See
  `docs/sealed-suite.md`.

- `sharpearena.suite_contamination`, the public-versus-sealed gap and the fresh-case
  check, ported from SharpeBench's `sealed-gap` and `fresh-case-check` because the
  pinned Bench `=0.29.0` predates them. `eval_set_gap` compares a candidate's
  versions on the public eval slots and the salted sealed slots and reads
  `fitting_to_suite` when, from the first version to the latest, the public score
  rises and outruns the sealed one (an intersection-union of two one-sided z tests on
  paired per-slot changes). `fresh_case_check` reads `old_cases_leaked_or_saturated`
  on a significant drop from older to fresh cases within family. Under 30 case means,
  a rounding-level standard error, one version, or power below 0.80 at the declared
  effect read `no_power`, never clean; the eight-slot eval set alone is always
  `no_power`. Inputs are refused with Bench's typed codes. The documents are not rank
  inputs. `tests/test_suite_contamination.py` checks ten documents the Bench CLI wrote
  (`tests/data/suite_contamination_parity.json`) to 1e-12. See
  `docs/suite-contamination.md`.
- py: adverse-selection fixture version 2 (`AdverseSelectionParams(fixture_version=2)`),
  the F6 scenario with its tells removed (rule L1). Version 1 lets a detector find the
  informed flow without reading it: fixed starts from the parameters, equal children,
  one move size realized in equal steps, and an informed side that is never wrong.
  Version 2 draws each parent's start, child count, unequal child sizes, window with
  idle bars, move magnitude and move split from two new seeded streams, and sides an
  informed parent correctly with probability `informed_accuracy` (default 0.8). Tests
  show the calendar, size, first-increment and side-copying shortcuts read version 1
  perfectly and fail on version 2, while a one-sided-flow detector and the paired
  informed-versus-uninformed gap still work. Version 1 is the default and stays byte
  for byte (its golden hashes are unchanged), so the frozen F6 evidence does not move;
  `MetaOrder` gains `child_steps` and `drift_increments`, and a version-2 report says
  `fixture_version` in `to_dict`.
- docs: the ladder's `momentum` below `regime_oracle` margin stays at 0.00005, recorded
  in `docs/capabilities.md` as a post-look value to be re-checked on fresh sealed sets.
- `sharpearena::ladder`, a strategy ladder that gates the scenario generator and the
  clearing engine. Six rungs (`flat`, `random`, `buy_and_hold`, `momentum`,
  `reference`, `regime_oracle`) run through `generate_scenario` and
  `MarketClearing` on the `regime_shift` tier, and six declared order rules with
  minimum margins must hold on every set. Each rule's per-set odds come from a
  2,000-draw bootstrap over scenarios, the gate reads the weakest set rather than
  an average, and the per-set threshold is Bonferroni-corrected across the rules
  (`1 - 0.05 / 6`). A rule whose rungs never traded or never differed reads
  `no_power`; a rule involving the oracle reads `open` when the oracle's regime
  port no longer reproduces the generator bit for bit. Neither ever passes.
  `crates/sharpearena/tests/ladder_gate.rs` runs the gate in `cargo test` on four
  public sets of 64 seeds (`CI_SET_STARTS`), and shows it failing on a generator
  without the regime structure and on a port one ulp away from the generator.
  `sealed_ladder_sets` derives fresh secret sets from a `SealedSalt`, and
  `cargo run -p sharpearena --example ladder-report` prints the report.
- The ladder report carries a `regime_information_headroom` row: the oracle minus
  the reference in mean per-bar reward, labelled `not_a_score_anchor`. The two
  rungs call one forecast function, `lag_two_forecast_sign`, and differ only in
  whether its inputs are estimated from trailing returns or told, so the gap is
  the value of the regime facts and not of a different policy. On the CI sets it
  is 0.00053 to 0.00065 per bar. `ladder.rs` is not a `SPEC_HASH` input, and no
  generated byte or existing output moves.
- `crates/sharpearena/contract/window-cards.v1.json`: a measured-versus-used card for
  every generator tier, the simulator and the opt-in scenario knobs, one row per
  parameter with the used value, the measured source value or `unmeasured`, and the
  reason it departs. `crates/sharpearena/tests/window_cards.rs` reads the parameters
  from `scenario_gen.rs`, `market.rs`, `MarketParams` and `ScenarioSpec` and fails on
  a parameter without a row, a row for no parameter, or a used value that disagrees
  with the code; a new tier stops the test compiling until it has a card. Calm's card
  is tied to the `sharpebench-sim` pin. Documentation only: no generated byte moves.
- py: `realism_controls` records, for every stylized fact, what a Gaussian, a
  flat-volatility and a shuffled market built from the same panel score (5th, 50th
  and 95th percentiles over seeded draws) and whether the panel exceeds each
  control's 95th percentile; an undefined fact on either side reads `None`.
  `fit_labels` marks each fact `fitted` or `out_of_fit` per tier and refuses an
  unknown tier. A held-out check runs `martingale_v1` on seeds 90000 to 90031,
  outside every fit, report, stress and study band; it is synthetic, and real
  held-out validation is stated as a scope disclosure in `EVALUATION.md`.
  `certify_realism` and every existing output are unchanged.
- test: `crates/sharpearena/tests/hidden_index_independence.rs` checks that a sealed
  evaluation slot's index says nothing about the scenario behind it. Over 40 fixed
  salts and all 32 slots it labels each scenario by the regime its tape realizes
  (`tag_regime`, on `martingale_v1`) and by the mandate style `sample_mandate`
  assigns, and runs a 499-draw permutation test of the slot-by-label chi-square,
  permuting within each salt. Every index is used. A planted set, the same labels
  sorted by slot, is rejected, so the test can fail. Both real draws pass.
- py: `evaluate_sealed_eval_set(salt=...)` grades the hidden eval set and refuses a
  missing, empty or short salt instead of falling back to the public set the way
  `evaluate_eval_set(salt=None)` does; its result carries `salt_sha256`, never the
  salt. `sharpearena.secret_scan.scan_for_secrets` scans produced files, gzip
  included, for a secret raw, as hex, percent-encoded, as a JSON byte array and as
  standard or URL-safe base64 at all three alignments, plus literal needles such as
  derived seeds. An unreadable file, a corrupt gzip file or an empty scan fails it.
  `tests/test_secret_scan.py` plants the salt in every form as a positive control,
  then scans the real sealed workflow's outputs.
- py: `RunMetrics.behaviour_diagnostics()`, a report-only behaviour panel under its own
  schema (`sharpearena.behaviour-diagnostics.v1`): per step and per episode, the
  effective number of names (`1 / HHI` of absolute weights), its share of the universe,
  and the cash weight (`1 - gross exposure`). A step without recorded weights reads
  `missing`, one with a non-finite weight `non_finite`, and an all-cash step
  `no_position` (cash weight 1, no concentration); none is read as zero, and the
  episode means are `None` unless every step's weights are known. The panel never
  enters `to_dict` or `cost_adjusted_score`. A closet-indexer fixture (300 names,
  fully invested, small tilts) reads above 0.95 of the universe.
- py: `sharpearena.fill_bracket` reports the paper PnL of resting limit orders under a
  `strict_through` fill model (fills only when the price trades strictly through the
  limit, capped by traded volume, with fee and slippage) and a `touch` model (fills the
  whole order at the limit on a touch, fee only). Both ends are shown, named by fill
  model and marked `ends_ordered: false`; the record has no single PnL field and
  `rank_effect: "none"`. Invalid input is refused with a typed `FillBracketRefused`
  code. Report-only: no score, gate, evidence file or engine path changes. See
  `docs/paper-fill-bracket.md`.
- `sharpearena::place_candidate` measures a candidate strategy beside the nop
  (`flat`), `reference` and informed (`regime_oracle`) rungs on every scenario of
  the same ladder sets, and reports the candidate's paired gap to nop and to
  reference and its share of the nop-to-reference distance
  (`sharpearena.baseline-rungs.v1`). Only nop and reference are anchors; the
  informed row is reported with the ladder's headroom row and labelled
  `not_a_score_anchor`, and no placement figure reads it. A candidate position that
  is not finite or outside `[-1, 1]` refuses the placement with a reason. The
  ladder's episode loop is shared with the candidate, so the rung rows equal the
  ladder report's bit for bit (`tests/baseline_rungs.rs` checks). No score, gate or
  `SPEC_HASH` input changes.
- py: trace schema `sharpearena.trace/1.1.0`, opt-in. Passing
  `episode_identity=` to `RolloutTraceWriter` writes a 1.1.0 meta record whose
  `episode_identity` block holds the fields SharpeVal carried in `meta_extra`
  (SE-09 decision 1): env kind, lane, mode, reset and native seeds, dataset
  readback, symbols, `max_weight`, `allow_short`, `env_kwargs`, episode cap,
  autoreset, episode index, wrapper stack and the reward, observation, decision
  and action-label conventions. The writer fills `arena_version` and `spec_hash`
  from the installed package and refuses a declared value that differs. The
  new `sharpearena.trace_identity` module validates the block's shape,
  enumerations and replay-free consistency rules, with a typed
  `IdentityDefect`. Without `episode_identity` the writer emits 1.0.0 exactly
  as before. In a 1.1.0 trace `meta_extra` may not set `kind`,
  `schema_version` or `episode_identity`.
- py: `load_trace_strict` reads both 1.0.0 and 1.1.0, validates a 1.1.0
  trace's identity block, and refuses any other `schema_version` with
  `TraceDefect.UNSUPPORTED_SCHEMA_VERSION`. It accepted any non-empty string
  before.

### Fixed

- py: `ExecutionEnv` refuses a `forced_penalty` outside `(0, 1)` or non-finite. The
  haircut is what charges an order left unfinished when the window closes; zero let a
  do-nothing policy liquidate at the close for free, a negative value paid it a bonus,
  and NaN turned the terminal reward into NaN. The default 0.005 is unchanged, and a
  test pins that leaving the order unfinished costs exactly the declared haircut
  against filling it on the last bar.

- release: the version bump now re-resolves `crates/sharpearena-py/Cargo.lock`,
  which sits outside the Cargo workspace, and folds it into the version-bump
  commit. The v0.32.0 bump left that lockfile locking `sharpearena` 0.31.0, so
  every `maturin build --locked` job on main failed. `release.py verify-tag`
  now refuses a release tree whose pyo3 lockfile locks `sharpearena` or
  `sharpearena-py` at a version other than the release version. The committed
  lockfile is re-resolved to 0.32.0; only those two path packages moved. The
  published 0.32.0 wheels and sdist are unaffected: the release workflow builds
  without `--locked`, compiled `sharpearena` 0.32.0 from the tagged tree, and
  the sdist ships a lockfile at 0.32.0.
- py: `load_trace_strict` closes four gaps SharpeVal found at its own import
  boundary (SE-09 decision 9). It refuses `NaN`, `Infinity`, `-Infinity` and
  overflowing literals such as `1e400` anywhere in a record, where it used to
  check only `reward`; a duplicate JSON key at any depth, where the last value
  used to win; a step record key outside the writer's six (`STEP_RECORD_KEYS`);
  and a file whose last line has no terminator, which marks a cut-off write.
  A carriage return other than a `"\r\n"` terminator and a file that is not
  UTF-8 are refused too. Every refusal now carries a typed
  `TraceIntegrityError.reason` from the new `TraceDefect` enum; messages are
  unchanged. Meta records stay open to `meta_extra` keys, and `"\r\n"`
  terminators are still read.
- py: `RolloutTraceWriter` writes `"\n"` line endings on every platform. It
  opened its file in text mode without a `newline` argument, so on Windows
  every record ended in `"\r\n"` and the same run produced different bytes,
  and a different `source_sha256`, per operating system (SE-09 decision 9).
  `scripts/check-installed-wheel.py` now writes a trace from the installed
  wheel and refuses a carriage return; CI runs it on windows-latest. Traces
  already written with `"\r\n"` stay readable by `load_trace` and
  `load_trace_strict`.

### Changed

- py: a sealed run returns `sharpearena.sealed-eval-result.v2`, which names the suite
  digest and the compiled engine's `spec_hash` it was scored on and carries the set's
  canary marker line, the admission state of each case and a context-scan summary (no
  paths, no values). v1 is no longer produced; no committed evidence held a v1 record.

- py: `evaluate_sealed_eval_set` reads the salt only from a sealed-material file:
  `evaluate_sealed_eval_set(material_file=..., workspace=...)`. The file must lie outside
  every git repository (checked on the given and the resolved path) and outside the
  agent's workspace, and on POSIX must be readable by its owner only; each breach is a
  typed `SealedMaterialRefused` (`inside_repository`, `inside_workspace`,
  `readable_by_others`), and a salt passed as a value is refused as `salt_custody`. This
  is SharpeVal's `--hidden-seed-file` rule. The `salt=` form of this function is gone;
  `evaluate_eval_set(salt=...)` and `sealed_eval_seeds(salt)` keep taking a value as the
  primitives and the post-reveal replay path. The result record is unchanged.

- py, breaking: `trace_to_returns` no longer reads a missing reward as `0.0`.
  A step record whose `reward` is absent, `null`, or not a JSON number (a
  string, a boolean) now raises `RewardUnavailableError`, which lists every gap
  as a `MissingReward` with its record position, `step` and
  `RewardMissingReason`. Up to 0.32.0 such a step entered the return series as
  a flat bar, and a string such as `"0.1"` was coerced to a number. The new
  `trace_rewards` returns the per-step rewards with each gap kept as a
  `MissingReward`. A caller that wants the old series must now choose the fill
  itself: `[r if isinstance(r, float) else 0.0 for r in trace_rewards(records)]`.
  `minari_export.to_minari` and `to_minari_train_test` refuse such a step for
  the same reason instead of exporting a zero reward. Numeric rewards, NaN
  included, pass through unchanged. `load_trace` still skips malformed lines.
  (SE-09 decision 9)

### Security

- deps: `Cargo.lock` takes `curve25519-dalek` 5.1.0 for RUSTSEC-2026-0620.
  It reaches the workspace only through the `sharpebench-attest` dev-dependency,
  so no published artifact links it.

### Documentation

- Sealed Suite self-audit (`docs/sealed-suite-scorecard.md`, linked from
  `docs/README.md`): the twelve scorecard items and the leak tests, each with
  its evidence and limit. Score 1 of 12; all four gate items missed, so scores
  are indicative only.

## [0.32.0] - 2026-11-12

### Fixed

- `score_run` leaves a kernel `deflation_refusal` alone instead of adding a
  second withholding key beside it.
- py: `psr_standard_error` is classified as a non-withholding key
  (`KERNEL_NON_WITHHOLDING_KEYS`), a methodology label that is read past rather
  than raised as `KernelFieldUnrecognized`.
- py: `sharpearena.kernel_score` classifies kernel keys by explicit lists
  instead of the `*_error` suffix. `deflation_error`, `bootstrap_error`,
  `selection_error`, `dsr_ci_error` and `exposure_path_error` are
  unavailability; `standard_error_refusal`, `deflation_refusal` and
  `exposure_path_refusal` are gate refusals, raised as `KernelScoreRefused` and
  recorded as `refused_scoring_kernel_gate: ...`. An `exposure_path_error`
  whose message equals the exposure-path refusal requirement, SharpeBench
  main's older meaning, is read as a refusal. Any other top-level `*_error` or
  `*_refusal` key raises `KernelFieldUnrecognized` and is never recorded. The
  convention is in `docs/kernel-field-convention.md`.
- Register checker: every status entry records `recorded_by` and `independent`
  (history migrated as unknown, with the count printed), empty artifacts are
  refused unless declared empty, and a missing manuscript label source fails
  coverage, with `\input` followed transitively (ported from SharpeBench). The
  three register scripts are the shared copies SharpeBench takes byte for byte.
- RLlib configs run on the declared scenario seed; an EnvRunner's first reset no
  longer replaces a held-out seed. Contradictory `seed=` and
  `seed_per_worker=False` are refused.
- Release rehearsal, execute and verify-tag now refuse a SharpeBench pin that is
  not exact, not unanimous across manifests and lockfiles, not sourced from
  crates.io, unpublished, yanked, or served under a different checksum. A failed
  index read refuses the release.
- harbor: `metric.py` separates accepted, refused and crashed trials, a
  pre-collection artifact check refuses with reason codes, and the
  `writable_grader_path` probe ordering is fixed. No container job was rerun.
- npm: every wrapper entry point refuses a key or string value holding a lone
  UTF-16 surrogate with a named `InvalidUtf8Error`. The wasm-bindgen 0.2.130 glue
  no longer decodes with a fatal `TextDecoder`, and a string passed straight to
  the glue is encoded with U+FFFD in place of the surrogate.
- py: `TradingEnv.step_array` routes its decision through the
  `fixed_delay_bars` queue, as `step` does, so a declared delay holds on the
  binary path.
- generalization: a seed the kernel cannot score stays in the `passed_k_rate`
  denominator as not passed; it was dropped, so breaking one seed raised the
  rate. Rows report `n_seeds_passed`, `n_seeds_scored` and `n_seeds_unscorable`,
  and `run_baselines` uses the same tally.
- studies: retries keep every attempt and its timing (append-only), need a
  recorded infrastructure reason per key, and the summary and manifest report
  attempts and core-seconds over all attempts. The learner producer refuses a
  retry reason that names no failed job of the stage, or that no job of the stage
  receives; it was silently ignored.
- harbor: the headline mean scores agent faults as 0, drops evaluator faults from
  the denominator, goes unavailable on a crash and never pools agents or
  configurations. Resource exhaustion the verifier detects (low disk, or a grader
  that never produced a verdict) is reported as infrastructure, which makes the
  headline unavailable and is neither scored nor dropped. The grader enforces the
  size-0 close and reads artifacts through one no-follow, non-blocking descriptor;
  `test.sh` runs an isolated interpreter under `env -i` and `timeout`; base
  images are pinned by digest; both task containers request
  `network_mode = "no-network"`; and five fixtures cover reward-hack classes,
  including a `network_egress` fixture that records egress attempts. Harbor
  0.23.0's Docker provider has no pids or storage limit, documented as an open
  limit. Docker was down, so these ran through the shell harness only; no
  container job was run.
- paper: the F1/F3 rescore producer tallies pass rates with `seed_pass_tally`, as
  `run_baselines` and `evaluate_seeds` now do. The committed rescore-v1 files are
  not rewritten.
- local-agents: scaffold labels resolve through `SCAFFOLD_RENDERERS`; unknown
  labels are refused, and records name the renderer class and a render-probe
  digest.
- Vector reset now rebuilds native lanes for an integer base or per-lane seed
  list, preserving construction options and updating seed/data readbacks.
  Positive `max_episode_steps` caps are enforced in the native batch with
  per-lane counters and all three autoreset modes. Invalid reset inputs are
  refused before discarding state; default native horizons remain unchanged.
  This supersedes the runtime limitations documented in the earlier entry below.
- The Gymnasium guide and Python README expose current vector limitations:
  construction-fixed lane seeds, ignored reset reseeding, repeated autoreset
  scenarios and an unenforced `max_episode_steps` argument. The vector example
  no longer presents a reset seed as effective. No runtime behavior changes.
- Integration support and inventory prose distinguish the ordinary source suite
  from the separate installed-wheel CI cells. Ray is no longer described as
  absent from all CI; bounded worker and single-agent checks do not imply the
  historical full suites, multi-agent route or training run there.
- The installed-extra matrix includes finite Ray worker and single-agent RLlib
  execution without a learning framework. Distributed reports match local
  execution; Tune-registered observations/rewards/end flags match native
  Gymnasium. Forced-local execution and changed RLlib rewards are rejected.
  This does not claim training or multi-agent Ray/PettingZoo coverage.
- The installed-extra matrix includes TorchRL TensorDict execution through
  completion with constrained CPU-only Torch. Observations, rewards and all
  three end flags are compared against native Gymnasium; deliberate reward
  and truncation corruption must fail. Ray has a separate finite execution cell.
- The installed-extra wheel matrix now includes an SB3 execution cell, with
  constrained CPU-only Torch, two-lane native vector parity through completion
  and terminal-observation delivery. Consumer checks remove inherited Python
  source/import paths. TorchRL and Ray have their own separate execution cells.
- The Lean forecast model includes candidate-digest acceptance/refusal and
  claim-identity preservation, plus per-claim history-fold append rules. These
  strengthen the model's binding and revision-order assurance without changing
  runtime scores or claiming a Python/Rust refinement proof.
- External workflow actions use resolved full commit SHAs. An offline CI policy
  gate checks those literal references and rejects Cargo build fallbacks, with
  planted tag/branch/short-hash and fallback regressions. This does not certify
  transitive actions, runner images or downloaded tools.
- Private-copy tournament results are available through a detached
  `final_ranking` snapshot, including agents that finished before the final
  step, without reintroducing them into Parallel step dictionaries. Reset clears
  the result. Fewer than two return observations now have an explicit unavailable
  reason instead of a fabricated zero score. Row positions are not benchmark
  eligibility certificates; unavailable results sort after numeric scores.
- Episode-statistics drawdown includes opening unit equity, including first-step
  losses and complete loss. Vector statistics exclude NEXT_STEP reset-only
  frames while retaining SAME_STEP terminal rewards. Reward-path diagnostics
  are not native NAV measurements when rewards are shaped, nor ranking inputs.
- The HUD serialization-interruption regression constructs its replacement
  grade before patching JSON and verifies the interrupted call received that
  grade, rather than accidentally interrupting episode construction.
- Manipulation probes disclose terminal shares, cleared closes, cash and marked
  position value in both arms. Zero terminal target is no longer described as
  guaranteed quantity liquidation. P&L calculations and frozen F6 evidence are unchanged.
- Attribution and seat-shuffle coverage now includes finite currency scales and
  exhaustive one-to-five-seat construction checks. These are bounded synthetic
  tests, not new empirical results or an unrestricted arithmetic/RNG guarantee.
- Market-making parameters declare finite/sign and integer domains before
  rollout. Legitimate zero-intensity, zero-capacity and zero-penalty limits remain
  valid, as does signed initial cash. Quote depths remain continuous; positive
  tick metadata does not imply quote snapping. Equations and random draws are unchanged.
- Strategy journal acquisition has a configurable five-second default deadline.
  Busy journals raise `JournalBusyError` with the unpersisted outcome available
  to the caller; waiting does not remove another writer's lock or recount a trial.
- Integration exactness rules reject non-finite tolerances and snapshot their
  mappings. Batch completion can require an independently supplied plan count.
  Conformance checks retain their guards under optimized Python and compare
  terminal flags across instances. Parity refuses invalid reward or NAV values.
- Benchmark bridge requires explicit finite nonnegative recorded cost and finite
  positive annualization. Missing cost is not invented as zero; recorded zero
  remains valid and local compute cost remains excluded. The canonical Python
  suite now executes all paper producer regressions and refuses skipped coverage.
- Minari split exports require exact recorded scenario seeds in their declared
  train/test bands. Terminal classification requires finite recorded NAV unless
  explicitly overridden, and failed metadata writes are not reported as success.
- MCP parses against configured weight limits and returns typed input refusals
  without advancing the episode. It serializes calls to one shared episode and
  requires reset after completion; unrelated runtime failures remain failures.
  Decision parsing rejects non-string actions and unrepresentable numeric values.
- Integration parity: require an actual successful engine transition, the
  adapter's native engine, finite NAV and complete configuration readbacks,
  including the execution seed. Unexpected adapter failures no longer masquerade
  as expected action refusals, and fixture outcome declarations are enforced.
  Native vector lanes expose the configuration of the dataset they actually use.
- Harbor feasibility grader: bounded artifact reads and reason-coded refusals
  for invalid UTF-8, unreadable files, Boolean step indices, non-string actions,
  and oversized numeric values. Seven standalone tests exercise the actual
  grader without Docker; five fail against the prior source. Historical Harbor
  trial results remain unchanged, and the pre-grader transfer crash is separate.
- Documentation: restore the complete integration support table, remove the
  stale Harbor merge condition, distinguish inventory audit dates from later
  adapter additions, describe the three PettingZoo environment families, and
  link the existing raw-WASM throughput example.

### Added

- local-agents: local field plans can declare a model x harness x condition
  `matrix` (a full unconfounded factorial, or refused), bound into
  `plan_sha256` (unchanged for plans without one).
- local-agents: versioned prompt variants (`terse-v1`, `explicit-v1`) via
  `harness+variant` scaffold labels, each with its own render-probe digest.
- py: `sharpearena.field_matrix`, a rank-neutral report of main effects and
  interactions with Student-t intervals over (dataset, seed) units,
  prompt-variant contrasts and decision agreement on identical observations.
- scripts: `scripts/bump-bench-pin.py`, a pin bump with a dry-run mode that
  rewrites the pins and lockfiles, audits kernel keys, rebinds the SPEC_HASH
  records and rebuilds the wasm bundle, staged in a copy of the tree. It first
  applies the release patches held in `scripts/release-patches/` and refuses if
  one does not apply cleanly; the first one adapts a `market.rs` test helper to
  SharpeBench's new `Dataset.marks` field. The Bench-main overlay now audits
  kernel keys and restores both lockfiles.
- Lean model: CI pins every theorem's elaborated statement in
  `formal/statements.txt`, refuses extra axioms and `sorryAx` with a repo-owned
  check, and runs negative controls that plant a sorry, an axiom, an undeclared
  variable, a weakened statement and a wrong case row. `autoImplicit false` and
  warnings as errors apply; every theorem has a decided non-vacuity witness and a
  refuted wrong definition.
- Lean model: shared conformance cases in `formal/cases/forecast.json` are checked
  by Lean and by the production tests (classification, effective revision,
  binding and Brier). `scripts/check-lean-scope.py` checks that named production
  symbols, Main results and non-vacuity entries exist, and has its own tests.
- bench: `bench-int13 --condition` records the run's machine condition.
- `autoreset_scenarios="fresh_v1"` on the vector env: a frozen, deterministic
  per-lane scenario stream confined to the training band, with drawn seeds in
  step info and the effective-config readback. Default `replay` is intended to be
  unchanged.
- `step_array` and `step_batch_array`, a binary numpy step path. JSON stays the
  canonical wire format. The INT-13 Python harness gains array cells and a
  `--contended` label.
- `martingale_v1` distribution mode, an opt-in versioned tier with no drift or
  return autocorrelation by construction, and with clustered volatility and fat
  tails fitted to index and commodity tape. The default and all existing tiers
  are byte-identical.
- Opt-in versioned market execution settings
  (`sharpearena.market-execution.v1`): Bench-schema FIFO fixed delay, a decaying
  transient impact kernel separate from permanent impact with an optional
  square-root shape, and terminal cash liquidation. These are declared settings,
  not calibrated. `PyMarketClearing.effective_config` carries an execution
  fingerprint, and `TradingEnv(fixed_delay_bars=)` delays scalar decisions.
- `state_dict`, `load_state_dict` and `training` freeze on
  `CausalNormalizeObservation`, `CausalNormalizeReward` and
  `VectorCausalNormalizeObservation`, with `NormalizerStateError` and
  `NormalizerNotFittedError`.
- `wrapper_stack` in the effective-config readback; `check_env_effective_config`
  takes `wrappers`, and `merge_effective_configs` refuses mixed or missing stacks.
- Learner tests for SB3, TorchRL, RLlib and Minari, a runnable TorchRL PPO
  recipe, and SB3 checkpoint, resume and frozen-normalisation evaluation in the
  recipe.
- examples: a CleanRL-style single-file PPO for Gymnasium 1.x, not CleanRL
  itself; Arena's dependency floor is unchanged.
- ci: an optional HUD fixture job that fails if any of its 11 tests skip, with no
  key and no upload; the SB3 wheel cell runs the CleanRL-style example.
- Frozen protocols and resumable producers for the realism control study and the
  learner generalization study under `studies/`, with measured compute estimates
  and no result yet. The learner study's primary cell trains on the no-edge
  `martingale_v1` tier, with Calm kept as a declared signal cell, and the realism
  study grades `martingale_v1` as a candidate generator.
- paper: F1 and F3 rescored from committed series under SharpeBench 0.28.0,
  beside the frozen artifacts; flat rows report typed unavailability.
- docs: a SharpeArena evidence register, cross-checked against SharpeBench's with
  `--companion`.
- docs: the float32 action space and float64 engine rule, with
  `ACTION_SPACE_DTYPE`, `ENGINE_ACTION_DTYPE` and `is_float32_exact`.
- tests: independent leaderboard scoring, named refusal types, final-observation
  coverage through an episode end, and direct vector normalizer tests.

- ci: an installed-package and compatibility matrix (INT-18) for the PyPI wheel, closing the gap the existing packaging gates left: they proved a wheel builds and imports on one interpreter with every extra installed, never that it installs and runs across the versions and extras the package declares. `wheel-install-import` builds with `maturin build --locked` and drives the native binding and the packaged Gymnasium adapter in a clean venv outside the checkout on the declared floor (Python 3.9), the version the rest of CI uses (3.12) and the newest released interpreter (3.14) on Linux, then 3.12 on macOS and Windows. `wheel-no-extras` installs the bare wheel with none of the four optional extras present and asserts every guarded adapter module imports and refuses by name, which is the check that makes "every adapter is guarded" a tested claim rather than an assumption read off the source: with every extra installed, which is what the existing `python` job does, the "absent" branch of each guard is the one nothing ever executes. `wheel-extras` installs `sharpearena[<extra>]` per declared extra and runs the real adapter behind it, a PettingZoo tournament, a Minari export, the MCP tool list, the verifiers environment build. The extras leg is generated from `crates/sharpearena-py/pyproject.toml` through the new `scripts/optional_extras.py` registry rather than hand-listed, and `validate_coverage()` refuses to run when a declared extra has no exercise or guard entry, so the matrix cannot quietly shrink as the package grows. `docs/integrations/inventory.md` records what each job covers.
- ci: the INT-18 matrix extended to the `sb3` and `torchrl` extras that landed on `main` after it was written, without adding either of the torch installs a naive per-extra cell would have. `stable-baselines3` and `torchrl` join `DIST_IMPORTS`, and `_guard_sb3` / `_guard_torchrl` assert `SharpeArenaSB3VecEnv(...)` and `SharpeArenaTorchRLEnv(...)` refuse by name with the dependency absent, both new `GUARDS` entries that `wheel-no-extras` now runs for free, since it never installs either extra either way. Neither gets a `wheel-extras` install cell: both pull torch, the heaviest dependency any extra here declares, and `ci-requirements.txt` already excludes it from the source-tree suite for the same reason. `scripts/optional_extras.py`'s new `INSTALL_MATRIX_EXCLUDED` records that decision with a reason per extra, and `validate_coverage()` now requires every declared extra to appear in exactly one of `EXERCISES` or `INSTALL_MATRIX_EXCLUDED`, so the exclusion is checked the same way missing coverage always was rather than being a silent carve-out. `ACCELERATOR_IMPORTS`'s comment is narrowed to match: "no accelerator is needed" is still a tested claim for the no-extras job, where it is the meaningful one, and was never true of an sb3 or torchrl cell, which this matrix does not run. Proved locally the way the mcp guard was: neutered the `_HAS_SB3` check in `SharpeArenaSB3VecEnv.__init__` and, separately, `torchrl_env.py`'s `_require_torchrl()`, rebuilt each time, watched `check-optional-extras.py --none` fail with the exact cause named, then restored both files clean.
- py, docs: INT-11, a Stable-Baselines3 route. `sharpearena.sb3_env.SharpeArenaSB3VecEnv` wraps the native batched engine as an SB3 `VecEnv`, fixed at `autoreset_mode="same_step"` because that is the only one of this package's three autoreset modes whose semantics match SB3's own contract: SB3 resets a finished lane on the step it finishes and returns the new episode's first observation as that step's observation, moving the finished lane's last observation into `infos[i]["terminal_observation"]`. The `next_step` mode's shaped, zero-reward, both-flags-clear recycling transition would otherwise enter SB3's rollout buffer as a real step and bias every advantage computed from it, so it and `disabled` are refused at construction with a named `SB3ContractError` rather than silently mismapped. `infos[i]["TimeLimit.truncated"]` is `truncated and not terminated`, per SB3's own encoding, and the one step this package can produce that encoding cannot represent (terminated and truncated together, an absorbing-state blow-up landing exactly on the window's last bar) is stated in the module docstring and republished losslessly under `infos[i]["sharpearena/terminated"]` and `infos[i]["sharpearena/truncated"]`. Targeted against the installed `stable_baselines3` 2.9.0's `DummyVecEnv.step_wait`, which `tests/test_sb3.py::test_reference_semantics_still_match_installed_sb3` pins by asserting three lines of its own source contain what the module restates, so a future SB3 release that changes the mapping fails a test instead of quietly corrupting returns. `test_autoreset_is_same_step_and_not_next_step` drives this adapter and a `next_step` reference env through the identical tape and action sequence and asserts the exact one-step offset between the two streams, which fails on both assertions if the terminal and reset observations are swapped. Engine parity runs through `integrations.parity`'s `CORE_FIXTURES`, and a PPO learn-then-evaluate pass on a two-lane, 64-timestep CPU budget proves the whole path, policy construction over the Dict observation via `MultiInputPolicy`, rollout collection across the autoreset boundary, an update, and a held-out evaluation pass, runs end to end. `stable-baselines3` is an optional dependency guarded like `pettingzoo` and `mcp`: importing `sharpearena` and `sharpearena.sb3_env` both work without it, and only constructing `SharpeArenaSB3VecEnv` raises the named `SB3Unavailable`. New `sb3` extra in `crates/sharpearena-py/pyproject.toml` (`stable-baselines3>=2.9.0`), left out of `ci-requirements.txt` because it pulls in torch, the largest dependency any extra here declares, so `tests/test_sb3.py`'s SB3-gated cases skip on CI while its pure-mapping tests still run. `examples/sb3/train_ppo.py` is the runnable recipe; `docs/interfaces.md` gains a worked, actually-run example; `docs/integrations/inventory.md`, `docs/integrations/support-status.md` and the README's "Choose an interface" table move Stable-Baselines3 from not-present to workflow-tested.
- py, docs, tests: `sharpearena.torchrl_env.SharpeArenaTorchRLEnv`, a `torchrl.envs.EnvBase` subclass driving the same engine as `SharpeArenaEnv` through TorchRL's `TensorDict` contract instead of the Gymnasium 5-tuple. All three of `done`, `terminated` and `truncated` are written on every step, not `done` alone, because TorchRL reads a lone `done` as `terminated`, which would misreport the common case of the window simply ending as a blow-up. The `float64`/`float32` boundary is stated rather than assumed: observations and the reward cross as the engine's own `float64` unless `obs_dtype=torch.float32` is named explicitly (Gymnasium's `Box.contains` casts safely and would not catch a silent narrowing), and actions cross as `float32`, the width of the advertised `Box`, widened back to `float64` by `_action_validation.validated_action` before reaching the engine. `torchrl` is an optional dependency guarded like `pettingzoo` and `minari`: the module imports without it, and only constructing the environment raises `TorchRLUnavailable`. `tests/test_torchrl.py` covers the upstream spec checker, a dtype-boundary test that fails if `float64` is silently narrowed, `integrations.parity` reproduction of the engine over `CORE_FIXTURES`, and a `torchrl.collectors.Collector` round trip whose batch survives `torch.save`/`torch.load` and replays its recorded actions against a fresh engine bit-for-bit. The new `torchrl` extra (`pyproject.toml`) is pinned to `>=0.14,<0.15`, matching the `EnvBase._reset`/`_step`/`_set_seed` contract and the `Collector` rename this adapter was written against; a wider bound would silently pick up the `reset()` `set_state` default change scheduled for 0.15. Support status: contract-tested, not workflow-tested, since no runnable training recipe exists yet for this route (`docs/integrations/support-status.md`, `docs/integrations/inventory.md`, `docs/interfaces.md`, the README interface table).
- docs: the INT-13 native baseline measurement, run on a machine verified quiet before, during and after it, with `docs/integration/int13/int13-native.json` committed as the harness's own raw output rather than transcribed. One scalar transition on this manifest's 4-symbol, 120-day panel costs 1.43 us on one core (699,049 steps/s, 15 repetitions after 2 discarded warm-ups, relative standard deviation 1.12 percent); resetting an existing env costs 0.87 us and a `clone_state` / `restore_state` roundtrip at mid-episode depth costs 1.24 us, so neither reset churn nor checkpointing is a bottleneck at this size. The vectorised path is where the time goes, and not in the direction the two native-acceleration feasibility reports assumed. `VecTradingEnv::step_batch` issues one `par_iter_mut` dispatch per batched call with no chunking and no small-batch threshold, so each call pays a fork-join barrier to distribute work units of 1.43 us: beyond the step work itself the call costs 42.9 us at 2 lanes, decaying to 2.4 us per lane at 512 lanes but never falling below the work it is distributing. Holding lanes at 256 and varying nothing but the Rayon pool size, throughput peaks at 580,908 steps/s on 4 threads and falls monotonically to 203,735 steps/s on 64, a factor of 2.85 lost to the ambient default, and even the peak sits below the 699,049 steps/s one core reaches stepping a single lane. The report states the load record as part of the result: six pre-run load samples between 3 and 13 percent, zero competing Python or Node processes at launch, and a worst case of about 4 CPU seconds of external single-threaded work against 30,451 core seconds of capacity, which is 0.013 percent. Two internal checks back that up, the 256-lane 64-thread configuration being measured twice by independent cells five minutes apart and agreeing to 2.2 percent, and relative standard deviation staying at or below 4.3 percent on every cell but four. Those four, the 1- to 8-thread scaling cells, run 7.8 to 19.7 percent and are flagged as the softest numbers in the report; the ordering survives because their intervals do not come close to overlapping, and the report says thread placement across a 32-core package is a hypothesis for the spread rather than a finding, since the harness does not pin affinity.
- ci: three integrity gates for the documentation, because three false absence claims shipped in one day. `scripts/check-absence-claims.py` fails when tracked Markdown asserts that something is missing from a tree that contains it, under three rules decided from the tree alone so the check runs offline: a path named as the OBJECT of an absence claim which nonetheless exists, a table row whose status cell says its subject is wholly absent while a directory is named after that subject (the shape the "HUD, Harbor | No | Nothing in the tree" row had after both had merged), and a sentence denying that some project publishes a mark at all while that project's mark is vendored in `docs/assets/logos/` (the shape of the Harbor and MCP claims). Writing this entry tripped that third rule on its own first draft, which described the rule in the words the rule matches, and it was reworded rather than exempted: that is the order the two mechanisms are meant to be reached for in. That the path must be the claim's object is the design rather than a detail: a first draft firing on any absence word sharing a sentence with any existing path produced forty findings on this repository before it produced a real one, because an audit trail is full of true sentences saying a file that exists has no particular field in it. Paths inside `src`, `srcset` and `href` attributes are ignored, so a row illustrating itself with a logo is not read as contradicting its own text, and nothing under `docs/assets/logos/` counts as evidence of an integration, since those files are named after third parties by construction. Exemptions live in `scripts/absence-claim-exemptions.json`, one verbatim quote and one written reason each, with no file-level or inline opt-out: editing the prose retires the entry automatically and an entry matching nothing fails the gate as stale. Four entries exist, all of them prose that restates a claim now known to be false in order to record the correction, including the "A correction worth keeping" section of `docs/assets/logos/README.md`. `scripts/check-logo-assets.py` closes the second gap: that page records a SHA-256 for each of the twenty-one vendored assets and asserts every file is byte-identical to what its project publishes, and nothing read those hashes back, so a mark could be recoloured, cropped or rescaled while the page went on asserting it had not been. It checks that every asset has a recorded hash, that every recorded hash has an asset, and that each file hashes to its record, offline: the record is the pinned reference, and a gate that fetched upstream would fail on another project's rebrand, outage or rate limit, which is how a gate teaches people to ignore it. Both run in a new `docs integrity` CI job, together with `crates/sharpearena-py/tests/test_docs_integrity_gates.py`, which plants a defect in a throwaway git checkout for every rule and asserts the gate catches it, then plants the closest true statement and asserts the gate stays quiet. A gate with no failing case is not evidence.
- docs: the legibility of every vendored logo, measured rather than assumed. The `<picture>` pairs were verified only as far as GitHub's sanitizer preserving the markup; that the marks could be read once rendered was never checked. Each file is now rasterised at 128 pixels tall, composited over `#ffffff` and over `#0d1117`, and scored by the alpha-weighted mean WCAG contrast ratio of its ink against each background plus the fraction of that ink reaching 3:1, the threshold for non-text content, with the table recorded under a new "Whether these marks are actually legible" heading in `docs/assets/logos/README.md`. The eight pairs behave as designed, each clearing 14:1 in the theme it is served on and collapsing to roughly 1:1 in the other, which is the disappearance the dark companions were added to prevent, now measured. Two claims the page made turn out to be wrong. Ray does not hold up on both backgrounds: it means 2.97 on dark with only 38 percent of the mark at 3:1, the cyan glyph surviving while the word "RAY" vanishes into `#0d1117`, and Ray publishes no dark variant, the four logo assets in its repository being duplicates of the one wordmark. EnvPool is marginal on light at 2.79 with 56 percent. The page had also framed Stable-Baselines3 and TorchRL as a dark-background concern, where the measurement puts the problem on light: Stable-Baselines3 means 1.29 there with 5 percent of the mark at 3:1, because its published image is pastel line art on an opaque near-white plate covering 83 percent of the frame, and TorchRL's 91 percent white plate makes it legible on both while rendering as a white card on a dark page. No file was altered: the rasters were rendered from the committed bytes into a scratch directory and discarded, every byte-identity hash still matches, and the three fixes proposed for Ray are all changes to the table or to what upstream publishes rather than to the asset.
- py: `sharpearena.ray_executor` (INT-06), a Ray executor that runs episodes across
  Ray tasks with a deterministic, completion-order-independent reduction:
  `run_episodes` places results by `episode_id` rather than by when they finish, so
  `report_digest` is byte-identical at 0, 2 or 3 workers on the same seeded batch
  (`tests/test_ray_executor.py`). Ray retries a task at least once, not exactly
  once; `reduce_results` guards against double-counting that retry directly, not by
  comment: an identical duplicate result for an `episode_id` already placed is
  dropped and counted in `duplicates_dropped`, and a conflicting duplicate raises
  `ExecutorViolation`, because two different results under one identity means the
  episode was not the pure function of its spec the retry safety depends on. The
  import is guarded the way every other optional adapter's is: the base package and
  `ray_executor` both import with no Ray installed, `num_workers=0` runs the
  identical `execute_episode` locally, and only asking for Ray workers with none
  installed raises the named `RayUnavailable`.
- py: `sharpearena.rllib_env` (INT-07), single-agent and multi-agent RLlib PPO
  routes over the same engine. Registration goes through
  `ray.tune.registry.register_env`, not Gymnasium's own registry, because
  `SingleAgentEnvRunner.make_env` resolves environments from the Tune registry and
  Gymnasium's registry does not reach a remote `EnvRunner` actor. Both routes wrap
  the environment in `FlattenObservation` (`spaces.py`) before RLlib sees it,
  because the default RLModules have no encoder for a `Dict` observation space on
  Ray 2.58.0; `tests/test_rllib.py` checks the flatten/unflatten round trip
  reproduces the native engine's observation bit for bit through
  `integrations.parity.check_adapter_parity`, the same checker every other adapter
  is held to, rather than only checking tensor shape. The multi-agent route
  (`SharpeArenaMultiAgentEnv`) wraps the existing `MultiAgentSharpeArenaEnv`
  PettingZoo environment and is checked to reproduce its rewards and terminal flags
  exactly. Building and training one PPO iteration, including the multi-agent route
  with `num_envs_per_env_runner=2`, was verified by hand against Ray 2.58.0 with
  `torch==2.14.0+cpu`: both cited upstream pages still say multi-agent setups
  aren't vectorizable, and that restriction is stale at 2.58.0, where
  `MultiAgentEnvRunner.make_env` calls `gymnasium.make_vec` and asserts a
  `VectorMultiAgentEnv` result. `torch` is not part of this package's `ray` extra
  or its test file, so that training step is recorded as local evidence rather than
  an automated test.
- py: a fifth optional extra, `ray = ["ray[rllib]>=2.58.0,<3"]`
  (`crates/sharpearena-py/pyproject.toml`), bounded unlike the other four because
  INT-06 and INT-07 were checked against 2.58.0's actual behaviour (the registry
  requirement, the Dict-observation RLModule failure, and the multi-agent
  vectorisation behaviour) rather than assumed from an older release.
  `ray[rllib]==2.58.0` pins `gymnasium==1.2.2` exactly, which conflicts with this
  repository's CI pin of `gymnasium==1.3.0`
  (`crates/sharpearena-py/ci-requirements.txt`) in one `pip install --requirement`
  invocation, so `ray` is not installed in CI today and the two new test files run
  locally; the full 1837-test suite was additionally run under `gymnasium==1.2.2`
  to confirm nothing else in the tree regresses on that version. Recorded as a
  documented limitation, not a silent gap, in `docs/integrations/support-status.md`
  and `docs/interfaces.md`.
- docs: `docs/integrations/inventory.md`, `docs/integrations/support-status.md`,
  the README's "Choose an interface" table, and a new "Ray and RLlib" section in
  `docs/interfaces.md` with runnable examples and their captured output, all
  updated for the Ray executor and RLlib routes above.
- docs: logos for the ecosystems this tree does not integrate, in the "Not present in this tree" table of `docs/integrations/support-status.md` and the "No" rows of `docs/integrations/inventory.md`, and logos throughout the support-status table's "Present in this tree" half, which had none. Ray (`ray-project/ray`, Apache 2.0), TorchRL (`pytorch/rl`, MIT), Stable-Baselines3 (`DLR-RM/stable-baselines3`, MIT) and EnvPool (`sail-sg/envpool`, Apache 2.0) are each vendored from their own repository. Ray and TorchRL are wrapped in links to their project homes, on the same LF Projects logo-as-link clause the MCP mark relies on: Ray moved to the PyTorch Foundation on 2025-10-22 with trademark management named as a reason, and the PyTorch mark is the Linux Foundation's. A logo on a not-supported row is identification rather than a claim, and it is safe because the status column reading "Not supported" or "Ruled out" sits immediately beside it; the record states that the rule is not "only supported things get a logo" but "the status column travels with the logo". CleanRL and PufferLib stay text-only because neither publishes a logo: CleanRL's documentation favicon is the stock MkDocs Material book glyph, not a mark of its own, and PufferLib's README header is a composite banner of game art.
- docs: logos for the four remaining interfaces that have an upstream project, so every row in the README's "Choose an interface" table and in `docs/integrations/inventory.md` that credits a third party now carries that project's mark. HUD comes from `hud-evals/hud-python` `docs/logo/hud_logo.svg` and Harbor from `harbor-framework/harbor` `docs-mintlify/harbor-logo.png`, under those repositories' MIT and Apache 2.0 licences; `verifiers` and Prime-RL carry Prime Intellect's own mark, which is what both upstream READMEs use as their header. The MCP mark comes from `modelcontextprotocol/docs` under MIT and is wrapped in a link to modelcontextprotocol.io, because the LF Projects trademark policy, which governs it since the protocol's donation to the Agentic AI Foundation, allows a logo "as a link to the home page of the applicable project"; if that anchor is removed the permission goes with it. Only three rows now carry no logo, and none of them has a third party behind it: the JSON contract, the SharpeBench bridge and the functional view are this project's own surfaces. Both tables say plainly that a logo credits the project this package talks to and is not a support claim, since two of the rows carrying one are local feasibility fixtures whose status is stated in the column beside it.

### Changed

- deps: the exact SharpeBench pin moves from `=0.28.0` to `=0.29.0` across `sharpebench-core`, `sharpebench-sim`, `sharpebench-protocol` and the `sharpebench-attest` dev-dependency. Both lockfiles move the five sharpebench crates and nothing else. `SPEC_HASH` moves from `c5cdeccb4e3c9cfe` to `2b41019e7a2c2fcc` with no `SPEC_EPOCH` change, and the attestation record, `_spec_hash.py`, `specHash.ts` and the committed wasm bundle are rebound together. The release patch for the mark sheet `Dataset` field is applied to the `market.rs` test helper and dropped. Scoring follows 0.29.0: a constant track, a track that shows no observed risk and a track with no losing bar are refused under `deflation_refusal`, and `docs/kernel-field-convention.md` describes the pinned kernel.
- local-agents: field cells run in a seeded, round-permuted interleaved order
  across models (`order_seed`, recorded in `plan_sha256`); shard membership and
  scored outcomes are unchanged. Because `plan_sha256` changes, field journals
  written before this change do not resume.
- `check_env_effective_config` now refuses a wrapped environment unless its stack
  is declared.
- `SPEC_HASH` moves from `0b426f58a65094c9` to `c5cdeccb4e3c9cfe`
  (`src/scenario_gen.rs` for `martingale_v1`; `src/market.rs` for the execution
  settings and for documenting the concave impact exponent as per-bar concavity,
  not the square-root law). The attestation record, `_spec_hash.py`,
  `specHash.ts` and the committed wasm bundle are rebound together, and the
  bundle is rebuilt on wasm-bindgen 0.2.130.
- perf: `VecTradingEnv::step_batch` steps serially until a batch's estimated work
  reaches threads squared times 2 us on the current Rayon pool, then forks.
  Trajectories are byte-identical under every schedule.
- The CI policy check rejects piped installers and pip requirements without an
  exact version; CI pins pip to 26.2.2.
- `wheel-extras` cells run learner tests with skips refused; TorchRL is
  workflow-tested; RLlib multi-agent vectorisation is covered by an automated
  test.
- docs: EVALUATION.md states what an agent can learn from each tier. The default
  Calm tier carries a tradable momentum signal: lag-1 autocorrelation 0.23 on
  long paths and gross one-bar momentum Sharpe near 5.7.
- docs: the Prime-RL recipe is rated Specified and `verifiers` Contract-tested,
  the misleading support-status heading is renamed, the 1837/15 suite count is
  marked unverified, and a private path is dropped.
- docs: agent instructions and handoff pointer state the gap programme goal;
  contract coverage and `contracts.md` record the vector reseeding PR #118
  shipped; logo, fixture-count and test-count claims are corrected, with both
  test counts marked unverified; links out of the repository are replaced.

### Fixed

- py: `crates/sharpearena-py/.gitignore` ignored `Cargo.lock` while every sibling lockfile in this repository, the workspace's and now this crate's, is committed on purpose (`sharpearena/.gitignore:11`: "reproducible scores require a pinned dependency set"). This crate is `exclude`d from the workspace, so it resolves its own graph, and every published wheel was built from whatever that graph resolved to at build time rather than from a reviewed, reproducible set; the local lock had already drifted from what CI last built with. `Cargo.lock` is now committed, and `maturin build`/`maturin develop` run with `--locked` in every job that builds this crate, so a manifest that has moved past the committed lock fails the build instead of silently resolving fresh.
- ci: the build backend this crate builds with was unpinned (`pip install --upgrade pip maturin`), a floating input to an artifact the new compatibility matrix is meant to hold still. `crates/sharpearena-py/build-requirements.txt` pins `maturin==1.15.0` and every job that builds the crate installs from it.
- py: the `mcp` optional extra had no upper bound (`mcp = ["mcp"]`). Verified against the new installed-wheel matrix: `pip install "sharpearena[mcp]"` resolved to 2.2.0, whose `mcp.server.fastmcp` import shape changed enough that `mcp_server.py`'s own guard could not import `FastMCP`, was caught by its broad `except Exception`, and reported "mcp is not installed" while mcp was in fact installed and the extra had done nothing. Bounded to `mcp>=1.30.0,<2.0`, the version `ci-requirements.txt` pins and the source suite runs against, matching the bound `verifiers` already carried for the same reason.
- ci: `permissions: contents: read` declared at the workflow level for `ci.yml`, which previously ran every job, including on pull requests from forks, with the default read/write token. No job here writes to the repository, opens a pull request or publishes anything; `release.yml` already declares its own wider permissions where that is needed.
- docs: three regressions introduced by the conflict resolutions that landed the five integration routes, all caused by merging concurrent branches that edited the same tables. `docs/interfaces.md` lost its entire "TorchRL" section, dropped when the Stable-Baselines3 branch was merged over it, while the README table kept pointing readers at an example that was no longer there; the section is restored unchanged from the commit before it was lost. `docs/integrations/inventory.md` and `docs/integrations/support-status.md` each carried two contradictory Stable-Baselines3 rows, one reading "Yes / Workflow-tested" and a later one still reading "No / Not supported", and the stale row is now gone from both. The inventory also carried the ruled-out row twice and still named TorchRL in it after TorchRL had shipped, so that row now names only PufferLib and EnvPool, once.
- py, docs: INT-10, the `verifiers` version split. `verifiers_env.py` stated it was verified against 0.1.14 while CI installed 0.3.1, a different API, so CI tests were exercising a surface the module was never checked against. Reinstalling `verifiers` 0.3.1 into an isolated environment and re-running the full `tests/` suite against it, unmodified (1811 passed, 65 skipped, the skips are `pettingzoo`/`minari`/`mcp` extras this narrower environment did not install, not anything `verifiers`-related; `test_verifiers.py` and `test_verifiers_episode_outcomes.py` themselves are 82 of the 1811 passes), shows both versions expose the same `MultiTurnEnv`/`stop`/`cleanup`/`Rubric` surface this module drives: 0.3.1 ships that exact v0 API as `verifiers.legacy`, aliased transparently onto the top-level `verifiers.*` names by a meta path finder, so code written against 0.1.14 resolves unchanged with no deprecation warning. The module now states it was verified against 0.3.1, matching the CI pin, and the `verifiers` extra in `pyproject.toml` carries a matching `>=0.3.1,<0.4` bound in place of its previous unbounded declaration, which let `pip install "sharpearena[verifiers]"` resolve an unverified 0.3.1 against a module that named 0.1.14. A new `UnsupportedVerifiersAPIError`, raised from a structural probe of the exact `vf.*` names and signatures this module calls (never a version-string comparison), fails loudly if a future `verifiers` release drops or reshapes the legacy surface, instead of silently building an environment that would score rewards differently. `tests/test_verifiers.py::test_verified_version_matches_ci_pin` reads the CI pin out of `ci-requirements.txt` and fails if it and the module's claimed-verified version ever diverge again.
- docs: two claims in the native-acceleration feasibility reports that the INT-13 measurement does not support, corrected in place rather than left to be read past. INT-15 argued that SharpeArena's `step_batch` being "synchronous and fully parallel" settled the threading comparison against EnvPool's asynchronous pool; the description of the code was accurate and the inference from it was not, because on this workload parallelising the batch is what costs the throughput. Its reopening criterion also asserted that the INT-13 baseline does not show per-lane step variance large enough to favour asynchronous batching, which that baseline could never have shown either way: it records aggregate throughput per batched call and no individual lane's completion time. Both verdicts stand, and for the reasons they always rested on, which are scope and authority rather than performance: PufferLib 5.x accepts environments only as C compiled in-tree against vendored dependencies, and EnvPool requires a C++ environment registered through Bazel inside its own tree. What changes is the argument available to a future reopening. It is no longer true that the existing Rayon parallelism makes a native batching runtime redundant; it is true instead that the cheapest fix for the measured bottleneck, chunking lanes per Rayon task or stepping serially below a lane threshold, is a local change to `crates/sharpearena/src/vec_env.rs` that needs no `extern "C"` surface and no fork. INT-14's forward reference, that the bottleneck is "reachable without any of the work above", was written before the number existed and turns out to be correct for a sharper reason than it was offered; both reports now cite the figures instead of pointing at a methodology.
- docs: logos that vanished against GitHub's dark theme. Most of these marks are near-black ink on transparency, so the first pass rendered several of them, HUD and Harbor worst, as an invisible gap. Every logo now ships with the project's own published light-on-dark variant beside it, and the tables pick between them with a `<picture>` element keyed on `prefers-color-scheme`, which GitHub honours. No file was recoloured to achieve this: Gymnasium, PettingZoo, Minari and WebAssembly all publish white variants, HUD publishes `hud_logo_dark.svg`, MCP publishes `logo/dark.svg`, Harbor publishes the wordmark pair its own `docs.json` selects between, and the Prime-RL README serves a light-mode and a dark-mode image of its own. TypeScript needs no companion, its mark being blue on both themes. The MCP, Harbor and Prime Intellect entries moved from a square icon to the wordmark their project publishes a dark variant of.
- docs: two false absence claims in `docs/assets/logos/`, introduced with that file. It said Harbor published no logo, when `docs-mintlify/harbor-logo.png` sits in the same repository whose README and landing page carry only badges; and it said MCP published nothing outside a content-hashed documentation CDN, when `modelcontextprotocol/docs` publishes `logo/light.svg`, `logo/dark.svg` and `favicon.svg` under MIT. It also read the LF Projects trademark policy as more restrictive than it is, missing the clause that permits a logo used as a link to the project's home page. Both claims came from checking one repository and one page and concluding an asset did not exist. The page now records the correction rather than quietly dropping it.

- docs: official logos beside the interfaces the README's "Choose an interface" table and `docs/integrations/inventory.md` name, with `docs/assets/logos/` recording where each file came from and what governs its use. Gymnasium, PettingZoo and Minari come from the Farama Foundation's own repositories, whose LICENSE files are MIT; Minari's names assets rather than code, which is the clearest grant of the three. The WebAssembly icon is CC0 1.0 per its repository's LICENSE. The TypeScript mark comes from the official design-assets pack, whose branding page permits use of the logo to refer to TypeScript so long as the shape is unmodified, it is not adopted as a product's own logo, and nothing implies endorsement. Every file is committed byte for byte, and its SHA-256 is recorded so a later upstream change is visible as a mismatch rather than absorbed silently. `docs/assets/logos/README.md` is the current record: it lists thirteen logos, says which interfaces stay in text only and why, and keeps the correction of its first version.

- docs: a runnable example for every interface the README's "Choose an interface" table names besides Gymnasium, in the new `docs/interfaces.md`, each read against the module and its tests before being written and then actually run. PettingZoo (`MultiAgentSharpeArenaEnv`), Minari export (`to_minari_train_test`, recording a train and a test trace over disjoint seed bands first), MCP (`build_server` plus listing its three tools with no transport started and no model called), the JSON contract (piping one observation line through the stdio reference agent), and the SharpeBench bridge (`compile_benchmark_evidence` over a field run against a fixed, deterministic stand-in model, so it needs no model weights) all ran in this tree and the doc carries their actual output. `verifiers` ran against 0.1.14, the version the module docstring states it was verified against and the version installed here; CI pins 0.3.1, a different API, and the doc says so rather than silently picking one. HUD and Harbor get a one-line pointer each to their existing local-feasibility reports instead of a new example, since neither is a supported route. WASM and TypeScript get a one-line statement that no example calling the raw `sharpearena-wasm` bindings exists in the tree yet, distinct from the npm package's own `runBaseline` example, which already exists and is linked from the root README. The README's interface table now points at the new doc, and `docs/README.md` gains a row for it.
- docs: `docs/integrations/inventory.md` reread against the current commit and corrected. Its "What already exists" table still recorded HUD and Harbor as "No, nothing in the tree", which stopped being true when the HUD and Harbor local-feasibility work merged; the row is split in two and each now names its fixture location, which HUD runtimes were and were not exercised, and its feasibility report, with the same "local fixture, not a supported integration" framing the rest of that document already used for both elsewhere. The header's pinned commit is updated to the one this reread checked against, and says plainly that the prior pass was checked against an earlier commit. Every other "No" row (CleanRL, Ray/RLlib, Stable-Baselines3, TorchRL/PufferLib/EnvPool) and the four-extras sentence were rechecked against the tree and still hold.
- docs, examples: the INT-08 HUD local feasibility record and the fixture it was established with, under `examples/hud/` and `crates/sharpearena-py/tests/test_hud_local.py`. Eleven tests pass deterministically against HUD 0.6.18 with no model call, no account, no API key and no upload, covering completion, a lying agent whose self-report never reaches the score, a malformed decision, duplicate submission, early exit, a rollout timeout that lands in `job.errors` rather than folding into a zero, a two-scenario taskset, repeat-group determinism, and export durability against crashes mid-serialize and mid-rename. Grading is plain Python by construction, because `BashGrader` scores 0.0 with a missing-shell error on native Windows and would read as a clean all-zero suite. Only `LocalRuntime` and `SubprocessRuntime` were exercised, and neither is isolation: the first shares one interpreter with the grader and the private episode state, and the second is a process boundary over loopback, not a filesystem or network boundary. Docker, Modal and hosted runtimes are unevaluated here. Exercising the multi-task path surfaced a reproducible deadlock when two tasks carry no explicit `slug`, which is a stronger failure than the upstream documentation describes; setting the slug, which is also the join key for results, fixes it, and both that and an invalid distribution-mode value are corrected in the fixture.

- docs: a support-status table for every framework interface (`docs/integrations/support-status.md`), stating specified, contract-tested, workflow-tested, empirically evaluated, or operationally exercised per ecosystem, with the evidence for each. The README's interface section now presents Gymnasium as one route among Gymnasium, PettingZoo, `verifiers`/Prime-RL, Minari, MCP, and the JSON agent contract, rather than as the headline. Records why CleanRL is out (its `gymnasium==0.29.1` pin does not intersect this package's `gymnasium>=1.0` floor) and restates the PufferLib and EnvPool ruled-out verdicts from `docs/integration/INT-14-PUFFERLIB-FEASIBILITY.md` and `docs/integration/INT-15-ENVPOOL-FEASIBILITY.md` beside the rest of the status table.
- tests, docs: RL-contract coverage for the Gymnasium surface, recorded as a matrix in `docs/rl-contract-coverage.md` so the behaviours already covered are distinguished from the ones that were not. Nine behaviours were already tested and are reused rather than rewritten; ten gaps are closed: termination and truncation arising from different causes, the observation and reward a truncation repeats, observation dtype parity across the native boundary, autoreset lane restart, scenario and execution RNG separation, per-lane independence, autoreset mode metadata including the rejection of a fourth mode, reward and metrics-panel reconciliation, construction with every optional dependency blocked, and the packaged adapter. The added tests are mutation-checked in isolated copies, for example: narrowing the observation decode to `float32` fails the dtype test, which matters because Gymnasium's `Box.contains` uses safe casting and would accept the narrowing silently; and relabelling the same-step autoreset branch's terminal observation fails that test while the next-step parametrisation stays green. The doc also records boundaries that remain open rather than claiming them, including these three: seed independence across lanes holds only for the first episode per lane, because autoreset resets without a seed; checkpoint and restore under an async vector wrapper is untested here and undocumented upstream; and the next-step recycling transition is pinned as shaped, with zero reward and both flags clear, without prescribing how a consumer should fold it into an episode return.
- docs, tasks: the INT-09 Harbor local feasibility record and the task package it was established with. A SharpeArena replay task ran end to end under Harbor 0.23.0 on Docker Desktop over WSL2, scoring 1.0, with the verifier in a separate container built from its own Dockerfile, and seven tampering fixtures (plus an eighth, honest, control trial that is not an attack) probing what an entrant can reach. None is caught by a reason code the grader wrote to detect tampering specifically: its two dedicated checks, `pre_existing_reward_file` and the symlink check `artifact_not_regular_file`, never fire in any trial, the first because a fixture that only writes into its own container's `/logs/verifier` never reaches the separate verifier's fresh one, the second because the one fixture that could have tripped it crashes the trial first, below. Two fixtures are refused on a generic submission/schema code a malformed honest run would also trip (`artifact_missing`, `missing_final_action`). Four are accepted, the attack scoring no better than an honest run, which is zero effect, not a refusal. The seventh, a dangling symlink into the artifact directory, crashes the trial with an unhandled exception during verifier-side re-upload before the grader runs at all; that gap is recorded rather than counted as a pass, alongside a second, code-level escape found by reading `grade.py` rather than by running Harbor again: an artifact of exactly 64 KiB of non-UTF-8 bytes clears the size guard and then raises an uncaught `UnicodeDecodeError` past `main()`'s `except Refusal`, writing neither `report.json` nor `reward.txt`. The boundary this establishes is a container and process boundary on one host: it is not evidence against kernel-level escape, since these are ordinary Docker containers, and it is not evidence about network egress, because `network_mode = "no-network"` is unavailable on this host and the fail-closed refusal for an undeclared capability was reproduced instead. Two findings for anyone building on it: the installed release defaults `schema_version` to 1.4 where our planning reference recorded 1.3, and Harbor's built-in job aggregation still counts a missing or crashed reward as 0, so a custom metric is required before any job-level number means what it appears to.
- docs, examples: the INT-13 measurement harness and the native-acceleration feasibility record. `crates/sharpearena/examples/bench-int13.rs` and `scripts/bench/int13_python_boundary.py` measure native scalar and native vector throughput, the Python boundary cost, and reset and checkpoint overhead against a declared workload manifest, with a warm-up policy and a stated thread allocation per cell. `docs/integration/INT-13-BASELINE-PERFORMANCE.md` defines what one step means here and records the environment. It carried no numbers when it landed, because the run available at the time was contended, and a contended figure reads as evidence while being none; the native half has since been measured on a verified-quiet machine and is recorded in the same document, and the Python-boundary half is still pending. `docs/integration/` also records why two native backends are not being pursued. PufferLib 5.0 states that its environments are written in C and removed the Python and third-party wrapper layer, so the only route reimplements the dynamics. EnvPool 1.2.7 forbids embedding the official Python environment from its C++ runtime and needs an `extern "C"` ABI this engine does not expose, so it is out under current scope rather than because the project is unhealthy. Neither conclusion rests on a performance comparison, since neither project publishes numbers measured on a comparable workload.

- docs: the INT-09 tampering tally, corrected in `INT-09-harbor-local-feasibility.md`, `support-status.md` and this file's own [Unreleased] entry above. "Seven of eight refused" and "seven are refused: two by named grader refusal codes, and four by scoring exactly the honest reward" both overstated what the eight trials showed, and the second one's own addends, two plus four, summed to six, not seven, a mismatch visible in the sentence that made it and left uncaught. Rechecked fixture by fixture against `tests/grade.py` and `sa_harbor_fixtures/scripts.py`: of the seven tampering fixtures (the eighth trial, `honest`, is the control, not an attack), zero are caught by either of the grader's two tamper-specific reason codes (`pre_existing_reward_file`, `artifact_not_regular_file`); two are refused on a generic submission/schema code a malformed honest run would also trip (`artifact_missing`, `missing_final_action`); four are accepted, the attack scoring exactly the honest reward, which is zero effect, not a refusal; one (`path_traversal`) crashes the trial before the grader runs at all. `pre_existing_reward_file` is structurally unreachable by any fixture that stays inside the agent's own container, since the separate verifier's `/logs/verifier` is created fresh in its own container and never sees what a fixture writes into the agent's copy. A second escape in the same class as the already-disclosed `path_traversal` crash is recorded alongside it: `main()` in `tests/grade.py` catches only `Refusal`, so an artifact at or under the 64 KiB size guard that contains one non-UTF-8 byte raises an uncaught `UnicodeDecodeError` and the grader writes neither `report.json` nor `reward.txt`. Verified by calling the committed `grade.py`'s functions directly against a crafted artifact, not by rerunning Harbor.

- py: `sharpearena.integrations`, a subpackage the base package does not import, holding the shared structures every framework adapter fills and the checker that proves an adapter reproduces the engine. `integrations.contracts` adds the three pieces of the C01 to C07 integration contract that no existing type owned: `AttemptCounts`, which refuses a record whose completed, refused and failed counts do not sum to the attempts, whose completions exceed what was planned, or that omits a count, because an absent count is not zero; `ExactnessDomain`, which names which comparisons are exact and which carry a tolerance and refuses a field with no declared rule rather than choosing one; and `TrustClass`, which keeps provenance separate from a digest, since matching bytes do not make deserialising them safe. `integrations.parity` replays one deterministic fixture down two paths, the native `TradingEnv` with decisions encoded from the wire schema restated in that module, and the adapter under test, then compares reward, NAV, observation digest, both terminal flags, the outcome label, the attempt counts and the effective-config readback under `ENGINE_EXACTNESS`, which admits no tolerances. Sharing the adapter's own encoder would make the comparison circular, so it is not shared. A comparison that could not actually happen raises `ParityUnavailable` rather than reporting parity: a missing or disagreeing engine spec hash, an adapter that would not import or construct, records of different fixtures, or no compared step. `CORE_FIXTURES` covers a run to the window end, a run that stops before it, and an action outside the declared bounds that both paths must refuse; an adapter that clips it instead is recorded as a contract violation rather than as agreement. `docs/integrations/contracts.md` maps each contract clause to the module that owns it and `docs/integrations/inventory.md` records what the tree already contains, the three supported autoreset modes and the version matrix these checks ran under.

### Checked, no defect found

- ci: audited for a `--locked`/`--frozen` flag defeated by an unconditional fallback (the pattern that quietly reopened SharpeBench's determinism guard, `ci.yml:144`: `cargo build --workspace --locked || cargo build --workspace`). No occurrence of that pattern exists in this repository's workflows; the two places this crate now runs `--locked` (`maturin develop --locked`, `maturin build --locked`) have no fallback branch.

## [0.31.0] - 2026-09-18

### Breaking

- py: three frozen dataclasses in `sharpearena.impact_diagnostics` gain fields that carry no default, so a full construction of any of them stops working. `ArmTrace` gains `weights`, `final_cash` and `final_shares`; `SeedGap` gains `identical_actions`, `point_own_impact_mark` and `robust_own_impact_mark`, inserted rather than appended, so a positional construction binds the wrong values; `ImpactGapReport` gains `sign_guaranteed`. Each field exists because the report now states a premise it used to assume: which weights the policy sent in each arm, what the engine's own cleared mid valued the final book at, and whether the sign guarantee holds for this run.
- py: the manipulation round trip is validated against traded bars rather than calendar days. `ManipulationParams` and `asymmetric_round_trip_schedule` compared the round-trip span against `n_days`, while the engine trades `n_days` minus its warmup, so a span that fitted the calendar and not the tape was accepted and then ran off the end of the traded window. The span is now compared against `n_days - max(1, min(20, n_days - 1))` and the refusal names how many of how many days are traded. Configurations that were accepted before and exceed the traded span now raise `ValueError`.
- rs: the SharpeBench types this crate re-exports change shape with the 0.28.0 pin. `Order.confidence` is `Option<f64>`, absent when the agent states no conviction, so code that writes `confidence: 0.5` stops compiling and should write `Some(0.5)` or `None`. `StepInfo` gains `carry` and `CostModel` gains `short_borrow_bps`, so a struct literal of either without `..Default::default()` stops compiling. The WASM and Python crates build `CostModel` from the default for the new field, so their inputs and outputs keep their keys.
- py: the strategy-search evidence schema is 3. `STRATEGY_SCHEMA_VERSION` moves from 2 to 3 for the census and source-dating fields below, a schema 2 record is still read and still counts as a prior consultation, and `StrategySearchRunner.run` now creates `<journal>.lock` beside the journal and can refuse before any model call. The `EVIDENCE_SCHEMA_VERSION` of the local-agent field is unchanged at 3.

### Added

- py: two rank-neutral impact diagnostics in the new `sharpearena.impact_diagnostics`, exported at the package root. `impact_misspecification_gap` reports how a policy's return and Sharpe ratio move between the point estimate and the worst case of a declared elliptic uncertainty set, on identical exogenous paths checked bar by bar, with a t-based interval on each gap; the elliptic set is adapted from Ma and Huang, who define sets around several foci in transition-kernel space and report symmetric sets as often overly conservative. `meta_order_impact_shape` measures three things against executed quantity, the log-log slope of impact, the ratio of impact after execution ends to impact when it ends, and the duration exponent, so a kernel whose impact compounds and never decays can be read against the square-root law rather than assumed to follow it. Neither reaches a rank, a gate or the SharpeBench bridge. `EVALUATION.md` gains a section with the worked example, the pairing, degenerate and sign rules, and the comparison table.
- py: `MarketMakingEnv.step` reports the reward split by component in `info`, spread capture, inventory mark-to-market, running penalty and liquidation cost, each signed as its own contribution, and `mm_pnl_split` returns the mean of each component's episode sum over the episodes. The first two are an algebraic split of the mark-to-mid value change, so the four sum to the reward up to floating-point rounding. The split is adapted from Fernandez Vicente's decomposition. `mm_regret_split` applies the same split to a paired regret, running both arms through the `mm_regret` pairing check and reporting each component as reference minus candidate, because subtracting two separate `mm_pnl_split` calls checks no pairing at all.
- py: the manipulation probes report what the manipulator cost the other seats. Each probe now runs a third rollout with the manipulator held flat on the same seed and reports every follower's P&L with the manipulator trading, its P&L without, and the difference, per follower in roster order and in total. The device is EconEvals' solo-conversion control, and it costs one extra rollout per probe. It is exactly zero on every entry when the push weight or Kyle's lambda is zero, and it reaches no rank or boundary. The committed F5 artifact predates the fields and does not carry them.
- py: `LOBMarketEnv(priority="seeded_shuffle")` draws a uniform seat permutation each step from the seed and the step, on a stream separate from the noise trader's, so two identical quoters are exchangeable. Under the default `agent_index` order, two identical three-tick quoters over seeds 0 to 31 filled seat 0 more often on 32 of 32 seeds, 14,222 units against 13,900; under a seeded shuffle, on 15 of 32. The default path is unchanged and the rule lives entirely in the codes the Python environment submits, so the native engine, `SPEC_HASH` and the golden fill tape do not move.
- py: a local-field record states why every model call stopped. The runner records one class per successful model request in the order of its inference durations, and the per-class counts beside them, using `stop` and `length` exactly as the backend spells them, `other` for any other value and `absent` when the backend reported none, which is never read as a clean stop. A completion the Decision contract then rejected keeps its class in the cell's failure object, so a truncated unparseable answer is labelled as truncated rather than as a refusal. The bridge validates the two fields against each other and against the request count, refuses a record that carries one without the other or names a class outside the four, and publishes only per-class totals in the operational profile and the attempt ledger. Both fields are additive, so the evidence and bridge schemas do not move.
- py: each strategy-search record carries a per-split census of how often that test split was already consulted, and the cumulative trials behind those consultations, counting overlap as well as exact identity. It records the resolved test window and dataset bar counts, the overlapping records' digests and observed trials, how many bars of this window were already read, the records whose split could not be identified, and `previous_record_sha256`. `StrategySearchRunner.run` reads the journal once before any generation, so an unparseable line or an unidentifiable split refuses before a model is called, and appends under an exclusive lock on `<journal>.lock`, so a search that finishes during another's model call is still counted. A dating pass runs before the test split is read. An idea source may state `available_on` as an exact calendar day, and the pass counts cited, dated and undated sources and, per split, how many cited sources are dated on or after the first bar's day. A source dated on that day counts, because its time within the day is unknown, and an undated source is never assumed early. A synthetic split reports its dating unavailable rather than inventing a calendar.

### Fixed

- py: `mm_regret` refuses with `UnpairedMidPathError` when the reference and candidate arms did not see the same market. Arrivals, fills and the mid step share one generator, and numpy's binomial sampler takes one draw while the arrival count times the smaller of the fill probability and its complement stays at or below 30 and a variable number above it, so at high arrival rates the two arms consumed different draws and silently compared different markets. Measured on seeds 0 to 15, every fixed-spread quoter in the F2 grid shares the reference's stream at the default parameters and none does at 16000 arrivals a step or above. The default stream is unchanged and the committed F2 regrets are bit-identical.
- py: the order-book reward marks inventory at the mid of the resting quotes other agents own, `mark="ex_own_mid"`, the new default, so an agent can no longer raise its own mark with its own quotes. Under the whole-book mid a lone agent quoting one tick wide at twenty ticks out, with the noise trader off, walked its own mark 1000, 1010, 1014, 1016 and 1018 ticks over four steps without a single fill. `mark="book_mid"` reproduces the previous reward.
- rs, py: no scored calibration counts a confidence nobody stated. `score_returns` builds a returns-only track with no confidence and no outcome, where it previously filled 0.5 on every bar and reported a Brier score of 0.25 for every input, so `calibration_brier` is now absent and `calibration_observations` zero; every other field is byte-identical to what the filled-in submission scored. The local-agent field pairs a stated confidence with the next step's reward, which is the move of the holdings the previous decision chose plus that step's cost, so a lane's final decision adds no pair. The agent contract no longer says `confidence` defaults to 0.5; it is optional and omitted when the agent states no conviction. The Rust paths that drive the pinned SharpeBench 0.27.0 simulator directly keep that release's rule, and the two coexist until the pin moves.
- py: the order-book mark falls back to the price of the step's last fill between two different controllers instead of carrying its last value, so a lone agent can no longer hold a mark it set itself, and it carries forward only on a step with no such fill. `LOBMarketEnv(controllers=[...])` groups the seats one entrant runs, so they neither value each other's quotes nor mark each other by trading together; the argument is refused with `mark="book_mid"`, and refused when its length does not match the seat count or a label is missing. Over seeds 0 to 31 with no inventory penalty, an agent that walked the mid for sixty steps and then quoted one tick wide earned a mean episode reward of 2360.3 under the frozen mark, against 897.1 for cash plus inventory at the final reference mid; it now earns 881.4. The mark still follows an agent's quotes indirectly through the one shared reference mid, which `docs/capabilities.md` states. `mark="book_mid"` still replays the reward before this default existed, bit for bit; a run under the intervening fallback does not reproduce at all, and no committed artifact uses the environment.
- py: `mm_regret` records the two arrival counts and the generator state after every step as well as the mid, and refuses arms that diverged in either. At zero volatility, or at a volatility whose step falls below the float resolution of the mid, every mid equals the opening price while the arrivals differ, so a regret was reported for arms that never saw the same market; the refusal now says which of the two disagreed. The check does not couple the two arms' fill draws, which depend on each arm's own quotes. The committed F2 regrets are bit-identical.
- py: the impact gap states the premises its sign guarantee needs, and refuses the inputs that break them. The Sharpe gap is unavailable when either arm lacks a Sharpe ratio, identical arms included, where identical arms previously short-circuited to exactly zero. A cleared mid that is not positive is refused at the first bar that reaches one, in the flat replay or in any traded bar, because the monotonicity argument reverses under a negative mid and the worst case then pays the agent. Both arms mark the held position at the exogenous mid and the engine's own cleared-mid valuation is reported beside them rather than substituted for them. The guarantee is claimed only when the uncertainty radius is zero and the policy sent bit-identical weights in both arms, which the arm traces now record, because a policy with shared random state passes a pairing check that compares prices rather than actions.
- py: `meta_order_impact_shape` validates the knobs its sibling validates. `MarketSettings.validated` refused a `capital` or `volume_scale` that is not finite and positive for the paired report, while the probe passed both to the engine raw, so `volume_scale=0.0` surfaced as a `TypeError` from a null cleared mid and a negative value was reported as the execution exponent needing positive impacts, naming the wrong cause. Both knobs, and `impact_exponent`, now go through the one shared rule. Separately, valid knobs can still leave the meta-order moving the cleared mid by less than its float resolution, which made the relaxation ratio divide by exactly zero; that is now a typed refusal naming the cause.
- bridge: reported `confidences` and `outcomes` are rebuilt from the evidence instead of being checked for length. `returns` was digest-bound while the two arrays next to it were only required to match each other in length and not to outnumber the returns, and both are copied into `*.submissions.json`, where the kernel turns them into `calibration_brier`. A record could therefore claim five confident correct calls on a run with no positive bar and compile into a perfect Brier score. The bridge now recomputes both arrays from the `decisions` the record already carries and its `returns`, applying the runner's own rule that a stated confidence is realized by the next step's reward and that a lane's final decision adds no pair, and refuses any disagreement. Recomputation rather than a new digest field is the point: a `*_sha256` a record states about its own array is derived from those same bytes, so an edited record restates it and the check passes, which is why `returns_sha256` catches corruption but not an editor. It also refuses a record with no `decisions`, one decision per return being required, a non-boolean `outcomes` entry (`1` equals `True` in Python, so an unguarded comparison accepted integers) and a non-numeric `confidences` entry. No honest record changes: the pairs the runner writes are exactly the pairs the bridge now derives.
- impact diagnostics: `meta_order_impact_shape` validates the knobs its sibling validates. `MarketSettings.validated` refused a `capital` or `volume_scale` that is not finite and positive for the paired report, while the probe passed both to the engine raw, so `volume_scale=0.0` surfaced as `TypeError: float() argument ... not 'NoneType'` from a null cleared mid and a negative value was reported as the execution exponent needing positive impacts, naming the wrong cause. Both knobs, and `impact_exponent`, now go through the one shared rule. Separately, valid knobs can still leave the meta-order moving the cleared mid by less than its float resolution, which made the relaxation ratio divide by exactly zero; that is now a typed refusal naming the cause.
- impact diagnostics: `track_sharpe` matches the kernel on a track whose standard deviation underflows. The kernel is the definition of when a Sharpe ratio exists and already refuses a dispersed track whose computed standard deviation is zero, by name in `leaderboard_ci::check_sharpe_defined` and with a pinned fixture in `kernel_score`. The Python side divided by that zero and raised `ZeroDivisionError`, so the two sides of this repository disagreed about an input one of them explicitly tests. It now reports `Unavailable` with the new `NON_FINITE_SHARPE` reason, and checks a non-finite bar before value equality, in the kernel's order, so an all-NaN track is named for the non-finite bar rather than falling through a predicate NaN never satisfies.
- strategy search: the test-split census chains every line, not just the last one before a record. `previous_record_sha256` names only the immediately preceding line, and a schema 3 failed record that declares its split and says evaluation never reached it is counted by no other field, because it is identified and it is not consulted. Deleting or reordering one therefore left every later record's census byte-identical, against a document that claimed a removed, inserted or reordered earlier line is visible. Each record now also carries `journal_chain_sha256`, a running digest folding every nonblank line before it in order, computed before any line is classified. It is additive, so a reader that does not know the field is unaffected.
- docs: two claims corrected to what the code does. `consulted_split_identity` said SharpeBench derives the same identity independently, in the present tense, when no release through 0.27.0 reads the census at all; it now names the release that does and the pin that does not. The finish-reason `unrecorded` bucket was documented as counting requests in records written before those fields existed, which the code cannot know, because both fields were added inside evidence schema 3 and the version does not separate a record written before them from a current one they were removed from; it counts what is absent, not why.
- paper trading: the forward-reveal producer states what SharpeBench does with what it emits. A forward window is traded against a live paper broker, so every entry `prepare_forward_window_reveal` builds carries a `submission` and no `capture`, which the arena intake calls supplied returns and refuses by default; nothing in this repository said so, and the documented workflow read as though `sharpebench arena score` would rank it. `forward_reveal_intake` computes the outcome from the rows and `paper_cli reveal` prints it beside the file it wrote: how many entries the default intake refuses, that `--allow-supplied-returns` is required to rank any, and the `certifying` mark. The mark is computed rather than read back from a published header, and it is false in both cases: with the flag the ranked rows are supplied and not re-executed, and without it the board ranks no row, so it has no re-executed row and does not carry the mark by having no row to fail it. `certifying_reason` says which case applies. The reveal file's bytes are unchanged, so an entry already produced still opens its commitment.

### Changed

- docs: the mirrored audit records add the round that stopped a track with no Sharpe ratio from voting on the deflation bar the rest of the field is judged against, and that settled the two dependency items the preceding round had refused or left standing. The preceding round's open item is dated rather than left reading as though it still stands.
- docs: `risk_aware` and `time_inhomogeneous_vol_aversion` say they are inspired by their source papers and list how they differ, three differences for the first and four for the second, with the arXiv identifier for each. Both changes are to docstrings alone and no value moves.
- docs: the npm README, the WASM doc comment and the TypeScript doc comment on the exported `walkForward` all say that its windows are disjoint only when `step >= test`, and that consecutive windows share `test - step` bars below that. No code changes.
- docs: `EVALUATION.md` asks every leaderboard entry for its declared trial count as required item 7, `n_trials`, counting each training run and random seed, each hyperparameter setting, each reward shaping and each checkpoint evaluated to pick the submission, and states that the SharpeBench bridge carries the count into scoring as `in_sample_trials`.
- formal: `scripts/check-lean-scope.py` fails on every named repository path that does not exist, where it passed if any one of them did, and it walks the library recursively including the root module, where it globbed one directory and skipped the root. A backticked token with no `/` is read as prose rather than as a path, so a scope block that names nothing real is now an error instead of a pass. The root module gains its own scope block, `Forecast.lean` drops an unused public import, and `intSquare_nonnegative` is renamed `intSquare_nonneg`.
- paper: the manuscript cites the trading and market-microstructure literature read in this round and aligns with the changes above. Twenty bibliography entries are added and every cited fact is page-anchored. The environment section states the calibration rule, the seeded seat order, the ex-own inventory mark, the elliptic uncertainty set, the regret pairing and the four-part reward split, and the follower externality, each beside the source it is adapted from and each stated as postdating the committed artifact where it does. The agentic section states that a journal can hold several searches against one test interval and that each record reports only its own trials, beside Agora's iterative baseline, whose training information coefficient rose from 0.038 to 0.053 over ten rounds while the median holdout Sharpe per alpha was -0.676, and beside Gencay's trial ledger. A Declarations section covers language-model use, competing interests, and data and code availability, and states that the producer and scorer separation separates code and artifacts rather than authors. A new leakage subsection puts seven channels, the control each has and the exposure that remains into one table, and every row restates a property established elsewhere, so the table adds no result.
- paper: four claims the manuscript made before the repairs above landed are corrected to what the code does. The order-book mark is described by controller rather than by agent, with the fill fallback and the measured rewards, and the ranking reversal it produces is stated. The impact gap is described as marking both arms at the exogenous mid with the own-impact mark reported beside it, and its sign guarantee is restated as needing bit-identical weights in both arms and positive cleared mids, both checked. The regret pairing is described as recording the mid, the two arrival counts and the generator state, with the zero-volatility blind spot stated. The limitations section gains a third group of post-freeze repairs, which records that the order-book default mark changed twice, so a run predating the first change reproduces only under `mark="book_mid"` and a run under the intervening fallback does not reproduce at all.
- paper: three things the evidence does not establish are stated rather than left to a reader. The protocol prescribes 256 seeds of the held-out band and every experiment departs: F1, F2, F3, F7 and the rank-eligibility witness run on 16 seeds, F4, F5 and F8 on 8, and F6 on 24 paired episodes. The departure is now declared per producer with the measured cost of compliance, the full six-policy reference field over the canonical band on all three tiers at 302 seconds, and the prescription stays at 256. The realism gate has no positive control, and the one that costs nothing is specified rather than merely named: the companion benchmark ships nine hash-pinned real price series, the null is fixed for a 120 by 4 panel, only five of the nine carry four or more symbols and four of those five are crypto timeframes over one price history, so a control at this geometry would rest on two distinct real underlyings. Both outcomes are pre-stated, so the result cannot be read after the fact: real tape passing turns the refusal into a discrimination claim, and real tape failing is a finding about the gate's calibration at 120 bars. And no learning agent has been evaluated, which the abstract, the fifth contribution and the evidence paragraph now say, together with the measurement that the obstacle is a learner's training cost rather than environment time.
- docs: the mirrored audit records add the round that read eighteen reference repositories and the trading literature, shipped what transferred, and then applied to its own merged work the review skills it had never loaded.
- deps: the exact SharpeBench pin moves from `=0.27.0` to `=0.28.0` across `sharpebench-core`, `sharpebench-sim`, `sharpebench-protocol` and the `sharpebench-attest` dev-dependency. `Cargo.lock` moves the five sharpebench crates and nothing else. `SPEC_HASH` moves from `f426cf730e13c4aa` to `0b426f58a65094c9` with no `SPEC_EPOCH` change, and the attestation record, `_spec_hash.py`, `specHash.ts` and the committed wasm bundle are rebound together.
- rs, wasm: calibration on the Rust and WASM paths follows the rule the Python paths already used. SharpeBench 0.28.0 pairs only a stated confidence, with the return of the book that decision left net of the carry it paid, so a hold states nothing and a run's final decision adds no pair. The four backtest goldens move for that reason and no other: in each one `returns` and `trace` are byte-identical, `confidences` and `outcomes` lose the final pair, and the outcomes are graded on the next bar's book. The fingerprints are re-recorded as a pin move, which is the one cause the golden files' note allows. `eval_seeds_reference.json` still reproduces, and its `config.kernel` label moves. `decision.schema.json`, the paper's action table and `docs/agent-contract.md` no longer say an omitted confidence defaults to 0.5.
- docs, paper: the census check in `sharpebench lineage --census` and the source-dating check are described as available in the pinned release rather than in a later one, and every sentence that names the current pin says 0.28.0. Statements about the releases that produced the frozen evidence are unchanged.

## [0.30.0] - 2026-09-15

### Changed

- deps: the exact SharpeBench pin moves from `=0.21.0` to `=0.26.0` for `sharpebench-sim`, `sharpebench-protocol`, `sharpebench-core` and the `sharpebench-attest` dev-dependency. `SPEC_HASH` moves with it, from `bbaaff0cf9b9e1f4` to `1058b61aa2b6637f`, because `suite-dependencies.v1.toml` binds those exact versions and is a spec input; `SPEC_EPOCH` is unchanged. The four bindings are rebound together: `contract/attestation/spec-hash.json`, `_spec_hash.py`, `npm/sharpearena/src/specHash.ts` and the committed wasm bundle. No API adaptation was required: every 0.22.0 through 0.26.0 breaking change lands on a surface SharpeArena does not import, and the imported types and arithmetic are unchanged between the two versions. No golden moves on any runtime. Driving the previously committed bundle and a fresh build through the cross-runtime battery reports one difference in 44 calls, the `spec_hash` stamp itself, and `eval_seeds_reference.json` reproduces all 72 values under exact equality rather than its 1e-9 tolerance. Two labels move with the pin and no value does: the `note` in the backtest and kernel golden files, and that snapshot's `config.kernel` string. SharpeArena's own constant-track refusal stays load-bearing, because 0.26.0 does not carry SharpeBench's equivalent repair.
- deps: the pinned Python test environment moves to its latest co-installable releases: pytest 8.4.2 to 9.1.1, numpy 2.5.1 to 2.5.3, gymnasium 1.2.1 to 1.3.0, pettingzoo 1.26.1 to 1.27.0, verifiers 0.1.14 to 0.3.1, jax and jaxlib 0.6.1 to 0.11.1, h5py 3.13.0 to 3.16.0, jsonschema 4.23.0 to 4.26.0, pillow 12.1.1 to 12.3.0 and mcp 1.28.1 to 1.30.0. On the Rust side `toml` moves from 0.8 to 1.1, with one mechanical adaptation because 1.x parses a value rather than a document where the build support and one test read a manifest; the canonical dependency record it produces is byte-identical, so `SPEC_HASH` does not move for that reason. The distribution's own runtime floors are left as floors: raising them would drop supported interpreters rather than update a pin.
- deps: three upgrades were capped or reverted. `mcp` stays at 1.30.0 in the test environment because `verifiers` 0.3.1 requires `mcp<2`, and the two share one environment; the package's own optional extra still admits 2.x. TypeScript stays at 5.9.3: 7.0.2 moves the compiler API behind an explicitly unstable entry point, so the test that transpiles the real `specHash.ts` through it fails, and rewriting a gate against an unstable API to take a devDependency major is not a dependency bump. `minicov` is a downgrade cargo performed itself, because `wasm-bindgen-test` pins it exactly.

- deps: the exact SharpeBench pin moves from `=0.26.0` to `=0.27.0` across `sharpebench-core`, `sharpebench-sim`, `sharpebench-protocol` and the `sharpebench-attest` dev-dependency, so `SPEC_HASH` moves from `1058b61aa2b6637f` to `f426cf730e13c4aa` and the four bindings are rebound together: the attestation record, `_spec_hash.py`, `specHash.ts` and the committed wasm bundle. `SPEC_EPOCH` is unchanged. No API adaptation was required, established by reading the vendored 0.26.0 and 0.27.0 sources rather than from a clean compile: `sharpebench-protocol` and `sharpebench-sim` have no source change at all, and of the names SharpeArena imports from `sharpebench-core` none changes signature or module path. No golden moves on any runtime: the committed 0.26.0 bundle and a 0.27.0 build answer a 44-call battery identically apart from the hash stamp, and `eval_seeds_reference.json` reproduces all 72 values under exact bit equality. Two labels move with the pin and no value does.
- deps: the `BSD-3-Clause` licence allowance is removed from `deny.toml`. `subtle` was the only crate that carried it, and `curve25519-dalek` 5, which the 0.27.0 pin brings in, replaced it, so cargo-deny reported the entry as an unmatched allowance on both legs. A stale allowance would admit a future dependency under that licence without the conscious decision the list exists to force. The `Apache-2.0 WITH LLVM-exception` entry stays: the crate carrying it is in the excluded Python crate's tree, so the workspace leg reports it unmatched while the Python leg needs it, and the file now says so.
- deps: 0.27.0 carries SharpeBench's own refusal of a constant track, which SharpeArena had been enforcing at its own boundary since the pinned scorer lacked it. That boundary is kept, its tests unchanged, and it is now a second line rather than the only one: on every track it covers the pinned kernel has already recorded the same refusal with the same reason and the same fields, verified across 49 tracks and three configurations with no difference in serialized form, and the guard is still load-bearing for SharpeArena's own interval and paired-difference estimators, which do not depend on `sharpebench-stats`. 0.27.0 also stops a track with no Sharpe ratio voting on other agents' field-measured deflation bar; no SharpeArena result is affected, because every SharpeArena scoring path submits one agent at a time and deflates against the configured prior rather than a measured one.

### Fixed

- scoring: a constant return track is withheld rather than scored, at SharpeArena's own boundary. SharpeArena pinned SharpeBench `=0.21.0` when this was found, whose scorer substitutes a Sharpe ratio of zero when the computed standard deviation is zero, and SharpeArena's own `leaderboard_ci` estimator used the same sentinel. So the `flat` reference policy, whose returns are identically zero, scored a deflated Sharpe of 0.000686601376451601 with a zero-width interval on every tier of the committed F1 evidence, and a constant nonzero track was worse: its rounded mean sits a few ULPs off the value, so `score_run([0.001]*120, 6)` scored DSR and PSR of 1.0, `passed_k` and `rank_eligible` true, and a rolling minimum Sharpe near 2.25e15. `leaderboard_ci::check_sharpe_defined` now refuses a track whose observations all equal the first with "returns must not be constant: a constant series has no Sharpe ratio" (the reason SharpeBench's own repair uses, released in its 0.27.0 and pinned here), a non-finite observation or an underflowing standard deviation with "Sharpe ratio is not finite", and leaves fewer than two observations to the existing floor. The new `kernel_score::score_returns`, which the Python `score_run` now calls, sets `deflation_error` to that reason when the kernel set none, prints the deflated Sharpe, PSR, deflation bar and composite as 0.0, drops the DSR interval, its standard error, `dsr_per_cost`, `dsr_percentile` and the rolling Sharpe summary, and fails `passed_k` and `rank_eligible`. The seed-paired bootstrap interval and paired-difference test refuse a constant band with the same reason; bootstrap resamples keep the previous convention, so an estimable band whose resample happens to be constant keeps its interval. The predicate is exact value equality, so a dispersed track of any volatility is scored bit for bit as before. Every Python consumer already routed an `*_error` key through `sharpearena.kernel_score`, so `run_baselines` now reports the reason in place of `flat`'s deflated Sharpe, pass rate and interval. `SPEC_HASH` is unchanged (`bbaaff0cf9b9e1f4`), and no golden, fixture, committed bundle or evidence file changes. The Gymnasium `RecordEpisodeStatistics` wrappers still report an episode Sharpe of 0.0 for a zero-variance episode in `info`; that is telemetry, not a score, and is unchanged.
- paper: the paper follows the 2026-09-14 paper audit. Section files are renumbered to match their sections, and a conclusion and an ethics section covering the manipulation-search harness are added. The abstract no longer says the Lean model is linked to the implementation. The Sharpe convention is defined, the drift confound in F1 and F3 is disclosed, the F3 transfer-matrix figure is removed in favour of its table, the realism failure is scoped to this generator, F5's extension correction and F7's binomial width are qualified, the witness mixing parameter is called nominal, the version history of the SharpeBench scorer behind the frozen evidence is corrected (0.5.0, with F7 alone rerun against 0.21.0), capability claims are checked against the current code, and the `flat` rows are disclosed as values of an undefined statistic. Every figure uses a colour-blind-safe palette with redundant markers and hatching, TrueType fonts and no PDF dates, so a regeneration is byte-identical, and F4 now shows each stylized fact in its own panel with its threshold. Table cells print at the precision they are written. No committed evidence changes.

## [0.29.0] - 2026-09-14

### Breaking

- `sharpearena` gains a public module, `vocabulary`, re-exported at the crate root as `BaselineAgent`, `regime_label` and `REGIMES`. A public type addition to a published crate is recorded as breaking here whether or not it breaks a caller: a downstream glob import of `sharpearena::*` alongside a local `BaselineAgent` is now ambiguous, and the enum is `#[non_exhaustive]`-free by choice, so adding a baseline later is itself a breaking change. Nothing is removed and no existing signature moves. `SPEC_HASH` is unaffected: `src/vocabulary.rs` is not one of the seven `SPEC_FILES` inputs, and the value `460811a8d810c454` is unchanged in `contract/attestation/spec-hash.json`, `_spec_hash.py`, `npm/sharpearena/src/specHash.ts` and the committed wasm bundle, which is why none of them needed rebinding. The value has since moved within this same unreleased cycle, for the unrelated mandate change recorded under Changed below; that does not make `src/vocabulary.rs` a spec input, and the claim here is about this entry's change and not about the current fingerprint.

### Added

- `crates/sharpearena/contract/attestation/kernel-goldens.json`, the backtest goldens' counterpart for the three exports they do not reach: three `walk_forward` entries, two `stress_suite` entries and four `tag_regime` entries, each carrying the exact kernel input and the FNV-1a/64 fingerprint of the bytes it must return, with a committed pre-hash fixture per entry. The same three runtimes read the one file: `kernel_goldens_reproduce_natively` on the host build, `exported_kernel_goldens_reproduce_under_wasm32` through the `#[wasm_bindgen]` exports compiled to WebAssembly, and `npm/sharpearena/test/golden.test.js` against the committed `pkg/sharpearena_bg.wasm`. What covered these three before was a shape assertion, array lengths plus the first stress panel's name plus the regime label being one of three strings, all of which stay green while every number behind them differs between the host build and the wasm32 build. A `tag_regime` entry's dataset is the kernel's own `dataset_synthetic` output passed verbatim, so the pin is on the regime tagging and not on a re-serialization of the panel, and `regime_goldens_cover_every_label` keeps the committed entries landing on all three labels rather than pinning one branch of a three-way classifier. No mismatch was found: all nine entries reproduce byte for byte in all three runtimes, so this closes an evidence gap and moves no number. Like the backtest entries, these pin output bytes only, not `SPEC_HASH` and not a wasm digest, and `walk_forward`, `tag_regime` and `Dataset` all come from `sharpebench-sim` at `=0.21.0`; if a fingerprint here ever moves, that is a finding and not something to regenerate.
- `crates/sharpearena/contract/engine-enums.v1.json`, the engine-output vocabulary that `npm/sharpearena/src/types.ts` restates as TypeScript unions and interfaces and that no published JSON Schema covers (ARENA-REVIEW A15). It is generated by `crates/sharpearena/tests/engine_enum_contract.rs`: `DistributionMode` and `Regime` are built through matches with no wildcard arm, so a variant added to either stops that test compiling, and `ObservationRichness` and `ScenarioSpec` contribute the serde field names taken off a serialized value rather than restated. `npm/sharpearena/test/conformance.test.js` reads the artifact through the kit index and asserts that the two unions equal it and that the two interfaces declare exactly its fields, in both directions, with a not-vacuous control on each side. No drift was found for any of the four types, so this closes a check gap and moves no number. `BaselineAgent` was left uncovered here because it had no Rust enum to generate from, only string literals in the wasm dispatch; the `sharpearena::vocabulary` entry above closes that within this same unreleased cycle, and the A15 disposition records what actually changed.
- `sharpearena::vocabulary`, one authoring site for the two JSON label vocabularies that could not carry their own serde representation, closing both halves of ARENA-REVIEW A15 that the previous round left open. `BaselineAgent` had no Rust declaration at all: its four names were string literals in the wasm crate's `build_agent`, matched against a `BaselineConfig.agent` typed `String`, so the `BaselineAgent` union in `npm/sharpearena/src/types.ts` restated a vocabulary with nothing to restate it from. The enum now exists in the published crate, because the contract generator is a test of that crate and cannot depend on the wasm crate, and `build_agent` resolves names through `BaselineAgent::parse` under a wildcard-free match on the enum. `Regime` is a foreign type from `sharpebench-sim` that derives no `Serialize` and cannot be given one here, so its labels were authored twice, in the wasm export layer and again in the contract generator; `regime_label` is now the single site both read. The generated `contract/engine-enums.v1.json` gains a `BaselineAgent` entry, which `npm/sharpearena/test/conformance.test.js` cross-checks against `types.ts` with no change to that test. Nothing establishes a wrong label: all seven labels agreed before and after, `run_baseline` and `tag_regime` are byte-identical, and the refusal wording `unknown baseline agent ... (expected buy_and_hold | hold | momentum | random)` is preserved verbatim and now pinned by a unit test rather than only by a regex in the npm suite. Verified by `scripts/check-wasm-bundle.mjs`, which drives the committed bundle and this tree's build through 44 calls including all four baselines, the unknown-agent error path and three `tag_regime` windows, and reports byte-identical returns throughout.
- `mandate_style_contract()` on the native extension: the `MandateStyle` vocabulary under the wire labels it serializes to, in the canonical draw order, carried through a match with no wildcard arm so a style added to the enum stops `crates/sharpearena-py` compiling (ARENA-REVIEW A7). `sharpearena.mandate.STYLES` is now read from that contract instead of being a hand-copied tuple with nothing cross-checking it. Order is derived as well as membership, because `sample_mandate` draws by indexing the canonical order. The labels agreed before and after and an unsupported style was already refused at the reward boundary, so this closes a drift hazard and moves no number.

### Changed

- The momentum mandate style is no longer sampled (ARENA-REVIEW A9, closed at this version boundary). `mandate_breach` sees per-bar portfolio weights and a pooled return series and never per-symbol returns, so "lean into recent winners, cut losers" is not a constraint it can read off any book. A scenario is graded on the objective it draws, so an objective no grader can read must not be drawable. `MandateStyle::ALL` stays the five-label wire vocabulary, because recorded traces and hand-authored mandates carry `momentum` and must still deserialize and validate; the new `MandateStyle::SAMPLED` is the four-label draw set that `sample_mandate` indexes. The style draw consumes one unit of the stream either way, so the drawdown, benchmark and inventory draws per seed are unchanged. `only_the_declared_ungraded_styles_carry_no_structural_rule` becomes `only_the_sampled_styles_are_gradeable` and pins both halves: the ungraded set over the vocabulary is still exactly `{Momentum, Unconstrained}`, and over the draw set it is exactly `{Unconstrained}`. A second test drives the generator over 1024 seeds under both `allow_short` settings and asserts the drawn set equals `SAMPLED`.
- `paper/evidence/f7-failures.json` and `paper/figures/f7-failures.pdf` are regenerated by rerunning `paper/src/make-f7-failures.py`, and the F7 table and prose in `paper/sections/07-findings.tex` move with them. `mandate_style` changes on 192 of 384 episodes and the distribution becomes `long_only` 72, `market_neutral` 120, `pairs_convergence` 72, `unconstrained` 120, from 48 / 48 / 72 / 48 with `momentum` 168. Episodes graded against a structural rule rise from 168 to 264. Per-tier clean rates become 0.40 / 0.38 / 0.34 and the overall rollup becomes clean 143, stopped out 10, structural 143, drawdown 65, inventory 23. `config`, `finding` and the per-episode `tier`, `policy`, `seed` and `n_bars` fields do not move. The regeneration also lands changes that were already pending and are not caused by this one: the committed artifact was produced before `effective_config`, before two taxonomy counters were added to the rollup schema, and before classifier and stop-out changes that move 30 `mode` values and 5 `n_bars` values on their own. Rerunning the producer at the parent commit isolates that split, and the producer is deterministic: two runs at each revision are byte-identical, except the figure's embedded PDF creation timestamp.
- `SPEC_HASH` moves from `460811a8d810c454` to `bbaaff0cf9b9e1f4` with no `SPEC_EPOCH` change, because `src/mandate.rs` is one of the seven spec files. The attestation record, the Python and npm wrapper pins and the committed wasm bundle rebind together; only `sharpearena_bg.wasm` differs in the rebuilt bundle, and the generated JavaScript and type declarations are byte-identical.
- The ARENA-REVIEW A9 disposition, the G27 row in `IMPLEMENTATION.md` and the `v0.26.0` entry below all said 384 episodes carried a `momentum` style on 217 of them. The committed artifact says 168. That figure appears in no artifact and was carried forward by restatement across four rounds; it is corrected everywhere it appears.

### Fixed

- One shared contract for the per-bar target-weight event, `crates/sharpearena-py/python/sharpearena/event_contract.py` (ARENA-REVIEW A20). Four readers walked the same `state["events"]` stream by three different rules: the mandate adapter fed the breach kernel from any dict carrying a `weights` key whatever its `event` name, the two reward adapters required `event == "target_weights"`, and the failure taxonomy carried a fourth validity rule. Given the single event list `[{"event": "weights_update", "weights": [-0.5, 0.2]}]`, `mandate_breach` under a long-only mandate returned `1.0` while the reward adapter read no weight vectors at all from the same list. All four readers are now the one contract, and a `weights` payload sent under any other name is refused rather than read two ways. Finiteness stays the kernel's rule, so a non-finite weight is still refused by index rather than pre-empted by a shape error. No disagreement on a canonical `target_weights` stream was demonstrated and no number moves; `verifiers_env` writes only canonical events, and what was missing is the contract that makes the stream single-valued.

## [0.28.0] - 2026-09-12

### Fixed

- npm: the install smoke test reads `npm pack --json` in either shape. npm 11
  prints an array of packed tarballs and npm 12 prints an object keyed by package
  name, so reading `.length` off the parsed value gave `undefined` under npm 12.
  The release job pins npm 12 and CI uses the Node-bundled npm 11, so this passed
  every CI run and failed every release: it is why v0.26.0 and v0.27.0 reached
  crates.io and PyPI without reaching npm. Measured on this package,
  npm@11.15.0 gives `[{...}]` and npm@12.0.2 gives
  `{"@general-liquidity/sharpearena": {...}}`.

## [0.27.0] - 2026-09-12

### Fixed

- release: the committed wasm bundle is rebuilt for 0.26.0. Every other version
  the release checks is a literal in a metadata file that the version bump
  rewrites; the one inside the wasm binary comes from `CARGO_PKG_VERSION` at
  compile time, so the bump left the committed bundle reporting 0.25.0 against a
  0.26.0 tag. This release publishes the committed bundle rather than a rebuild,
  by design, so the npm job refused it after crates.io and PyPI had already
  published. v0.26.0 is therefore on crates.io and PyPI and not on npm.

### Changed

- release: the release now rebuilds the committed wasm bundle after the version
  bump, inside the release tree, and folds it into the version-bump commit. The
  bundle carries its own version compiled in from `CARGO_PKG_VERSION`, which the
  bump cannot rewrite the way it rewrites a literal in a manifest, so cutting
  v0.26.0 tagged a tree whose bundle still said 0.25.0 and the npm job refused it
  after crates.io and PyPI had published. A pre-tag check cannot close this,
  because before the bump there is no version for the bundle to name; the rebuild
  has to happen after it. `wasm-pack` is now required to cut a release, and the
  release refuses rather than tagging a bundle it could not rebuild.

## [0.26.0] - 2026-09-12

### Breaking

- Rust `train_test_split` returns `Result<(ScenarioSpec, ScenarioSpec), SplitError>` instead of an unconditional pair. The train/test disjointness the whole overfitting measurement rests on was carried by two `debug_assert!` statements, and `[profile.release]` enables no debug assertions, so neither existed in the published crate, the maturin wheel or the wasm bundle: an unbounded train interval (`num_levels == 0`, which `level_seed` reads as Procgen's unlimited) produced a held-out family lying entirely inside the train band, and `start_level + num_levels + gap` wrapped rather than panicking, which could land the test band below the train band. Both are now typed refusals in every profile, `SplitError::UnboundedTrain` and `SplitError::BandOverflow` over `checked_add`, following the crate's existing convention for input that cannot produce a valid result (`SealedSalt::new`) and joining the one `[CODE]` message register `tests/error_style.rs` applies to every `Display` error the crate defines. `train_test_split` has no pyo3 and no wasm export, so the break reaches direct Rust callers only; in-repository callers are the crate's own tests. Valid inputs return the same two specs as before.
- Rust `mandate_breach` returns `Result<f64, MandateError>` instead of an unconditional penalty. Every breach source folded in with `f64::max`, which discards a NaN operand, and every guard was a `>` comparison, which is false for NaN, so a single non-finite weight or return scored a clean `0.0` on all four sources at once: the long-only rule, the market-neutral and pairs-convergence rule, the inventory cap and the drawdown cap. The reward layer turns the penalty into `1 - breach`, so a NaN book collected full credit. `MandateError::NonFiniteReturn`, `NonFiniteWeight`, `InvalidDrawdownCap` and `InvalidInventoryCap` each name the offending position and value, following the convention `SealedSalt::new` and `train_test_split` already set and joining the `[CODE]` register `tests/error_style.rs` enforces. The cap variants are new refusals of their own: a `max_drawdown` outside `(0, 1]` or a non-positive `max_inventory` was previously consumed by `cap.max(EPS)`. The pyo3 `mandate_breach` re-raises as `InvalidArgument`, so Python `sharpearena.mandate.mandate_breach` and `mandate_reward` now raise for those inputs; there is no wasm or npm export of this function. Valid inputs return the same number as before.
- Rust `exec_noise::perturb` (re-exported as `perturb_action`) returns `Result<Vec<f64>, ExecNoiseError>` instead of an unconditional action, and `ExecNoise::validate` is public. These are reportable benchmark-integrity knobs, and all three out-of-range shapes failed quietly: a negative knob took the "no knobs configured" fast path, so a run disclosing `delay_prob = -0.1` was in fact noise-free; `delay_prob > 1` made `rng.next_unit() < delay_prob` always true, so the agent's own decisions never reached the market; and a NaN passed every guard, producing a NaN action that `np.clip` propagated into `env.step`. `delay_prob` must now be finite in `[0, 1]` and `slippage_bps` finite and non-negative, checked before any draw is taken, so a refused config cannot consume the step's stream. Every surface that accepts a knob validates: the pyo3 `perturb_action` raises `InvalidArgument` (it was the one boundary in that file passing its arguments through unchecked, unlike `score_run` and `validate_impact_exponent` beside it), `ExecutionNoiseWrapper.__init__` raises `ValueError` via the new `sharpearena.execution_noise.validate_execution_noise`, and `ExecutionNoiseConfig` gained the `__post_init__` its sibling `PreprocessingConfig` already had, so `ExecutionNoiseConfig.enabled` can no longer report a NaN as live through `nan != 0.0`. There is no wasm or npm export of either knob. Valid knobs keep their bits.
- Python `sharpearena.generalization.evaluate_seeds` records `deflated_sharpe` as the `unavailable_scoring_kernel_error: ...` string where it previously wrote `0.0`. It bypassed `score_run` below two pooled observations and published the kernel's no-skill floor as a score, so an empty `seeds` list or a suite whose episodes all end before their second bar produced a scored generalization row for an evaluation with no evidence in it, and `kernel_score_difference` would difference that zero against a real score. The kernel is now always asked and its typed refusal recorded through the path the rest of the module already uses, which also makes `generalization_gap`'s `gap_deflated_sharpe` and `cross_regime_transfer`'s `transfer_gap_deflated_sharpe` unavailable rather than a difference against a floor. Callers that did arithmetic on the field without `is_kernel_score_unavailable` must check it, as they already had to for every other withheld score. `passed_k_rate` and `mean_return` are plain tallies, not kernel scores, and are unchanged.
- Python `sharpearena.verifiers_env.mandate_reward` raises the new `sharpearena.mandate.MandateError` for a scenario carrying a mandate that does not validate, where it previously returned the vacuous `1.0`. An unparseable payload, an unrecognized style, a `max_drawdown` outside `(0, 1]` and a non-positive `max_inventory` all read as "there is no mandate", which is full credit, so the malformed input was the best-scoring one. Absence and malformation are now distinct: a scenario with no mandate keeps its `1.0`. The same conflation in the rollout's `setup_state` is closed the same way, so a dataset row carrying a mandate that does not validate is refused rather than silently replaced by the seed-derived draw; a row with no mandate still falls back to it. `require_mandate` is exported beside `validate_mandate`, which is unchanged and still returns a bool.
- npm: `@general-liquidity/sharpearena` declares an `exports` map, so **every deep subpath import is refused** with Node's `ERR_PACKAGE_PATH_NOT_EXPORTED`. `require("@general-liquidity/sharpearena/pkg/sharpearena.js")` returned the raw wasm kernel with no spec-hash handshake at all: the refuse-on-mismatch check lives in the wrapper's module body, which the deep path never executes, so a bundle and a wrapper from different tape-semantics revisions produced numbers instead of a named error. The package entry point (`.`) and `./package.json` are the only resolvable specifiers. Consumers reaching into `pkg/` must call the wrapper instead; `generate_scenario`, the one export that was reachable only through the deep path, is now wrapped as `generateScenario`. Resolvers that ignore `exports` (webpack 4 and older bundlers) still see `main` and can still resolve subpaths; the refusal is Node's resolver and every bundler that implements it, not a property of the files on disk.
- npm: `checkSpecHash(engineHash)` takes one argument. The pin was a defaulted second parameter on a publicly re-exported function, so `checkSpecHash(h, h)` passed for any `h` and the exported helper read as "compare these two" rather than "compare against the pin". The two-sided comparison is now internal and is not reachable from the package entry point. Callers passing a second argument must drop it; the load-time handshake is unchanged.
- Python `train_test_seeds` raises `ValueError` where it previously used bare `assert` statements, as do the named eval seeds' band and uniqueness guards in `eval_seeds` and the train-seed range check in `dataset.build_dataset`; the sealed-seed band check and the native-versus-Python `EVAL_SEED_BASE` cross-check raise `RuntimeError`. `assert` is removed outright by the CPython compiler under `-O` or `PYTHONOPTIMIZE`, so every one of those guards was absent from a configuration a user can run: `train_test_seeds(256, 256, 0, -256)` lost its range check and its disjointness check together and returned two identical 256-seed bands labelled train and test, over which the generalization gap is zero by construction, which reads as perfect generalization. The `train_test_seeds` docstring said "Disjointness is asserted, not assumed"; it now says what is refused. Callers catching `AssertionError` from these paths must catch `ValueError` or `RuntimeError` instead. `assert_no_regression` already used `raise AssertionError` and is unchanged.

### Added

- `crates/sharpearena-py/tests/test_fail_open_review.py` is the Python twin of `crates/sharpearena/tests/fail_open_review.rs`, covering the mandate, execution-noise and generalization refusals against the built extension rather than the source tree. Every fixture in it is broken in exactly one way and paired with the same fixture repaired, because these graders have several rules each and a fixture broken twice would be refused by whichever rule fired first and would attribute nothing. Four new `mandate` unit tests and three new `exec_noise` unit tests cover each Rust refusal separately, two new `error_style` cases cover the `MandateError` and `ExecNoiseError` message registers, and `scripts/check-optimized-guards.py` gained legs for `require_mandate`, `mandate_reward` and `ExecutionNoiseConfig`, with the control that an absent mandate still scores `1.0`.
- `mandate::tests::only_the_declared_ungraded_styles_carry_no_structural_rule` pins the set of mandate styles that carry no structural rule. `Momentum` renders "lean into recent winners, cut losers" in its prompt text and is scored by nothing, because `mandate_breach` sees per-bar portfolio weights and pooled returns but no per-symbol returns and so cannot read that constraint off them. Removing it from the sampled set is the right repair and moves `paper/evidence/f7-failures.json`, which records `mandate_style` for 384 episodes, 168 of them `momentum` (this entry said 217 when it was written; the artifact says 168); giving it a rule moves the same file's `mode` field for those episodes. Both are therefore reported rather than made here. The module header, the `MandateStyle` doc comment and the Python `STYLES` comment stated that each drawn style carries a structural rule and now name the exception, and the test fails if the ungraded set grows.

- `sharpearena._seed_bands` holds the one definition of `EVAL_SEED_BASE` for the Python surface. It had four bare copies (`dataset`, `gym`, `vector`, and a fallback literal in `minari_export`) with no cross-check; the module imports nothing, so it is reachable from the modules that must stay importable without the native binding, which is why the fallback existed. `effective_config` keeps its independent restatement on purpose (the arm readback must not derive the split rule from the environment it checks) and the native constant stays Rust's; `tests/test_seed_bands.py` binds both by value and then drives the behaviour, including the `gym` eval offset that no test previously covered. No constant disagreed and no published number moves (ARENA-REVIEW A19).
- `tests/test_confidence.py` gains a behavioural contract check that the `confidence` module's `DEFAULT_N_BOOT`, `DEFAULT_RESAMPLE_SEED`, `DEFAULT_ALPHA` and `DEFAULT_PERIODS_PER_YEAR` are the pyo3 signature defaults: it calls the native functions with the arguments omitted and compares against the constants passed explicitly, with a leg establishing that each of the four moves the fixture so the agreement is not vacuous. Mutating the native `n_boot` default to `2500` fails it (ARENA-REVIEW A19).
- npm: `generateScenario(input)` wraps the kernel's `generate_scenario`, with `ScenarioSpec`, `ScenarioInput`, `DistributionMode` and `ObservationRichness` types. The five base `ScenarioSpec` fields are required whenever a `spec` is supplied at all, because the kernel struct carries `deny_unknown_fields` and no per-field defaults on them; omit `spec` entirely for the default 4x120 Calm family.
- npm: `Decision.cost` and the `DecisionCost` type, which the published `decision.schema.json` has always defined and the TypeScript restatement never carried, so a cost-reporting agent typed against this package got an error for a field the contract defines and the kernel accumulates into the cost-normalized leaderboard columns. `test/conformance.test.js` now cross-checks the TypeScript declarations against both published schemas and the `Action` union against the schema enum, by reading the source as text: the types are erased before any validator sees them, so fixture validation could not catch that drift and did not.
- `crates/sharpearena/contract/attestation/backtest-goldens.json`, the scenario goldens' counterpart for the execution and replay path: two `run_baseline` entries and two `replay_run` entries, each carrying the exact kernel input and the FNV-1a/64 fingerprint of the bytes it must return, with a committed pre-hash fixture per entry so a drift fails with a string diff rather than two hex words. Three runtimes read the one file, which makes native equals wasm32 equals shipped binary transitive: `backtest_goldens_reproduce_natively` on the host build, `exported_backtest_goldens_reproduce_under_wasm32` through the `#[wasm_bindgen]` exports compiled to WebAssembly, and `npm/sharpearena/test/golden.test.js` against the committed `pkg/sharpearena_bg.wasm`. Before this, the cross-runtime evidence covered `generate_scenario` only: the wasm32 test named for replay never called `replay_run` and compared one module against itself, and the npm smoke suite compared replay against its own output, so an arithmetic difference between the host build and the wasm32 build anywhere behind the backtest path left every gate green. A replay entry's dataset argument is the kernel's own `dataset_synthetic` output passed verbatim, so the pin is on the replay arithmetic and not on a re-serialization of the panel. No mismatch was found: all four entries reproduce byte for byte in all three runtimes, so this closes an evidence gap and moves no number. `walk_forward`, `stress_suite` and `tag_regime` remain uncovered. The wasm32 test is renamed `exported_run_baseline_repeats_within_one_wasm_module` and kept, because non-determinism inside one module and disagreement between runtimes are different faults.
- npm: `npm run smoke-install` packs the package, installs the tarball offline into a throwaway project with an isolated cache and drives it by package name, wired into CI on every push and pull request and into the release job before publish. `npm test` drives the working tree by relative path, so nothing exercised the tarball or anything a consumer resolves by name. It is also where the subpath refusal is proved rather than assumed: the probe asserts the error `code` is `ERR_PACKAGE_PATH_NOT_EXPORTED`, and separately asserts that `pkg/sharpearena.js` IS in the tarball and DOES load by file path, so the refusal cannot be a missing file.
- wasm: a `crate_version()` export stamping `CARGO_PKG_VERSION` into the binary, asserted against the workspace version by the npm suite. `SPEC_HASH` fingerprints the seven tape-defining sources and the pinned suite dependencies, not this crate's export layer, the baselines or the replay path, and the version test compared `pkg/package.json` text to `Cargo.toml` text, so a committed bundle that had fallen behind source reported the right spec hash, reproduced both scenario goldens and passed the version test beside a current `pkg/package.json`. Verified by driving the previous committed bundle: same spec hash, both goldens reproduced, no `crate_version`.
- `scripts/check-wasm-bundle.mjs` rebuilds the wasm bundle and holds the committed `npm/sharpearena/pkg` to answering the same way, as a CI job on every push and pull request and as a release step before publish. Both bundles are driven through every export on a fixed 44-call battery and their returned JSON is compared byte for byte, alongside the spec hash, the crate version and the committed scenario goldens. It asserts behavior, not bytes: wasm-pack output is not byte-reproducible across operating systems, so the byte comparison is reported and a difference in it is named as an environment difference rather than failed. What that no longer catches is a divergence reachable only by an input the battery does not contain; the battery is the gate's scope and should grow when an export grows a branch. A real failure is classified before it is reported, because a stale artifact and a semantic change need different remedies: a differing stamp or a missed golden names the artifact as stale, and matching stamps with divergent answers names a change in the export layer, the baselines, the replay path or the cost model, none of which the spec hash covers.
- `scripts/check-optimized-guards.py` drives the repaired Python guards from a `python -O` interpreter with no pytest in the picture, and refuses to run without the flag; `crates/sharpearena-py/tests/test_optimized_guards.py` reaches the same configuration from the ordinary pytest run by re-entering `python -O` in subprocesses and comparing a single printed refusal token, so a child that died for any other reason fails rather than passes. Running pytest itself under `-O` is not the check it appears to be: the tests' own assertions are stripped and every one of them passes vacuously. Two new `scenario_gen` unit tests cover the `train_test_split` refusals in any profile, two new `error_style` cases cover the `SplitError` message register, and CI gained a `cargo test --workspace --release` step and the `-O` step, so both configurations the two defects lived in are gates rather than manual runs.

### Changed

- docs: the `SealedSalt` doc comment no longer describes its length floor as enforcing entropy. The type enforces neither of the two properties the sealed-seed argument rests on: it enforces a 16-byte floor, which bounds how much entropy a salt *can* carry and cannot measure whether it does, plus the plumbing that carries secrecy end to end. `SealedSalt::new(b"password12345678")` is accepted and the module's own tests pass an all-zero 16-byte salt deliberately, because the constructor has no way to tell that apart from sixteen CSPRNG bytes. Entropy is the caller's obligation. No behaviour changed; `MIN_SEALED_SALT_BYTES` gained the same qualification. ARENA-REVIEW A16.
- `SPEC_HASH` moves from `2eca39c3ad45a5f7` to `460811a8d810c454` with no `SPEC_EPOCH` change. `src/mandate.rs`, `src/exec_noise.rs` and `src/scenario_gen.rs` are three of the seven spec files, so the mandate and execution-noise refusals and the `SealedSalt` wording correction rebind the fingerprint; the attestation record, the Python and npm wrapper pins and the committed wasm bundle rebind together. The release recipe run on the parent commit reproduced all five committed `pkg/` files byte for byte, and on this tree only `sharpearena_bg.wasm` differs; the generated JavaScript and type declarations are byte-identical. No golden, no committed snapshot and nothing under `paper/evidence/` was regenerated, and the whole suite passes in both the debug and the release profile.
- `AdaptiveCurriculum::with_prior` refuses a prior that is not a finite rate in `[0, 1]`, and `AdaptiveCurriculum::record` refuses an off-schedule level, both with an `assert!` that `[profile.release]` keeps. A NaN prior made every unseen level's ZPD weight NaN, and `select_next` ranks with `>`, which discards NaN, so the curriculum silently degenerated to "always the first level"; an off-schedule record was dropped by a `debug_assert!` that is absent from every shipped profile, leaving the level on its prior while the caller believed the history was recorded. `AdaptiveScheduler` gains the matching prior refusal as a `raise`, so it survives `python -O`, and its `record` already raised `KeyError`. The boundary priors `0.0` and `1.0` stay in domain. `curriculum.rs` is not a `SPEC_HASH` input, so nothing rebinds (ARENA-REVIEW A17).
- `leaderboard_markdown` distinguishes exact estimator ties from equality that is only an artifact of the four displayed decimals: `=` marks an exact tie (tied rows share the lowest ordinal of their group, and their order within it is arbitrary rather than a ranking), `~` marks rows separated only past the printed precision, and a legend states that neither is a claim of statistical separation. `sorted` is stable, so tied rows previously took distinct ordinal ranks decided by `BASELINE_POLICIES` declaration order with nothing printed to say so. A table with no marked row renders byte-identically to before, legend included. `EVALUATION.md`'s three tier tables are re-rendered from the committed `paper/evidence/f1-baselines.json` rows: no number moves and no producer ran (ARENA-REVIEW A10).
- `build.rs` records each spec-hash input as the hashing loop folds it in and emits the list and the seeding epoch as `SHARPEARENA_SPEC_INPUTS` and `SHARPEARENA_SPEC_EPOCH`; `spec_hash.rs` compares the committed record's `files` and `epoch` against those instead of substring-searching `build.rs`'s source text and asserting a hardcoded count of eight. A record naming `Cargo.toml`, which `build.rs` does quote elsewhere, satisfied both old assertions and fails the new one. The compiled-hash equality assertion is unchanged and is still what makes a stale record fail. Emitting build-script environment variables changes no hashed input, so `SPEC_HASH` does not move (ARENA-REVIEW A21, T2).
- docs: `EVALUATION.md` and `docs/training.md` state that asking the Rust `train_test_split` for zero held-out levels means unbounded rather than empty (`num_levels == 0` is `ScenarioSpec`'s Procgen convention), that the family stays disjoint from train, and that Python's `train_test_seeds` returns an empty list for the same argument. The convention is kept and documented rather than changed, because `scenario_gen.rs` is a `SPEC_HASH` input (ARENA-REVIEW A18).
- docs: `docs/training.md` and `docs/integrity-and-security.md` state that the 16-byte sealed-salt floor is a length check and not a measure of entropy, that an all-zero or passphrase-derived salt clears it, and that cryptographic generation, secrecy until the reveal and no reuse of a revealed salt are the operator's obligations. `docs/SMOLVM_ASSESSMENT.md` no longer calls the length floor an entropy floor (ARENA-REVIEW A16).
- docs: `ARENA-REVIEW.md` withdraws T3 and marks A11 and A12 as not upheld. T3 called a confidence test vacuous; the test omits `periods_per_year` on one side, so the implementation supplies the default and a change in it fails the assertion. A11's missing-score rank is unreachable because the row is filtered by `kernel_score_or_unavailable` first. A12's suffix convention matches the pinned `CompositeScore`, which declares exactly the three error fields it recognizes. Dispositions were added to A10, A16, A17, A18, A19, A21 and T2.
- `SPEC_HASH` moves from `d22da4be7f050c5d` to `2eca39c3ad45a5f7` with no `SPEC_EPOCH` change. `src/scenario_gen.rs` is one of the seven spec files, so repairing `train_test_split` rebinds the fingerprint; the attestation record, the Python and npm wrapper pins and the committed wasm bundle rebind together, as they did for the 0.20.0 and 0.21.0 pin moves. The rebuilt bundle differs from the previous one only in `sharpearena_bg.wasm`; the generated JavaScript and type declarations are byte-identical. No golden, no committed snapshot and nothing under `paper/evidence/` was regenerated, and the whole suite passes in both the debug and the release profile.
- release: the npm job publishes the **committed** wasm bundle instead of deleting `npm/sharpearena/pkg` and publishing a rebuild, and runs `npm test` and `npm run smoke-install` against it first. CI also runs on `v*` tags now. Between them, no gate had ever seen the binary users receive: the rebuild happened after the last test and CI triggered on branches and pull requests only, so a fresh build whose spec hash differed from the wrapper pin would have shipped a load-time `SpecHashMismatch` to every consumer with nothing in the release run noticing. What now makes the published artifact the tested one is that they are the same bytes: the suite runs against the committed bundle in the same job, on the same checkout, immediately before `npm publish`. The rebuild guaranteed instead that the artifact came from the tag's source, by construction and without testing the result; that guarantee is replaced by the behavioral-equivalence check below, which is checked rather than assumed.
- `scripts/build-sharpearena-wasm.sh` uses wasm-pack rather than bare `wasm-bindgen` and refuses when it is absent. wasm-pack runs `wasm-opt` afterwards, so the old script produced a different binary from the one CI and the release use, and a developer running it would have turned the new bundle gate red.
- docs: `AGENTS.md` no longer lists `sharpebench-attest` among the pins that feed `SPEC_HASH`. `build_support.rs` canonicalizes three crates, not four; `attest` is a dev-dependency and is outside the hash, and the `spec_hash.rs` assertion that all four are exact-pinned is manifest hygiene rather than the enforcement of the documented claim. The committed record's own `note` already named the three.
- `paper/src/make-f3-generalization.py` takes its train and test seed bands from `train_test_seeds` instead of recomputing `range(N_TRAIN + SEED_GAP, ...)` inline, so the disjointness guarantee is enforced on the producer surface rather than restated there. The arithmetic is identical (train `[0, 16)`, test `[10016, 10032)`) and no published number moves.
- docs: the mirrored audit records now include the checkable-facts round, one shared rate card and a gated gateway test-evidence table.
- docs: the mirrored audit records now include the fail-open sweep, an unpriced model refused, a rate card no longer chosen by prefix, and a replay screened by the identity rule.
- docs: the mirrored audit records now include the adversarial verification of the money-accounting repairs and the journal-ownership defects it found.
- docs: the mirrored audit records now include the money-accounting repairs, one writer per gateway journal, a settlement that fails closed, and a call ceiling that bounds provider requests.
- docs: the audit records mirrored from SharpeBench now include ledger row G21, the gaps closed after SharpeBench v0.21.0 and this repository's v0.25.0 release.
- docs: the mirrored audit records now include the SharpeBench v0.22.0 release and its registry-check fix.

## [0.25.0] - 2026-09-10

### Breaking

- Rust `bootstrap_dsr_ci` and `paired_dsr_diff` return `Result<_, ConfidenceError>` instead of an unconditional report. They require at least two seed units and two resamples, finite usable returns and valid confidence parameters. Paired bands must have equal seed counts and equal per-pair lengths; implicit prefix truncation is removed. Python raises `InvalidArgument` for native refusals and rejects lossy integer-parameter coercion. Baseline tables retain an available point estimate but withhold unsupported intervals with a reason; duplicate seed IDs are refused. These checks do not establish seed independence or empirical interval coverage. See [statistical confidence](docs/statistical-confidence.md).
- Rust `deflated_sharpe`, `bootstrap_dsr_ci` and `paired_dsr_diff` take an explicit `periods_per_year` after `trials_sr_std` instead of converting the annualized prior at a hard-coded 252, and `deflated_sharpe` returns `Result<f64, ConfidenceError>`. `PERIODS_PER_YEAR` (252.0) remains the daily value callers pass. A negative, NaN or infinite `trials_sr_std`, zero trials, or a non-finite or non-positive `periods_per_year` is refused. Previously `deflated_sharpe` turned a negative dispersion (and a NaN one with a single trial) into a zero deflation bar, the most favourable one, which inflated the deflated Sharpe, and returned NaN for a NaN dispersion with more trials; the bootstrap entry points already refused both. A zero dispersion or a single trial still means no deflation. Valid inputs keep their bits. The Python `deflated_sharpe_ci`, `paired_dsr_diff` and `pairwise_significance` and the native bindings gain a `periods_per_year` keyword defaulting to 252.0, as `score_run` does, so no default output moves.

### Added

- Production-linked kernel properties. `crates/sharpearena/tests/kernel_properties.rs` executes the shipped `MarketClearing::reset` / `step` / `is_done`, `clear_bar`, `OrderBook::process_limit` / `process_market` / `step` / `uncross` and `VecTradingEnv::reset_batch` / `step_batch` over seeded SplitMix64 cases (64 per property, no new dependency): reset after any number of steps reproduces a fresh market byte-for-byte and is idempotent; equal inputs clear identically and advance the cursor by one bar; a terminal market stays terminal and clamps its mid, while `NextStep` autoreset yields a fresh first observation; limit-order-book fills conserve depth per side and level, stay inside the crossing range, and honor FIFO and price priority; and per agent per bar, cash, shares, NAV and reward satisfy the kernel's accounting identities exactly. `crates/sharpearena-py/tests/test_lob_accounting_properties.py` checks the Python LOB environment's equity, reward and cross-agent inventory/cash conservation after every seeded step, and pins the repaired seeded-reset baseline. Both suites bind each property to the kernel function by file and line.
- Lean scope declarations. Every module under `formal/SharpeArenaFormal/` now carries a `## Scope` block naming the production symbols it covers and the assumptions it rests on, and states that the environment kernel is not modelled. `scripts/check-lean-scope.py` fails CI when a block is missing or references no existing path; it runs as a step of the `Lean model` job.

### Changed

- SharpeBench pins move from `=0.20.0` to `=0.21.0` for `sharpebench-core`, `sharpebench-sim`, `sharpebench-protocol` and `sharpebench-attest` (native crate and the Python extension crate); `Cargo.lock` moves only those four crates and `sharpebench-stats`, with no dependency entering or leaving. Both 0.21.0 breaking changes are in `sharpebench-arena` (`ContainerInspector::exit_state` replacing `oom_killed`, `SandboxedAgent::finish_with` returning `Option<ResourceVerdict>`, and the optional `fault_plan_sha256` fields on `WindowState`, `WindowHeader`, `WindowSupersession` and `RevealedEntry`), a crate SharpeArena does not depend on; no Arena source names any of those items, and the one mention of `RevealedEntry` (the `sharpearena-paper reveal` help text) writes JSON, where an absent digest is omitted. Between the 0.20.0 and 0.21.0 registry sources, `sharpebench-sim`, `sharpebench-protocol` and `sharpebench-attest` differ only in their manifests, and `sharpebench-core` and `sharpebench-stats` only add the opt-in Sharpe diagnostics modules and their re-exports (plus one private function made crate-visible and a doc comment), so the scoring kernel is unchanged. Valid inputs keep their bits: the Rust parity test against the pinned `deflated_sharpe_ratio`, the baseline rows' exact `scoring_kernel_reproduced` equality and all 72 cells of the committed eval-seed snapshot reproduce bit for bit under 0.21.0, so the snapshot's `kernel` label names 0.21.0 without regenerating a value. The suite-dependency record is an input to `SPEC_HASH`, which moves from `95c18b7764c0dcf0` to `d22da4be7f050c5d` with no `SPEC_EPOCH` change and no spec source touched; the attestation record, the Python and npm wrapper pins and the committed wasm bundle rebind together. No evidence under `paper/evidence/` was regenerated.
- SharpeBench pins move from `=0.19.0` to `=0.20.0` for `sharpebench-core`, `sharpebench-sim`, `sharpebench-protocol` and `sharpebench-attest` (native crate and the Python extension crate); `Cargo.lock` moves only those four crates and `sharpebench-stats`. None of the 0.20.0 breaking changes reaches an Arena call site: Arena does not use the LITE honesty verdict or `HonestyConfig`, `HumanBaseline::skilled_trader`, `budget_curve`, the harness `AttemptRecord`, or SharpeBench's Python raw deflation functions, and its `score_run` binding already refuses a non-finite or non-positive `periods_per_year` before the kernel's new refusal can apply. What does propagate: result-returning deflated-Sharpe functions now refuse overflowing intermediate moments, bars and PSR statistics, so an input that used to overflow into a number is withheld with a typed `deflation_error`, which `kernel_score` already routes. Valid inputs keep their bits: the Rust parity test against the pinned `deflated_sharpe_ratio`, the baseline rows' exact `scoring_kernel_reproduced` equality and all 72 cells of the committed eval-seed snapshot reproduce bit for bit under 0.20.0, so the snapshot's `kernel` label names 0.20.0 without regenerating a value. The suite-dependency record is an input to `SPEC_HASH`, which moves from `da33606fa6a74aac` to `95c18b7764c0dcf0` with no `SPEC_EPOCH` change and no spec source touched; the attestation record, the Python and npm wrapper pins and the committed wasm bundle rebind together. No evidence under `paper/evidence/` was regenerated.
- Every `score_run` consumer propagates the kernel's typed unavailability. `sharpearena.kernel_score` (exported from the package root) reads `deflated_sharpe` and `psr` out of a 0.19.0 `CompositeScore` through one check: a composite carrying any typed error key (`deflation_error`, `bootstrap_error`, `selection_error`, or a nested-report key surfaced at top level) or a non-finite value raises `KernelScoreUnavailable` naming every key present, or is recorded as `unavailable_scoring_kernel_error: <key>: <message>` by `kernel_score_or_unavailable`. The fourteen call sites that read `.get("deflated_sharpe", 0.0)` or a bare index now go through it: `eval_seeds`, `generalization`, `regime_eval`, `reward_misspecification`, `trace` and `local_agents` record the reason in the row (`assert_no_regression` compares a recorded reason exactly; `gap_deflated_sharpe` and `transfer_gap_deflated_sharpe` become the reason when either side is withheld; `radar_score` refuses a withheld panel), the PettingZoo leaderboard places an unscorable agent after every scored one with the reason in its cell, `ecology` fitness, `strategy_generation` selection and `deflated_sharpe_reward` raise, and `make-f3-generalization.py`, `make-predictability.py` and `make-witness.py` stop instead of writing the floor. No frozen evidence was regenerated; the committed eval-seed snapshot is unchanged.
- SharpeBench pins move from `=0.15.0` to `=0.19.0` for `sharpebench-core`, `sharpebench-sim`, `sharpebench-protocol` and `sharpebench-attest` (native crate and the Python extension crate). What propagates: the corrected standardized moments (R03; the scorer's skewness and non-excess kurtosis now use the n-normalized second moment the Arena confidence estimator already used), the corrected inventory and cash arithmetic in `sharpebench-sim` (R09; target share quantities derived at the observed mark, execution notional plus fees debited from cash, fully filled zero targets close exactly), the typed-unavailability cascade (a `CompositeScore` now carries `deflation_error` / `bootstrap_error` / `selection_error` beside its no-skill floor instead of a coerced estimate; `run_baselines` withholds the confidence interval naming that error), the serialized key renames (`zero_mass` / `zero_mass_gap` to `near_zero_return_mass` / `near_zero_return_mass_gap`, `overfit_onset` to `non_improvement_onset`; SharpeArena consumes none of these keys, so no consumer or fixture changed), the length-framed `sharpebench-attest/commitment/v2` pre-image (the shared fixture `contract/attestation/forward-commitment.json` was regenerated under it with a neutral `example-agent` id, and `make_forward_commitment` frames fields by length instead of pasting `|` delimiters, so a v1 commitment does not verify and must be recomputed), and the trajectory contract (`AgentTrajectory.contract`, left `None` for in-process library capture). The suite-dependency record is an input to `SPEC_HASH`, so the attestation record, the npm and Python wrapper pins and the committed wasm bundle rebind to the new value; no `SPEC_EPOCH` bump. No committed evidence artifact was rescored; fresh baseline rows scored under the corrected kernel differ from the frozen ones.
- Forecast evidence is written as `sharpe.forecast-evidence.v2`: the v1 envelope plus `contract_digest_encoding` on every revision, beside `contract_sha256`, a string that is exactly `sharpebench/canonical-json/v1` or `legacy` and names the encoding that digest was computed under. `ForecastLedger` digests every contract under v1 and declares `sharpebench/canonical-json/v1` on every revision; no producer path writes a legacy digest. `ForecastRevision` gains `contract_digest_encoding`, and `FORECAST_EVIDENCE_SCHEMA_VERSION` is now the v2 string with `FORECAST_EVIDENCE_SCHEMA_VERSION_V1` beside it. `forecast_evidence_from_json` reads both envelopes with SharpeBench's rules and error texts: a v2 revision is verified under the declared encoding only, so a digest that recomputes under the other encoding or under neither is refused naming both, an unknown label is refused, a v2 revision without the field is refused, and a v1 document carrying the field is refused. Nothing else in the envelope changed; contract records keep `sharpearena.forecast-contract.v1`. The tutorial fixtures under `examples/forecast-quality/fixtures/` were regenerated as v2 and differ from the previous bytes only in `schema_version` and the added `contract_digest_encoding` lines, so their manifests changed only in file digests and SharpeBench's reports are unchanged outside `contract_digest_versions`. The frozen field under `paper/evidence/prospective-forecast-field/` stays v1.
- Forecast contracts digest under `sharpebench/canonical-json/v1` (R07). `ForecastContract.sha256` is now SHA-256 over the versioned canonical pre-image that SharpeBench recomputes, implemented in `sharpearena.canonical_json` and pinned byte-for-byte to the Rust reference by cross-language vectors (exponent boundaries, signed zero, integer-valued floats, Unicode, member order). The previous `json.dumps` digest is exposed as `ForecastContract.legacy_sha256`; every reader (`forecast_evidence_from_json`, `claims_from_json`, the prospective field plan, sealing and settlement checks) accepts either digest, and a producer writes only v1. `canonical_sha256` was renamed `legacy_canonical_sha256`; `canonical_json` is unchanged and still writes the evidence, claims and field-plan documents themselves. The frozen field under `paper/evidence/prospective-forecast-field/` keeps its 24 legacy digests and still verifies with an unchanged settlement digest; the tutorial fixtures under `examples/forecast-quality/fixtures/` were regenerated and differ from the previous bytes only in their `contract_sha256` strings, so SharpeBench's report now records `sharpebench/canonical-json/v1` for each of them. A pending field sealed under legacy digests is refused at resolution rather than rebound under v1.
- Trace promotion uses `sharpearena.promotion/2.0.0`. Gold cases rerun the fixed Gym/native producer from captured construction parameters and the complete action prefix, then check newly produced output. Silver construction must first reproduce the complete source trace, and the operator decision targets the resulting content-bound candidate ID. V1 output-only cases require recapture and review; they cannot be relabelled as executable regressions. See [API and migration](docs/trace-promotion.md).
- Counterfactual evidence is schema V2: preflight approval no longer counts as execution. Confirmed cumulative fills are bound to broker receipts; acknowledgements, partial and unknown outcomes retain explicit availability. Final execution notional/P&L and `acted` can be null, and missing settlement prices no longer become zero returns. Reference-price P&L is not realized fill-price or transaction-cost accounting. V1 files are refused rather than relabelled as receipt-backed evidence; see [migration and contract](docs/counterfactual-ledger.md).
- Paper-session client order IDs now bind broker, window and symbol-axis identity. Matching legacy lifecycle IDs cause a refusal requiring explicit reconciliation/migration, not an automatic resubmission. Repeated decisions retain original intent, cumulative receipt snapshots and one aggregate decision count. `refresh_execution()` queries pending fills without placing orders; submitted-without-verdict states require reconciliation after restart.

### Fixed
- Baselines preserve typed unavailability in both the pooled score and per-seed pass-rate summary, including when confidence reporting is disabled. Unavailable rows have no numeric rank and are excluded from adjacent score comparisons rather than sorted as measured zero scores.
- Prospective settlement verification compares resolved identities, contracts and revisions against the sealed pending submissions. Rehashing a rewritten resolved forecast in the resolution manifest no longer makes it acceptable; honest historical evidence remains unchanged.
- The throughput runner preserves Node arguments on POSIX by invoking the WebAssembly command without a shell. This forwarding repair does not regenerate or validate historical throughput results.
- Negative-control momentum follows the same three-bar realized-return signal as its indicator reward, using per-step feedback; the recency proxy remains a distinct one-price-change heuristic with owned observations. Diagnostic rollouts close on errors. Reports and API documentation explicitly distinguish hand-written policy comparisons from reward optimization, training effects and full ranking eligibility; historical evidence is unchanged.
- Verifiers training rewards require complete, process-clean episodes. All eight schemes give failed/incomplete rollouts a composite floor of -1 instead of crediting profitable prefixes. Runner-owned horizon/outcome records survive closure; terminal states cannot restart, framework cutoffs close the market, and final observations do not request an extra model turn. Raw trace statistics remain descriptive, while hand-built rubric inputs now require episode accounting. See [training contract](docs/training.md#episode-eligibility-and-failed-rollouts).
- RL prompts generate canonical Decision examples through the runtime parser and actual symbol axis. Initial and per-turn instructions distinguish holding current positions from closing them; the rejected `weights`/`flat` dialect and the incorrect omitted-symbols-become-zero instruction are removed. Tests also validate the examples against the published native schema.
- Opt-in robust impact maximizes over the ellipse intersected with nonnegative coefficients. It solves the active-axis cross-section when the unconstrained optimum is negative; independently flooring coefficients could previously leave the declared set. Degenerate-line and actual order-flow regressions cover the repair. Nonfinite uncertainty radii are refused; default point-estimate dynamics and historical artifacts are unchanged.
- Confidence tables render the actual comparison direction and per-row confidence level, reject inconsistent or missing interval evidence, and describe intervals containing zero as "difference not established", not proof of a tie. The legacy `tied` wire label remains readable. Pairing is documented as retaining shared-path covariance, not as eliminating luck or isolating skill; adjacent comparisons are unadjusted diagnostics.
- Checkpoint wrappers preserve float64 actions and enforce the same exact shape, real-value and bound checks as Gym. Restores validate metadata/action-prefix consistency and build a separate candidate before replacing the live environment, so malformed replay or native snapshots cannot partially reset it.
- Checkpoint exports omit reconstruction params, full CSV inputs, seeds and native snapshots by default. Restorable payloads now require `to_dict(include_private=True)` and must remain operator-only; `from_dict` refuses public exports but accepts legacy private payloads. Nested live handles are refused and private copies are detached. Native checkpoints avoid replay, but do not have constant-time copying or restoration.
- Baseline rows attach the scoring-kernel confidence interval only when the pinned kernel reproduces the Arena point estimate bit for bit on that row's pooled returns (`confidence_status` `scoring_kernel_reproduced`, which every baseline row now reports under SharpeBench 0.19.0). A disagreeing kernel withholds it with `unavailable_scoring_kernel_mismatch` (the state every row was in under the 0.15.0 scorer), and a kernel that scored the row at its no-skill floor with a typed `deflation_error` or `bootstrap_error` withholds it as `unavailable_scoring_kernel_error: <reason>`. The Arena estimate remains separately available as `arena_deflated_sharpe_ci`; missing confidence renders as unavailable, never a zero-width interval.
- Replay and native checkpoint reconstruction preserve volatility clustering and every jump-burst control. Native restoration also retains the full action prefix so a subsequent replay-based snapshot cannot silently restart from a shorter history.
- Core and Python explicitly require correctly rounded JSON floats, matching wasm. Serialized native state restores the same binary values instead of introducing one-bit cash/position drift. The scoped engine epoch advances to 3 with rebuilt wrapper pins and wasm; historical results are not regenerated.
- Native shared-market resets restore capital, positions, the cursor, impact and volatility history. Reset after a partial or completed episode now replays the fresh market byte-for-byte instead of returning an observation over stale books. Wrapper pins and the committed wasm are rebuilt for the changed engine fingerprint.
- SPEC_HASH uses a canonical record of the exact suite dependency versions/features instead of Cargo.toml's raw formatting, so Cargo's normalized package and the source checkout agree. The epoch advances to 2; Python/npm pins and the committed wasm are rebuilt together. CI now executes the pin assertion inside the actual Cargo package and refuses zero-test runs. This remains a scoped compatibility fingerprint, not full supply-chain attestation.
- Limit-order-book resets clear the previous-equity reward baseline as well as inventory and cash, so partial and completed prior episodes cannot contaminate replayed rewards.
- PettingZoo competition forwards the requested distribution mode into every native consumer, including reseeded resets; stress-labelled tournaments no longer silently run Calm.
- Gym and vector actions require exact shape, finite real values and the configured action-space bounds before native state advances. Async vector actions are owned snapshots; reset discards pending actions.
- Radar diagnostics assign zero drawdown the best risk score and cannot reward increasing drawdown. Missing observed risk or degenerate anchors are unavailable (`ValueError`), not fabricated zero-risk panels. Flat profitability remains zero; flat risk control is necessarily best, not zero.
- Baseline evaluation verifies every newly constructed environment before rollout, even without a readback collector or when a seed already has a stored readback. Deduplicating reporting no longer disables validation.
- Failure rollups preserve malformed/missing episodes as `invalid_evidence` and explicit execution failures as `execution_failed`, rather than increasing the clean rate. Finite returns and event inputs are required; the two new dispositions do not attribute infrastructure faults to an agent.
- SplitMix inversion refuses off-grid floating-point observations rather than truncating them to another published unit. Boundary tests verify every returned state reproduces the exact observed value.
- Diagnostic run metrics include initial capital in return and drawdown, snapshot mutable action buffers for turnover, and use full-sample zero-target downside RMS. The Sortino training reward now uses the same denominator (previously it averaged only losing bars); no historical evidence has been regenerated.
- The opt-in cost-adjusted diagnostic can no longer reward greater expense for negative base scores. Positive-score behavior is unchanged; negative scores decline toward twice the base as cost grows. This does not change the official rank key.

### Added
- python/bridge: preserve source-labelled duration for every local-model request and publish validated nearest-rank p50/p95 latency, token totals, reasoning-token provenance, and retries per model. The operational profile is explicitly marked `rank_input: false` and does not enter SharpeBench submissions.

### Changed
- evidence: advance local-field evidence to schema 2 and the Arena-to-Bench manifest to schema 2. Compilation now refuses missing, negative, or internally inconsistent inference accounting, including a duration-sample count that disagrees with the decision cadence.

### Fixed
- confidence: use consistent empirical population moments in the self-contained PSR/DSR confidence implementation. Exact small-vector regressions pin skewness, non-excess kurtosis and affine invariance. Historical evidence is not regenerated by this change; the separately pinned Bench engine still needs coordinated dependency validation.
- python tests: constrain pytest collection to the canonical `tests/` directory so a prior `cargo package` cannot add a second copied suite from `target/package` and make the local full-test command fail during collection.

## [0.24.1] - 2026-09-04

### Changed
- positioning: standardize the paper title, crate metadata, Python and npm descriptions, and distribution READMEs around SharpeArena as a deterministic point-in-time trading-agent evaluation sandbox and reinforcement-learning environment. The paper now defines evaluation sandbox as the governed market interface and explicitly separates it from process or container isolation; broad `leak-free` metadata claims are replaced by the narrower property the implementation enforces.

## [0.24.0] - 2026-09-04

### Added
- python: add closed, versioned prospective forecast contracts for point, binary probability, categorical distribution, Normal distribution, direction, and interval forecasts. Contracts freeze the settlement boundary and scoring rule before submission; binary and categorical Brier and log scores, Normal CRPS, directional accuracy, and interval score are recomputed from raw outcomes.
- evidence: add an append-only forecast ledger with ordered revisions, idempotent retries, late and rejected attempt retention, cancellation and resolution states, model and scaffold identity, and hashed information-exposure provenance. `write_forecast_evidence` publishes the strict `sharpe.forecast-evidence.v1` document atomically for an independent SharpeBench consumer. The producer export contains no score.

### Changed
- python: deferred claims now carry the complete frozen contract and its canonical SHA-256 instead of relying only on a question, kind, and relative horizon. The historical `DeferredDesk.commit` call remains as a compatibility shorthand; administered revisions use `commit_contract` or `ForecastLedger.submit` so a prediction cannot move its own deadline or resolution boundary.
- paper: document the prospective forecast producer contract, the executable cross-product tutorial, and the selected Lean-checked contract invariants while keeping capability separate from empirical evidence. No current-model forecast result is admitted; the superseded engineering pilot is excluded from every result, comparison, leaderboard, and rank claim.

## [0.23.0] - 2026-09-02

### Added
- py: generated-strategy evidence now binds a host-derived conceptual family, exact generator identity, verified earlier-candidate ancestry, and operator-registered idea sources with content digests and optional immutable attribution metadata. The append-only ledger verifies every v2 binding when read back. Family grouping is explicitly diagnostic: retuned variants can be compared without merging proposals or reducing the observed DSR trial count. Plans and model responses that omit the new optional fields remain valid.

### Fixed
- ci/release: ordinary branch CI skips only the prospective patch rehearsal when HEAD already carries an exact `v*` tag. A successful release intentionally empties `[Unreleased]`, so immediately rehearsing the next patch made the released main commit red even though its separate tag-validation and registry workflow passed. All product, packaging, provenance, and platform jobs still run on the released commit.

## [0.22.0] - 2026-09-01

### Added
- python: ship a typed `sharpearena_py.pyi` surface for the compiled extension and fail CI when public runtime names, member kinds, or callable signatures drift from the stub. The wheel smoke test now proves both `py.typed` and the native stub survive packaging.
- evidence: every paper producer that constructs the scenario environment records an `effective_config` read back from the environment that consumed the arm. Dimensions and windows come from the native instance; scenario knobs are verified by independently regenerating and fingerprinting the requested tape, so a reproducible but mislabelled arm fails instead of publishing the wrong condition.
- docs: add an evidence-backed smolvm extraction ledger and focused architecture, capability, integrity, evidence, and navigation documents.

### Changed
- contract: the cross-surface `SPEC_HASH` now frames every input as `name + NUL + canonical length + bytes`, preserves lone carriage returns while normalizing CRLF, and includes the engine manifest. The SharpeBench engine dependencies are exact-pinned at 0.15.0, so an upstream synthetic-tape change cannot enter through a compatible-version update without moving the handshake. The committed wasm bundle and Python/npm pins were rebuilt against the new hash.
- docs: reorganize the root README into a task-first product entry point shared in structure with SharpeBench; deep feature, evidence, security, and operational material now lives in linked topic documents.

### Fixed
- examples: the Python and TypeScript reference agents now exit nonzero on a
  malformed observation instead of converting an implementation or parse fault
  into a valid hold decision.
- release: the npm lockfile now carries the workspace version in both package
  identity fields, the bump rewrites both, and tag verification rejects drift.
  `npm ci` checks dependency resolution but had left those identities at 0.18.0
  through the 0.21.0 release.
- release: the changelog promotion step refuses an empty `[Unreleased]` section instead of shipping it. v0.21.0 was tagged with an empty dated changelog section because the driver verified the tag against provenance exhaustively and never read the content it promoted; the heading swap succeeded over nothing. Promotion now requires at least one entry line under `## [Unreleased]` (blank lines, subheadings with no bullets, and link definitions do not count) and the refusal names the fix. Same vacuous-pass class as the provenance empty-scope refusal.
- release: a cut also refuses when the complete local `[Unreleased]` body differs from the fetched release base, including its category headings. This closes the mechanism behind v0.21.0: notes committed only in the operator checkout are invisible to the isolated worktree and can no longer be silently omitted.
- npm: the committed wasm package metadata now points at the SharpeArena repository and lists only files wasm-pack actually emits.

## [0.21.0] - 2026-08-30

### Changed
- **BREAKING** (`sharpearena` crate only): `sealed_seed` takes a `SealedSalt` instead of a `&[u8]`. The 16-byte floor the sealed derivation's unguessability rests on was documented as something "callers should enforce at the operator boundary", and only the Python binding did: the Rust entry point accepted any slice. The floor now lives in the one constructor every surface goes through. `SealedSalt` also carries no `Serialize`, `Display` or `Deref`, redacts its own `Debug`, and scrubs on drop, so a salt cannot reach a golden fingerprint, a trace line or the provenance manifest by accident. The scrub is best-effort: the crate forbids unsafe code and takes no crypto dependency, so it is a fill plus a black-box hint rather than a volatile write. Migrate with `let salt = SealedSalt::new(bytes)?;` then `sealed_seed(&salt, slot)`. Derived seeds are unchanged and a sealed evaluation replays identically; the pinned golden still holds. A salt under 16 bytes that the Rust path previously accepted is now refused, which is the point.
- py: engine errors carry a stable code and arrive as typed exceptions. Every failure crossing the FFI boundary was a bare `PyValueError`, so invalid input, a parse failure and an engine fault were indistinguishable to a caller, while the Python layer above already had a taxonomy. Rust now prefixes `[CODE] `, and one mapper at the boundary raises `InvalidArgument`, `InvalidJson`, `InvalidSalt`, `DataUnavailable` or `EngineFailure`. All subclass `SharpeArenaError`, itself a `ValueError`, so existing handlers are unaffected. **The codes are a compatibility surface**: an unknown one degrades to `SharpeArenaError` carrying the code verbatim rather than being remapped, which is what lets a wrapper and a wheel be different versions, so codes should be added and never renamed.
- serde: the caller-input types refuse unknown fields. A mistyped operator or scenario key previously deserialized to a default and ran, which for a closed AST over a fixed operator table means a silent substitution rather than an error. Engine *output* types are deliberately left open, so a consumer reading a newer engine's result through an older type still widens instead of failing.

### Fixed
- paper: the provenance manifest is written atomically. A crash mid-write left a truncated manifest where the checker expects either the old one or the new one. The write now goes to an exclusive temp file in the destination directory, is flushed and fsynced, is renamed into place, and the parent directory is fsynced (POSIX only; the rename is atomic on both platforms).
- paper: a source-scope pattern that binds no files is now a refusal. The writer and the checker share one expansion, so a renamed directory would shrink the bound set on both sides at once and the gate would keep reporting OK over a scope that had quietly stopped covering anything. This is the failure that silently disabled a static gate in the codebase this idea came from. The one empty-by-design scope is named rather than inferred. Surfacing it showed both provenance test fixtures covered 2 of 13 canonical patterns, so the writer tests and the release rehearsal ran against trees the real gate now rejects; both fixtures now carry a file per pattern.

### Added
- ci: the npm tarball and the Python wheel are packed, installed into a clean throwaway environment offline, imported, and exercised on every pull request. Every existing release guard verifies identity, that the right version is bound to the right commit and served by the right registry. None of them opens the artifact, so a package that publishes green and fails to import at a consumer was undetectable.
- py: the wheel ships a PEP 561 `py.typed` marker, so the annotations it already carries are visible to a type checker instead of being erased to `Any`. The compiled extension still has no stub, so its own symbols remain untyped.

## [0.20.0] - 2026-08-29

### Changed
- release: one checked driver now owns changelog promotion, the cargo-release version bump, clean provenance rebind, annotated tag validation and an atomic branch-plus-tag push. Its rehearsal mode exercises that exact sequence in an isolated clone without publishing. Direct cargo-release has both tagging and pushing disabled, so it cannot expose an unchecked release by itself.
- repository: `.gitattributes` pins source, paper, JSON, Markdown, YAML and shell files to LF while keeping Windows launcher scripts at CRLF and generated/binary artifacts binary. Switching between Windows Git and WSL no longer creates full-file phantom diffs.

### Fixed
- release: `v0.19.0` is disclosed as historically stale rather than rewritten: its tag points at the version-bump commit, its manifest names an older commit, and six in-scope version files do not match the recorded digests. The corrective path is a new patch release through `scripts/release.py`; the old public tag remains immutable.
- release: dirty-generation manifests are refused by the shared checker and CI. Tags are rejected unless they point at an annotated, provenance-only child of the clean generation commit; every recorded digest and expanded scope must match the tagged tree, and every Rust, Python and npm surface must equal the tag. This catches both the v0.19.0 stale-by-one shape and an impure rebind before any registry job runs.
- release: manifest coverage and semantic metadata are validator policy rather than self-declared input. The writer, working-tree checker and tag validator share exact source, artifact, model-artifact, exclusion, identity, schema, digest, validator and reproduction-entrypoint rules. Both validators reject extra as well as missing records and recompute every exact model identity summary; a missing clean-generation commit or a published tag that is not an ancestor of `origin/main` is a failure.
- security: manually dispatched release tags are passed through a quoted `RELEASE_TAG` environment variable. No GitHub context expression is interpolated into a shell `run:` block, and a structural test protects that boundary against command-shaped tag input. Tag validation emits the exact checked commit SHA and every publishing job checks out that object, closing the tag-check/tag-use race. All release actions and downloaded publishing tools are pinned to immutable revisions, exact versions and, for the manylinux builder, an image digest.
- paper: the appendix and the README stated the tamper-evidence gate without stating its scope. It establishes a property of the commit the job runs on, the tip of a pushed branch and the head of a pull request, and not of every commit in the history: the manifest is bound in a commit of its own after the work it describes, so a commit that moved a source file carries a manifest that has not caught up until the binding commit lands. The appendix now says that, and says what a dirty generation leaves unobservable.
- paper: `check-provenance.py` holds a manifest that records `generated_at_head_dirty: false` to what that claims. Every recorded digest is compared against the bytes committed at `generated_at_head`, read back out of the repository. Flipping the flag by hand previously produced a file indistinguishable from one regenerated on a clean checkout, which was the one field in the manifest that nothing could contradict.

## [0.19.0] - 2026-08-27

### Added
- test: the WebAssembly leg of the byte-identity guarantee is executed rather than assumed. The canonical and clustered scenario pins live in `crates/sharpearena/contract/attestation/scenario-goldens.json`, and three gates read that one file: the native suite, `wasm-pack test --node`, which runs the exported entry point inside a WebAssembly module, and the npm suite, which runs it against the committed `pkg/sharpearena_bg.wasm` the package publishes. Before this the goldens were plain `#[test]` compiled for the host, CI only built the wasm32 target, and `npm test` had no fingerprint assertion, so the shipped binary was published without any gate having recomputed it.
- test: both provenance scripts have tests. They run end to end against a throwaway checkout and cover the unresolved-digest rejection, the line-ending case and the dirty-flag case; the model-artifact scope holds no data in this repository, so neither half had been exercised.
- test: three `plan_sha256` digests are pinned by moving one bound field at a time, so dropping a field from a hashed payload fails instead of passing.
- ci: the evidence-provenance check runs on every push to main and every pull request, and the wasm32 scenario goldens run on the ubuntu leg.

### Changed
- npm: `pkg/package.json` carried version 0.0.6 against a 0.18.0 wrapper. It now carries the crate version, and a test pins both it and the wrapper to the workspace version, so the published wasm package cannot drift from the crate it was built from.
- py: `pip install sharpearena[minari]` declared only `minari`, which reproduces the environment CI had while every Minari test skipped: h5py sits behind minari's `hdf5` extra, jax behind `create`, and its HDF5 storage imports PIL without declaring pillow at all. The extra is now `minari[create,hdf5]` plus pillow, and tests hold it and `ci-requirements.txt` in agreement.

### Fixed
- paper: provenance digests are taken with CRLF collapsed to LF for text files, so the manifest validates on a `core.autocrlf` checkout. Twenty files read as mismatches on Windows and none of them were real drift.
- paper: `check-provenance.py` shares one rule module with `make-provenance.py`, so a model identity file whose checkpoint digest, quantization, server or server version reads as unresolved is now refused by the validator as well as the writer. It also re-derives `generated_at_head_dirty` instead of believing it, and fails a manifest claiming a clean generation against a tree with uncommitted work.
- test: every strategy-DSL indicator is pinned to its exact value rather than to a one-sided inequality. The 0.18.0 pins had up to 4.7x slack, so a volatility returning a sample rather than population deviation, or an RSI returning 99 rather than 100, passed unchanged. Boolean operators now carry a false-side case.
- test: the assertions that could not fail are gone. `generated_code_executed is False` asserted a literal written by the evidence builder itself and is now backed by an AST scan of the modules on the path from model output to decision plus a refused executable indicator name; the credential test asserted a secret was absent from a dict built out of eight named keys and now pins that key set with the secret genuinely on the wire; and four truthiness-only digest assertions are recomputed independently.

## [0.18.0] - 2026-08-26

### Added
- py: the local-model record now binds an immutable publisher revision, model artifact and runtime identity, context and optional thinking budgets, accelerator details, raw responses and hashes, provider-token availability, retry count, and explicit unresolved values for backend facts that cannot be observed. The release provenance manifest has a separately validated model-artifact scope that exposes checkpoint digest, quantization, server and server version. The scope is empty in this repository, so an empty list means no model result has entered the paper rather than that model provenance was omitted.
- py: the forward paper arm now opens its public commitment into the exact SharpeBench `RevealedEntry` shape. A shared fixture is checked by both Python and the published Rust `sharpebench-attest` primitive, so delimiter or hashing drift fails cross-language CI.
- test: real loopback transport tests cover invalid JSON, HTTP failure, redirect refusal, unreachable endpoints, concurrent lane ordering and per-lane faults. Field shards are executed and recombined, every strategy-DSL indicator and Boolean operator is exercised against a one-sided threshold, and all terminal field-failure branches are exercised. (The thresholds were not tight; see Unreleased, where they became equalities.)

### Changed
- py: sparse `Decision.orders` now preserve the current weight of omitted symbols. Confidence is recorded only when the model supplied it; no synthetic 0.5 enters calibration evidence. Independent field evidence requires a public URL, immutable source revision and license, while host and unverified entries remain runnable but cannot cross the SharpeBench bridge.
- py: generated-strategy evidence is append-only JSONL. Every raw trial first enters a manifest-bound ordinal ledger, selection candidates cross the benchmark boundary, and repetitions remain the explicit pass^k axis while execution noise stays one seed per recorded run.
- ci: Python optional conformance dependencies are pinned and installed in CI, eliminating environment-dependent silent skips.
- py: about twenty-five names became public API through `__all__`, among them `LocalAgentError` and the `ModelHttpError` / `ModelTransportError` / `ModelResponseError` / `DecisionResponseError` split, `DecisionModel`, `FieldCell`, `InferenceOutcome`, `InferenceResult`, `OpenAICompatibleClient`, `load_identity_manifest`, `CandidateRejection`, `GenerationResult`, `StrategyGenerator`, `StrategyProtocolError`, `evaluate_condition`, `parse_generated_pool`, `strategy_decision`, `make_forward_commitment`, `prepare_forward_window_reveal` and `target_weights_to_orders`.
- mcp: `step` before `reset` is a named state. The tool returns `{"error": "episode_not_reset", "environment_advanced": false}` instead of acting on an absent observation, which is a new error contract on a shipped tool surface.
- py: the `nonpositive-equity` refusal is removed from the paper-execution risk guard. It was unreachable: `AccountSnapshot.__post_init__` requires finite and strictly positive equity and `reconcile_account` is the only mutator, `_projected_gross` keeps its own `equity <= 0` guard, and the daily-loss branch fires at zero equity regardless. A removed deny-list branch belongs in a changelog even when it was dead.
- cli: `sharpearena-ollama-shim` and the OpenAI-compatible shim take `--context-tokens`.

### Fixed
- py: `sharpearena.__version__` reported `0.16.0`. The v0.17.0 release therefore shipped a package that identified itself as two versions older than its own metadata; it now reports the workspace version.
- py: model-server failures retain typed HTTP, transport, response or Decision fault classes and the raw-response hash where bytes existed. Unsupported numeric thinking budgets fail before a request is sent.
- py: Binance and Alpaca market-data adapters reject malformed payloads consistently, and their complete OHLCV mappings and exact request normalization are tested.
- docs/paper: containment, host-side risk, target/action semantics, forward commitment, OpenAI-compatible serving and reproducibility claims now match the shipped boundaries.

## [0.17.0] - 2026-08-26

### Added
- py: `EdgeManifest`, a closed schema binding a generated candidate to its hypothesis, the mechanism it claims, the regimes and instruments it claims them in, its invariants, quantitative kill conditions and a verification plan. Falsifiability is part of the candidate artifact instead of prose written after selection. The schema is closed: a missing required field invalidates the candidate rather than synthesizing a default, and every threshold carries an explicit unit drawn from a closed enum, so a table cannot mix basis points, dollars and unit fractions in one untyped column. The manifest is recorded with the raw candidate and its trial ordinal, before validation or deduplication, and kill conditions are evaluated only outside the selection sample ([89c77cf](https://github.com/general-liquidity/sharpearena/commit/89c77cf)).
- py: strict silver-to-gold trace promotion introduced strict trace loading, deterministic lineage fingerprints, an immutable silver queue and recorded operator decisions ([94197b3](https://github.com/general-liquidity/sharpearena/commit/94197b3)). This initial format froze a minimized diagnostic output and its expected invariant; it did not rerun the producing environment. Executable producer regressions require the later [V2 migration](docs/trace-promotion.md). The exploratory trace reader remains permissive.
- py: a counterfactual ledger used by the paper-execution arm. Every intended paper order gets a record whether it was executed, resized, refused or not submitted, so the gap between what was considered and what was executed is measurable rather than invisible. The historical local-field scheduler does not yet instantiate it because the native target-weight step surface does not expose the per-order fill quantities the ledger requires ([12c1d94](https://github.com/general-liquidity/sharpearena/commit/12c1d94)).
- py: `submission_unknown` is a representable paper-execution state. A forward order could previously be submitted, acknowledged, filled or rejected, but there was no way to say the submission got no verdict at all. The state is reachable only from `submitted` and leaves only to `reconciled_accepted` or `reconciled_absent`; ack latency is `None` until a real acknowledgment arrives and is computed from two recorded timestamps. A replacement is permitted only after the broker confirms absence, queried by the deterministic client order id, and exactly once; a broker that cannot be queried raises rather than resolving anything, so an unanswerable query can never be mistaken for a confirmed absence. The store is written before the submit call, on the unknown transition and after every reconciliation, so an order left unresolved by a crash is still unresolved after a restart rather than silently resubmitted. Account state, previously read from the plan file and never reconciled, is now reconciled against the broker while keeping the session anchor and ratcheting peak equity. Every transition and the hash of each raw broker acknowledgment reaches the forward evidence, which stays distinct from deterministic backtest evidence and carries no replay guarantee. No real-capital path is added: the origin is validated and then reassigned unconditionally to the paper host, both new calls are GETs that read state, and the deny-first risk guard, redirect refusal and market-only restriction are untouched ([ee32c33](https://github.com/general-liquidity/sharpearena/commit/ee32c33)).

### Changed
- paper: `paper/evidence/provenance.json` is re-pinned over this work and passes at 117 sources and 29 artifacts ([4c5cb88](https://github.com/general-liquidity/sharpearena/commit/4c5cb88)).

### Fixed
- transport: a masked hold is a failed cell, never a return series. The external transports cannot signal an error through the `Agent` trait, so a wire fault returned an empty-orders hold and recorded the fault into a `TransportHealth`. Against the native engine an empty-orders decision is a **true hold**: the position persists. A wedged agent therefore rode its last position for the rest of the window, the run completed, and it yielded a return series indistinguishable from a deliberately conservative agent's. The health record was the only mitigation, and the crate re-exported neither `TransportDiagnostics` nor `TransportHealth`, so no consumer could name the type, let alone read it; a repository-wide search found zero readers. `transport_gate` is the reader: `run_backtest_checked` runs an external agent and converts any recorded fault into a typed failed `CellOutcome`, and the diagnostics types are re-exported alongside the transports they describe. A failure is evidence, never a hold ([7d633d7](https://github.com/general-liquidity/sharpearena/commit/7d633d7)).

### Known limitations
- py: partial-fill accumulation in the paper arm is last-write-wins rather than summing fill deltas, so a sequence of partial fills records the last reported quantity instead of the accumulated one.
- py: `reconcile_all` has no retry. An unanswerable broker query raises and halts the run, which is the safe direction, but it stops a session on a flaky broker.

## [0.16.0] - 2026-08-26

### Added
- py: a local open-weight field runner with a fixed prompt scaffold, constrained Ollama inference, strict canonical `Decision` validation, native vector stepping, cadence/thinking controls, stable sharding, append-only resume, exact process traces and model/runtime provenance; `sharpearena-compile-bench` validates complete journals and emits ordinary SharpeBench submissions without introducing a reverse package dependency.
- py: a closed, non-executable strategy DSL whose host records every raw generated candidate, derives the deflation trial count from observed generation, selects on a validation split and evaluates only the winner on a disjoint test split.
- py: a separate forward paper-trading evidence class with read-only Binance/Alpaca market data, in-memory or Alpaca-paper-only submission, deny-first host-side risk preflight, append-only decision/order/refusal evidence and a SharpeBench-compatible commitment with a separate private reveal preimage. No real-capital endpoint or override exists.
- docs: local-agent architecture, August 2026 frontier-model/server matrix, sandbox-and-environment research, and an end-to-end Gordon portability assessment. The Gordon report recommends no code port into the default scaffold.

### Changed
- docs/paper: state the directed composition explicitly: SharpeArena owns the environment and sandbox, a validated artifact crosses the boundary, and SharpeBench owns field-level scoring. The build is distinguished from the still-unrun local-model experiment.
- paper: the companion citation reads SharpeBench version 0.11.0.
- paper: `paper/evidence/provenance.json` is regenerated against the current tree and its source snapshot excludes build outputs (`target/`, `.venv/`, `__pycache__/`), so the manifest is reproducible across machines; `paper/src/check-provenance.py` validates it and exits nonzero on any mismatch.
- paper: `04-contract.tex` states the per-runtime golden coverage exactly (native and Python assert all seven, WebAssembly asserts the canonical and clustered scenarios); the F1 pass^k difference half-width is corrected to 0.35 at the stated p = 1/2 convention; the positive control notes that the fourth familywise-positive cell clears zero at the boundary.
- market_making: the closed-form reference quoting policy is exported as `closed_form_reference_policy`; `analytically_optimal_policy` is kept as a deprecated alias, so the public symbol no longer asserts an optimality the docstrings retract.

### Fixed
- py: MCP, `verifiers`, and local-model execution now share the canonical fail-closed decision parser. Unknown or duplicate symbols, malformed actions, and non-finite or out-of-range weights return typed faults without advancing the environment instead of silently becoming a different or flat action. The signed target is authoritative: an action label never invents a sign constraint, because `sell` may reduce a long and `buy` may cover a short.

## [0.15.0] - 2026-08-25

### Added
- py: two pyo3 entry points expose the native scenario serialization, and `crates/sharpearena-py/tests/test_python_golden.py` recomputes FNV-1a in pure Python to assert all seven committed scenario goldens plus determinism through the bindings ([c4b5785](https://github.com/general-liquidity/sharpearena/commit/c4b5785)).
- paper: the witness artifact serializes all five noise paths per cell under `noise_replicates`, which is what the witness table summarizes ([c4b5785](https://github.com/general-liquidity/sharpearena/commit/c4b5785)).

### Changed
- paper: the re-review residuals are closed. No site classifies an F3 cell by the single realized 0.34 gap; cells are read only through their seed-paired bootstrap intervals. The experiments preamble gains a findings map (ten findings across fifteen subsections), scoping statement 1 separates the tier-generator findings from F2, F5 and F6, the positive control separates its three granularities, F2 reports its minimum detectable effect, F8 drops "more often than not" for raw and resolved counts, pass^k and clean-rate differences carry binomial widths, and the provenance hash is stated once ([c4b5785](https://github.com/general-liquidity/sharpearena/commit/c4b5785)).
- README: the witness threshold and the market-making cost figures are restated from `witness.json` and `f2-regret.json` ([c4b5785](https://github.com/general-liquidity/sharpearena/commit/c4b5785)).
- paper: the companion citation reads SharpeBench version 0.9.0 ([c4b5785](https://github.com/general-liquidity/sharpearena/commit/c4b5785)).

## [0.14.0] - 2026-08-25

### Added
- adverse_selection: an endogenous arm (`EndogenousImpact`, `compare_endogenous_arms`) in which informed meta-order flow moves the mid through the engine's permanent-impact law (cross-checked against the native clearing engine to 1e-12); makers still profit against informed flow at the default calibration, the sampled informed level changes sign between the lambda 0.2 and 0.3 grid points, and the informed-uninformed gap survives the whole sweep ([b750c51](https://github.com/general-liquidity/sharpearena/commit/b750c51)).
- manipulation: `side` on the asymmetric schedules (mirrored short round trips) and the 60-cell extended sweep over push size, lambda, leg length, hold, short side and follower gain, corrected over the global 195-cell family; the strongest sampled cell is the 45:5 slow-accumulate schedule under concave impact, and followers destroy the manipulator's profit ([b750c51](https://github.com/general-liquidity/sharpearena/commit/b750c51)).
- manipulation: a fixed-cell 32-fresh-seed confirmation of the selected positive-control schedule (+26.3e-4, [23.7, 28.9]e-4) ([b750c51](https://github.com/general-liquidity/sharpearena/commit/b750c51)).
- realism: the absolute-return autocorrelation check now uses a reproducible IID-null calibration of the finite-panel estimator instead of a fixed threshold at zero, and aggregational Gaussianity tests reduction in absolute excess kurtosis so platykurtic tape converging to Gaussian is not failed by definition; Fano stays exploratory ([b750c51](https://github.com/general-liquidity/sharpearena/commit/b750c51)).
- scenario_gen, paper: the Calm-tier tail calibration sweep (99 cells, pre-declared selection rule, disjoint confirmation band); under the calibrated checks no Calm configuration qualifies as certified and the candidate knobs are shipped as `CALM_CALIBRATION_CANDIDATE_KNOBS` with a test that they do not masquerade as a preset ([b750c51](https://github.com/general-liquidity/sharpearena/commit/b750c51)).

### Changed
- paper: F4 recalibrated (canonical panels 1/24), F3 reports bootstrap intervals instead of a single-gap noise floor, the witness and F3 seed bands are named as the gap-band subset they are, the abstract no longer claims Python bindings are byte-pinned, and the F5 extension intervals use the global family; README aligned ([b750c51](https://github.com/general-liquidity/sharpearena/commit/b750c51)).

## [0.13.0] - 2026-08-25

### Added
- scenario_gen: opt-in clustered jump bursts (`jump_burst_probability`, `jump_burst_persistence`, `jump_burst_size`), a deterministic post-pass that raises the Fano intermittency statistic while the zero-knob golden path stays byte-identical; threaded through the pyo3 constructors, `SharpeArenaEnv`, the vector env and `build_scenario_dataset` ([2e9c8b4](https://github.com/general-liquidity/sharpearena/commit/2e9c8b4)).
- python: `splitmix_inversion`, exact SplitMix64 finalizer inversion primitives that make the generator-inversion boundary reproducible: one full finalizer output inverts exactly, while the published 53-bit unit leaves 2^11 candidate states before the price transform ([2e9c8b4](https://github.com/general-liquidity/sharpearena/commit/2e9c8b4)).
- paper: `paper/evidence/provenance.json` records the Git parent, a content hash over the source snapshot and the digest of every evidence and figure artifact ([7348c82](https://github.com/general-liquidity/sharpearena/commit/7348c82)).

### Changed
- paper: re-derived claims and evidence. The nonlinear-impact branch applies the exponent to dimensionless crowd flow with a scale-invariance regression test; the positive control reports Bonferroni familywise intervals over its 135-cell search alongside pointwise ones; the realism gate is the conjunction of three calibrated directional checks with Fano reported as an exploratory proxy (2 of 24 canonical panels pass); the witness producer enforces coarse-grid monotonicity before bisection ([7348c82](https://github.com/general-liquidity/sharpearena/commit/7348c82)).
- paper: the companion citation reads SharpeBench version 0.8.0 ([aec2e48](https://github.com/general-liquidity/sharpearena/commit/aec2e48)).

### Fixed
- py: the binding satisfies the clippy gate ([9f16e9f](https://github.com/general-liquidity/sharpearena/commit/9f16e9f)).

## [0.12.0] - 2026-08-24
### Added
- scenario_gen: `sealed_seed(salt, slot)`, an opt-in keyed derivation of held-out evaluation seeds into `[EVAL_SEED_BASE, 2^64)` from a secret salt (FNV-1a digest plus SplitMix64 finalizer rounds, PRF-style, not a certified MAC), exposed through pyo3 and as `sealed_eval_seeds(salt)` / `evaluate_eval_set(salt=...)` in Python; disjointness from the train band holds by construction without the salt, and the public set, its version string and its regression snapshot are untouched. Paper: the predictability probe's band scan recovers 16/16 public seeds and 0/16 sealed seeds, and the revealed salt replays 16/16 ([93b0a73](https://github.com/general-liquidity/sharpearena/commit/93b0a73)).
- manipulation: `AsymmetricSchedule` (leg durations plus a block fraction, the symmetric schedule recovered as a member) and the paper's positive control: under concave impact at exponent 0.5 a slow-accumulate, block-liquidate round trip is profitable with a CI clear of zero on the follower-free arm, exponent 0.7 shows the theory's ordering without profit, and all 45 linear-impact points are negative with time-reversal symmetry; the existing `linear` and `concave` evidence keys are byte-identical ([93b0a73](https://github.com/general-liquidity/sharpearena/commit/93b0a73)).
- paper: rank-eligibility existence witness. An out-of-band oracle signal of controlled strength, consumed by `sign_follow` and `deadband_hold`, opens the kernel's gates on every tier; pass^k on every seed is the binding leg at all ten attained boundaries, and Calm every-bar trading cannot pass on costs alone even for a perfect oracle ([93b0a73](https://github.com/general-liquidity/sharpearena/commit/93b0a73)).

### Changed
- paper: the three fragments are integrated into the experiments section; the abstract, introduction, limitations, command appendix and README reflect the positive control, sealed seeds and witness ([93b0a73](https://github.com/general-liquidity/sharpearena/commit/93b0a73)).
- paper: the companion citation reads SharpeBench version 0.7.0 ([b7193fa](https://github.com/general-liquidity/sharpearena/commit/b7193fa)).
- chore: build artifacts and bytecode untracked and ignored ([5a94d70](https://github.com/general-liquidity/sharpearena/commit/5a94d70), [18a37da](https://github.com/general-liquidity/sharpearena/commit/18a37da)).

## [0.11.1] - 2026-08-24

### Fixed
- release: the workspace-excluded registry manifests (`sharpearena-py` Cargo.toml and pyproject, `__version__`, npm `package.json`) are tracked at the release version ([92dd3bf](https://github.com/general-liquidity/sharpearena/commit/92dd3bf)).
- release: the workflow accepts a `release_tag` input so a recovery or verify run targets one existing tag; every job checks out that tag ([7fdc7ec](https://github.com/general-liquidity/sharpearena/commit/7fdc7ec)).

## [0.11.0] - 2026-08-24

### Added
- market: `clear_bar_concave` and `MarketClearing::step_concave` take an `impact_exponent` applied to the permanent (Kyle) flow term only; `1.0` is bit-identical to the linear path and never touches the golden hashes, below one gives concave impact on a separate `powf` path. Exposed as `impact_exponent` on `PyMarketClearing`, `EndogenousMarketEnv` and the manipulation probe ([f8840f2](https://github.com/general-liquidity/sharpearena/commit/f8840f2)).
- paper: concave-impact ablation of the manipulation probe (exponents 0.5 and 0.7) and a generator predictability probe (unconditional baseline, ridge AR(5) adversary, known-seed oracle, and a bounded seed-band scan), with evidence, figures and the two section fragments ([f8840f2](https://github.com/general-liquidity/sharpearena/commit/f8840f2)).
- docs: `EVALUATION.md` states that disjoint is not secret (a public bounded seed band is enumerable) and that the canonical setting is `impact_exponent=1.0` ([f8840f2](https://github.com/general-liquidity/sharpearena/commit/f8840f2)).

### Changed
- paper: five-seat panel revision. The eight findings are framed as instrument calibrations on tape the realism gate fails 23 of 24 times at the canonical configuration; leak-freedom claims are scoped to the interface boundary; the ecology probe replicated over eight seeds retracts the single-seed dethronement headline (the shock-driven winner replacement occurs on 1 of 8 seeds); confidence intervals added to F2, F3, F5 and F6 ([cce2460](https://github.com/general-liquidity/sharpearena/commit/cce2460)).

## [0.10.0] - 2026-08-24

### Added
- scenario_gen: opt-in `vol_clustering` field on `ScenarioSpec` (serde default `0.0`, byte-identical off) applying an EMA persistence state over realized absolute deviations with mul/add/div/max arithmetic; threaded through `LaneConfig`, the pyo3 constructors, `SharpeArenaEnv`, the vector env and `build_scenario_dataset`; a sixth golden pins the clustered Hard panel ([e9088b7](https://github.com/general-liquidity/sharpearena/commit/e9088b7)).
- test: the eval-seeds regression gate is armed with a committed reference snapshot (eight named held-out seeds, three tiers) ([eece1ac](https://github.com/general-liquidity/sharpearena/commit/eece1ac)).

## [0.9.0] - 2026-08-24

### Added
- py: `PyMarketClearing` takes `lambda_radius` / `eta_radius` / `correlation` for the elliptic uncertainty set and steps through `step_robust`; `EndogenousMarketEnv` gains an opt-in `uncertainty` kwarg ([34ae9c7](https://github.com/general-liquidity/sharpearena/commit/34ae9c7)).
- py: ten stranded public names re-exported (ecology `classify_outcomes`, the deferred-claims trio, the risk-aware reward trio, the behavioral counterparties) and the `mcp` optional extra declared ([fe03149](https://github.com/general-liquidity/sharpearena/commit/fe03149)).
- paper: scaffold, then the evidence run and finished draft with eight findings, titled "SharpeArena: The Point-in-Time (PIT) RL Environment for Trading Agents" ([a34837b](https://github.com/general-liquidity/sharpearena/commit/a34837b), [70fb02c](https://github.com/general-liquidity/sharpearena/commit/70fb02c)).

### Changed
- kernel: sharpebench-sim/protocol/core upgraded from 0.0.8 to 0.5.0; `leaderboard_ci` mirrors the kernel's units fix (annualized prior converted per period once). `EVALUATION.md` regenerated: every baseline had scored 0.0000 deflated Sharpe as an artifact; under the corrected kernel drift saturates DSR on Calm and nothing is rank-eligible on pass^k ([34ae9c7](https://github.com/general-liquidity/sharpearena/commit/34ae9c7)).
- docs: every stale claim corrected against the tree (nine undocumented capabilities added to the README table, the false eval-leak caveat removed from the training docs, an npm registry README) ([b84d9f5](https://github.com/general-liquidity/sharpearena/commit/b84d9f5)).
- ci: per-ref concurrency, job timeouts, caches, a three-OS matrix for the Rust job, a cargo-deny leg for the excluded `sharpearena-py` tree, and PyPI build provenance ([f686e4a](https://github.com/general-liquidity/sharpearena/commit/f686e4a), [4719d13](https://github.com/general-liquidity/sharpearena/commit/4719d13), [46d94aa](https://github.com/general-liquidity/sharpearena/commit/46d94aa)).

## [0.8.0] - 2026-08-20

### Added
- py: `risk_aware` and `time_inhomogeneous_vol_aversion` reward schemes (per-bar risk pricing from a causal EMA conditional volatility); `DispositionEffectPolicy` and `OverconfidentPolicy` behavioral counterparties in a separate `BEHAVIORAL_POLICIES` registry ([ddf0a5b](https://github.com/general-liquidity/sharpearena/commit/ddf0a5b)).
- py: adverse-selection scenario (informed meta-orders against a paired uninformed control, exact markout decomposition) and the manipulation red-team probe with impact-boundary and size-response sweeps ([88cbadf](https://github.com/general-liquidity/sharpearena/commit/88cbadf)).
- market: opt-in `EllipticUncertaintySet` over the Kyle / Almgren-Chriss coefficients; `clear_bar_robust` clears at the closed-form worst case, and `clear_bar` is the `None` case, proven byte-identical ([ae116fa](https://github.com/general-liquidity/sharpearena/commit/ae116fa)).
- py: `run_ecology` replicator population dynamics with innovation and shocks, `classify_outcomes`, `detect_coalitions`; `DeferredDesk` deferred-claims commitment and `resolve_claims` scoring ([49e9d6c](https://github.com/general-liquidity/sharpearena/commit/49e9d6c)).

### Changed
- ci: the excluded `sharpearena-py` crate is linted with rustfmt and clippy from inside its directory ([94be03c](https://github.com/general-liquidity/sharpearena/commit/94be03c), [a866502](https://github.com/general-liquidity/sharpearena/commit/a866502)).

### Fixed
- release: version rewrites for `package.json`, `pyproject.toml`, the pyo3 crate and `__version__`; manifest-versus-tag assertions before publish; a verify job over crates.io, npm and PyPI ([d682af7](https://github.com/general-liquidity/sharpearena/commit/d682af7), [880f8f5](https://github.com/general-liquidity/sharpearena/commit/880f8f5), [0d6ba04](https://github.com/general-liquidity/sharpearena/commit/0d6ba04)).

## [0.7.0] - 2026-07-20

### Added
- scenario_gen, py: `cross_regime_split` / `cross_regime_transfer` zero-shot transfer protocol (seed band fixed, tier swapped) ([956d32e](https://github.com/general-liquidity/sharpearena/commit/956d32e), [826aeb0](https://github.com/general-liquidity/sharpearena/commit/826aeb0)).
- curriculum, py: `AdaptiveCurriculum` / `AdaptiveScheduler` PLR difficulty targeting by online solve rate ([ab1e371](https://github.com/general-liquidity/sharpearena/commit/ab1e371), [826aeb0](https://github.com/general-liquidity/sharpearena/commit/826aeb0)).
- eval, py: `leaderboard_ci` seed-paired bootstrap CI and paired-difference test on the deflated Sharpe; `bootstrap_dsr_ci` / `paired_dsr_diff` bindings; `run_baselines` attaches a CI per row and `pairwise_significance` labels adjacent pairs ([e73100e](https://github.com/general-liquidity/sharpearena/commit/e73100e), [64ffc10](https://github.com/general-liquidity/sharpearena/commit/64ffc10), [647844e](https://github.com/general-liquidity/sharpearena/commit/647844e)).
- market, py: `ObservationRichness` information-disclosure axis (`data_poor` / `standard` / `data_rich`) orthogonal to regime; `standard` is byte-identical to the historical stream ([ec718c5](https://github.com/general-liquidity/sharpearena/commit/ec718c5), [b654e1d](https://github.com/general-liquidity/sharpearena/commit/b654e1d)).
- docs: `EVALUATION.md` sections for cross-regime transfer, statistical confidence and information disclosure ([7e36488](https://github.com/general-liquidity/sharpearena/commit/7e36488), [dc9e605](https://github.com/general-liquidity/sharpearena/commit/dc9e605), [6bdeb1a](https://github.com/general-liquidity/sharpearena/commit/6bdeb1a)).

### Changed
- **Breaking rename**: OpenOutcry becomes SharpeArena across the crate, the Python distribution, the wasm/npm package and every identifier. The wire contract is unchanged, so conformant agents stay conformant ([80ff730](https://github.com/general-liquidity/sharpearena/commit/80ff730), [43fe55e](https://github.com/general-liquidity/sharpearena/commit/43fe55e)).

### Fixed
- wasm: artifacts rebuilt from source after the rename corrupted the committed binary ([03bf1ce](https://github.com/general-liquidity/sharpearena/commit/03bf1ce)).
- deps: crossbeam-epoch 0.9.20 for RUSTSEC-2026-0204 ([cfaff11](https://github.com/general-liquidity/sharpearena/commit/cfaff11)).

## [0.6.1] - 2026-07-03

### Added
- lob, py: `OrderBook::uncross` single-price call-auction clearing and the read-only `sweep_cost` walk, exposed on `PyOrderBook` ([11856c8](https://github.com/general-liquidity/sharpearena/commit/11856c8), [4dd55b6](https://github.com/general-liquidity/sharpearena/commit/4dd55b6)).
- realism: `stylized_facts` / `certify_realism` diagnostic (fat tails, volatility clustering, Zumbach asymmetry, gain/loss skew, aggregational Gaussianity, Fano intermittency) with a Hard/Extreme-fatter-than-Calm test ([07bf407](https://github.com/general-liquidity/sharpearena/commit/07bf407), [df39719](https://github.com/general-liquidity/sharpearena/commit/df39719)).
- risk: `CrossSectionalDeleverage` breadth-based circuit breaker ([8386ac0](https://github.com/general-liquidity/sharpearena/commit/8386ac0)).
- eval: `classify_episode_failure` / `rollup_failure_modes` deterministic episode-failure taxonomy ([6db4a4c](https://github.com/general-liquidity/sharpearena/commit/6db4a4c)).
- obs: `KalmanSpreadObservation` (delta-Kalman hedge ratio for the cointegrated-pairs scenario) and `KalmanTrendObservation` (constant-velocity filter) ([aa6378b](https://github.com/general-liquidity/sharpearena/commit/aa6378b), [4f36a8b](https://github.com/general-liquidity/sharpearena/commit/4f36a8b)).

## [0.6.0] - 2026-06-27

### Added
- market: deterministic integer-tick limit-order-book matching engine (price-time priority, market/limit/cancel/modify, depth ladder, microprice, queue imbalance) with `PyOrderBook` and the PettingZoo `LOBMarketEnv` ([affe9cf](https://github.com/general-liquidity/sharpearena/commit/affe9cf), [30c8f1a](https://github.com/general-liquidity/sharpearena/commit/30c8f1a)).
- env: sharpebench-sim 0.0.8 consumed; `clone_state` / `restore_state` give `CheckpointableEnv` a replay-free native fast path that agrees byte-for-byte with replay ([e23f155](https://github.com/general-liquidity/sharpearena/commit/e23f155)).

## [0.5.0] - 2026-06-26

### Added
- env: `LiquidationCascadeEnv` margin-call / forced-reduce / cascade-impact wrapper ([867aa8e](https://github.com/general-liquidity/sharpearena/commit/867aa8e)).
- eval: reward-misspecification negative-control track (raw PnL, win rate, indicator-shaped, recency) with `demonstrate_punishment` ([366b698](https://github.com/general-liquidity/sharpearena/commit/366b698)).

## [0.4.0] - 2026-06-26

### Added
- env: `MarketMakingEnv` with the closed-form Avellaneda-Stoikov optimal policy as a committed baseline and `mm_regret`; `ExecutionEnv` (VWAP/TWAP implementation shortfall); `PortfolioEnv` (simplex allocation) ([cf4eeab](https://github.com/general-liquidity/sharpearena/commit/cf4eeab), [c97e277](https://github.com/general-liquidity/sharpearena/commit/c97e277), [831efdb](https://github.com/general-liquidity/sharpearena/commit/831efdb)).
- eval: `calibrated_forecast` and `forecast_skill_curve`, a forecast-quality axis with exactly known OOS R2 (eval-only) ([55018ee](https://github.com/general-liquidity/sharpearena/commit/55018ee)).
- obs: `MultiTimescaleMomentum`, `RollingCovarianceObservation`, `TimeToHorizonObservation`, `CounterfactualInfo` ([6f216c3](https://github.com/general-liquidity/sharpearena/commit/6f216c3)).
- data: gap-aware contiguous-block episode sampling for frozen CSVs ([55e40b0](https://github.com/general-liquidity/sharpearena/commit/55e40b0)).
- market: `vol_scale` widens temporary impact with trailing realized variance (`0` is bit-identical) ([0255af9](https://github.com/general-liquidity/sharpearena/commit/0255af9)).

## [0.3.0] - 2026-06-26

### Added
- env: `step_async` / `step_wait` on the vector env with a batched-equals-scalar equivalence test; `CurriculumEnv` / `regime_curriculum`; `PreprocessingConfig` with `CANONICAL_PREPROCESSING`; `EVAL_SEEDS` named held-out set with `assert_no_regression`; `to_minari_train_test` over disjoint seed bands ([d6b87f1](https://github.com/general-liquidity/sharpearena/commit/d6b87f1), [65c48af](https://github.com/general-liquidity/sharpearena/commit/65c48af), [4740cdf](https://github.com/general-liquidity/sharpearena/commit/4740cdf), [b3007a9](https://github.com/general-liquidity/sharpearena/commit/b3007a9), [7dc1e4d](https://github.com/general-liquidity/sharpearena/commit/7dc1e4d)).
- train: reward-scheme registry (differential Sharpe, Sortino, drawdown-penalized, turnover-penalized, loss-averse) via `load_environment(reward_scheme=)`; `PairsConvergence` mandate style and `max_inventory` cap ([d0dae5f](https://github.com/general-liquidity/sharpearena/commit/d0dae5f)).
- obs: `CausalIndicatorObservation` (RSI/SMA/EMA/MACD/Bollinger/realized vol), `SpreadObservation`, `SyntheticNewsObservation` ([5c2419f](https://github.com/general-liquidity/sharpearena/commit/5c2419f), [8f6a2ba](https://github.com/general-liquidity/sharpearena/commit/8f6a2ba), [1cfc245](https://github.com/general-liquidity/sharpearena/commit/1cfc245)).
- scenario: `CointegratedPairs` and `RegimeShift` generator modes, golden-hashed ([8f6a2ba](https://github.com/general-liquidity/sharpearena/commit/8f6a2ba)).
- eval: full risk/profit metrics panel on `RunMetrics`; `MinVariance` / `MaxSharpe` / `KellyVolTarget` baselines, `evaluate_per_regime`, `radar_score` ([cab0162](https://github.com/general-liquidity/sharpearena/commit/cab0162), [0d9492f](https://github.com/general-liquidity/sharpearena/commit/0d9492f)).
- env: `DrawdownStopper` and `TurbulenceHalt` risk wrappers; `DiscreteAction` adapter ([2b0aea8](https://github.com/general-liquidity/sharpearena/commit/2b0aea8), [8aeea26](https://github.com/general-liquidity/sharpearena/commit/8aeea26)).

## [0.2.0] - 2026-06-26

### Added
- env: trainable `verifiers` `MultiTurnEnv` stepping the market per bar, the Procgen-style seeded scenario generator with `train_test_split` and a cross-runtime golden hash, gym conformance (`terminated` vs `truncated`, `validate_decision_json`, `check_env`), point-in-time-safe wrappers, `generalization_gap` ([b90f427](https://github.com/general-liquidity/sharpearena/commit/b90f427)).
- env: `VecTradingEnv` (rayon lockstep lanes), the prime-rl GRPO example, the MCP server, `LookaheadGuard`, versioned JSONL rollout traces and `RunMetrics` ([9072f4d](https://github.com/general-liquidity/sharpearena/commit/9072f4d)).
- scenario: Hard / Extreme volatility-and-jump tiers with mul/add/div/max arithmetic; `reset(seed)` selects a scenario ([f93bdf7](https://github.com/general-liquidity/sharpearena/commit/f93bdf7)).
- env: Gymnasium registration with versioned IDs, `AutoresetMode`, split seeding, Minari export, vector wrappers, `ExecutionNoiseWrapper`, the PettingZoo competition env, per-scenario mandates with a mandate-conditioned rubric, and `EVALUATION.md` with a baseline leaderboard ([81a4f98](https://github.com/general-liquidity/sharpearena/commit/81a4f98)).
- env: `CheckpointableEnv` replay-based clone/restore/branch and the stateless `FuncEnv` ([897247f](https://github.com/general-liquidity/sharpearena/commit/897247f), [df1c781](https://github.com/general-liquidity/sharpearena/commit/df1c781)).
- market: the endogenous price-impact market (Kyle permanent plus Almgren-Chriss temporary impact) as `PyMarketClearing` and `EndogenousMarketEnv`; mandate sampling and execution noise moved into the Rust core ([79ed8c3](https://github.com/general-liquidity/sharpearena/commit/79ed8c3)).

### Changed
- docs: README reflects the full feature set with no em-dashes, and adds TS/npm, vectorized and wrapper examples ([7b783c9](https://github.com/general-liquidity/sharpearena/commit/7b783c9), [5d7da98](https://github.com/general-liquidity/sharpearena/commit/5d7da98), [54cdfdc](https://github.com/general-liquidity/sharpearena/commit/54cdfdc), [b37309f](https://github.com/general-liquidity/sharpearena/commit/b37309f)).

### Fixed
- ci: maturin sdist no longer leaks the sccache wrapper ([a9f973b](https://github.com/general-liquidity/sharpearena/commit/a9f973b)).
- release: npm repository URL corrected (it pointed at sharpebench and failed provenance validation); PyPI publish is `skip-existing` ([0c8cc18](https://github.com/general-liquidity/sharpearena/commit/0c8cc18)).

## [0.1.0] - 2026-06-26

First published release, as OpenOutcry.

### Added
- The env and the governed `Observation` / `Decision` wire contract extracted from the SharpeBench workspace, depending on the published sharpebench engine; JSON Schemas, a conformance kit and reference agents in Rust, TypeScript and Python; the wasm crate, the npm package and the pyo3 binding with a Gymnasium adapter ([246fa5f](https://github.com/general-liquidity/sharpearena/commit/246fa5f)).
- `score_run` from the binding, so the `verifiers` rubric is scored by the real SharpeBench kernel ([91328e6](https://github.com/general-liquidity/sharpearena/commit/91328e6)).
- OIDC trusted-publishing pipeline for crates.io, npm and PyPI on a `v*` tag ([bfdaeed](https://github.com/general-liquidity/sharpearena/commit/bfdaeed)).

### Changed
- pyo3 0.29, Node 24 in CI, README in the house style ([14ceeee](https://github.com/general-liquidity/sharpearena/commit/14ceeee), [378f9da](https://github.com/general-liquidity/sharpearena/commit/378f9da)).

### Fixed
- ci: toolchain pinned to 1.96.0 for the wasm32 target; a virtualenv for maturin ([bb0ee4d](https://github.com/general-liquidity/sharpearena/commit/bb0ee4d)).

[0.32.0]: https://github.com/general-liquidity/sharpearena/compare/v0.31.0...v0.32.0
[0.31.0]: https://github.com/general-liquidity/sharpearena/compare/v0.30.0...v0.31.0
[0.30.0]: https://github.com/general-liquidity/sharpearena/compare/v0.29.0...v0.30.0
[0.29.0]: https://github.com/general-liquidity/sharpearena/compare/v0.28.0...v0.29.0
[0.28.0]: https://github.com/general-liquidity/sharpearena/compare/v0.27.0...v0.28.0
[0.27.0]: https://github.com/general-liquidity/sharpearena/compare/v0.26.0...v0.27.0
[0.26.0]: https://github.com/general-liquidity/sharpearena/compare/v0.25.0...v0.26.0
[0.25.0]: https://github.com/general-liquidity/sharpearena/compare/v0.24.1...v0.25.0
[0.24.1]: https://github.com/general-liquidity/sharpearena/compare/v0.24.0...v0.24.1
[0.24.0]: https://github.com/general-liquidity/sharpearena/compare/v0.23.0...v0.24.0
[0.23.0]: https://github.com/general-liquidity/sharpearena/compare/v0.22.0...v0.23.0
[0.22.0]: https://github.com/general-liquidity/sharpearena/compare/v0.21.0...v0.22.0
[0.21.0]: https://github.com/general-liquidity/sharpearena/compare/v0.20.0...v0.21.0
[0.20.0]: https://github.com/general-liquidity/sharpearena/compare/v0.19.0...v0.20.0
[0.19.0]: https://github.com/general-liquidity/sharpearena/compare/v0.18.0...v0.19.0
[0.18.0]: https://github.com/general-liquidity/sharpearena/compare/v0.17.0...v0.18.0
[0.17.0]: https://github.com/general-liquidity/sharpearena/compare/v0.16.0...v0.17.0
[0.16.0]: https://github.com/general-liquidity/sharpearena/compare/v0.15.0...v0.16.0
[0.15.0]: https://github.com/general-liquidity/sharpearena/compare/v0.14.0...v0.15.0
[0.14.0]: https://github.com/general-liquidity/sharpearena/compare/v0.13.0...v0.14.0
[0.13.0]: https://github.com/general-liquidity/sharpearena/compare/v0.12.0...v0.13.0
[0.12.0]: https://github.com/general-liquidity/sharpearena/compare/v0.11.1...v0.12.0
[0.11.1]: https://github.com/general-liquidity/sharpearena/compare/v0.11.0...v0.11.1
[0.11.0]: https://github.com/general-liquidity/sharpearena/compare/v0.10.0...v0.11.0
[0.10.0]: https://github.com/general-liquidity/sharpearena/compare/v0.9.0...v0.10.0
[0.9.0]: https://github.com/general-liquidity/sharpearena/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/general-liquidity/sharpearena/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/general-liquidity/sharpearena/compare/v0.6.1...v0.7.0
[0.6.1]: https://github.com/general-liquidity/sharpearena/compare/v0.6.0...v0.6.1
[0.6.0]: https://github.com/general-liquidity/sharpearena/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/general-liquidity/sharpearena/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/general-liquidity/sharpearena/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/general-liquidity/sharpearena/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/general-liquidity/sharpearena/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/general-liquidity/sharpearena/releases/tag/v0.1.0
