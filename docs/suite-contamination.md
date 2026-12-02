# Public-versus-sealed gap and fresh-case check

Two report-only contamination checks over case-level scores, ported from
SharpeBench (`sharpebench sealed-gap` and `sharpebench fresh-case-check`, the
`sharpebench_stats::suite_contamination` module). SharpeArena pins Bench
`=0.29.0`, which predates that module, so the arithmetic lives in
`sharpearena.suite_contamination`, operation for operation, with the kernel's
frozen `erf` and `norm_ppf` polynomials. The documents carry the Bench schema
names (`sharpebench.sealed-gap.v1`, `sharpebench.fresh-case-check.v1`) and
`rank_input: False`. Nothing here reaches a score, a rank, a gate or the board.

`crates/sharpearena-py/tests/test_suite_contamination.py` checks the port
against documents the Bench CLI wrote for ten synthetic inputs
(`tests/data/suite_contamination_parity.json`): every string, count and verdict
exactly, every number to 1e-12.

## What a case is here

- The public set is the named eval slots, `EVAL_SEEDS`; the sealed set is the
  same slots under a salt, `sealed_eval_seeds(salt)`. `eval_set_gap` takes
  `(label, public_result, sealed_result)` per version of a candidate, where each
  result is what `evaluate_eval_set` returns without and with the salt, and
  scores each slot by `mean_return` (or another numeric field). Slots are
  prefixed `public:` and `sealed:` so the two sets stay apart. A slot whose
  `deflated_sharpe` is an `unavailable_scoring_kernel_error` string is refused
  as `non_finite_score`, never read as zero.
- For the fresh-case check a case is any scored unit with a family and an age,
  for example a window opened in the latest cycle (`fresh`) against windows of
  the same family from earlier cycles (`old`).

## The tests

Gap: per version, the public and sealed means side by side with the gap and its
interval at `1 - 2 alpha`. From the first version to the latest, on paired
per-case changes, `fitting_to_suite` needs the mean public change above zero
and above the mean sealed change, each by a one-sided z test at `alpha`. That
is an intersection-union test, so the flag has size at most `alpha`.

Fresh cases: older minus fresh case means, within family when a family has two
cases of each age (weights `n_old n_fresh / (n_old + n_fresh)`, normalised to
one), pooled when none does. A drop above zero by a one-sided z test at `alpha`
reads `old_cases_leaked_or_saturated`.

## `no_power`

A verdict needs at least 30 case means on the smaller side, a standard error
above rounding level, and, for `not_flagged`, power of at least 0.80 at the
declared `min_effect`. Otherwise the verdict is `no_power` with a typed reason
(`too_few_cases`, `zero_variance`, `below_power_bar`, or `single_version` for a
gap with one version). The eval set has eight slots, so `eval_set_gap` over it
alone always reads `no_power` (`too_few_cases`): a verdict needs more cases,
not a looser threshold.

Bench measured the size at the 30-case floor by seeded simulation (normal
scores, alpha 0.05): null flag rates of at most 5.7% for the gap and 4.6% for
fresh cases. The SharpeBench book chapter "Public-versus-sealed gap and
fresh-case check" has the full table and the limits.
