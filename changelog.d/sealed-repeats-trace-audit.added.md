- py: `evaluate_sealed_eval_set(..., repeats=k)` runs each sealed case `k` times with a
  fresh policy and records per slot the passes and `pass_hat_k`, with `runs_identical`
  so `k` identical runs of a deterministic policy are not read as `k` trials.
  `trace_paths=` scans what the agent produced during the run for the set's canaries,
  seeds and salt after the last episode, and withholds the record with `trace_burned`
  on a hit. Both are fields of the unreleased `sealed-eval-result.v2` record.
