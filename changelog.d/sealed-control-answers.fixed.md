- `score_run` no longer reports `passed_k: true` beside a kernel refusal. SharpeBench
  `=0.29.0` refuses a track with no observed loss, or one whose dispersion is a
  perturbation around a level, in `deflation_refusal` and still sets `passed_k`, so a
  flat track with one 1e-9 bar passed pass^k on `evaluate_eval_set`,
  `evaluate_sealed_eval_set`, `regime_eval` and the `verifiers` `pass_k_reward` (the
  seed tally already counted it as unscorable). `sharpearena::score_returns` now keeps
  the kernel's reason and every other field and sets `passed_k` and `rank_eligible`
  false whenever the deflated Sharpe is withheld. No committed evidence or golden file
  holds such a track; the eval-seed snapshot is unchanged.
