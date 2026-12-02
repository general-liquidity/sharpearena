- test: `crates/sharpearena-py/tests/test_control_answers.py` runs control agents
  through every graded path: the public and sealed eval sets, the generalization pass
  rate, the per-regime and overall verdicts and the `verifiers` pass^k reward. A
  refuse-all agent (`FlatPolicy`) and a known-wrong anti-oracle (it reads the future
  through a shadow copy of the episode and takes the worst single-symbol position each
  bar) must fail each one, and shortcut tracks (a flat track with one tiny positive bar,
  a track with no losing bar, a level with a 1e-12 perturbation, a constant track) must
  fail every path that reads a track. The forward oracle is the positive control: it
  must pass at least half of the public slots, so a grader that failed everything
  would not satisfy the test.
