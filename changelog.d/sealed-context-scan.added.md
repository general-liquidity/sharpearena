- py: `sharpearena.context_scan` scans what an agent is given before a sealed run.
  A context manifest (`sharpearena.context-manifest.v1`) declares each input by kind
  (`prompt`, `few_shot`, `context`, `retrieval`, `memory`, `fine_tuning`), and every
  declared file plus SharpeArena's own system prompts, prompt variants and decision
  examples is searched for the sealed set's canaries, seeds and salt.
  `evaluate_sealed_eval_set` now requires `context_manifest=` and refuses the run before
  any episode with `context_burned`, naming every path, kind, marker kind and slot.
  Manifest defects are typed refusals. Exact substring search over declared inputs only;
  the tests pin near misses and an undeclared file as passing.
