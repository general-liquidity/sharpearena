- py: `evaluate_sealed_eval_set` reads the salt only from a sealed-material file:
  `evaluate_sealed_eval_set(material_file=..., workspace=...)`. The file must lie outside
  every git repository (checked on the given and the resolved path) and outside the
  agent's workspace, and on POSIX must be readable by its owner only; each breach is a
  typed `SealedMaterialRefused` (`inside_repository`, `inside_workspace`,
  `readable_by_others`), and a salt passed as a value is refused as `salt_custody`. This
  is SharpeVal's `--hidden-seed-file` rule. The `salt=` form of this function is gone;
  `evaluate_eval_set(salt=...)` and `sealed_eval_seeds(salt)` keep taking a value as the
  primitives and the post-reveal replay path. The result record is unchanged.
