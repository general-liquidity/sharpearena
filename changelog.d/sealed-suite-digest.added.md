- py: `sharpearena.suite_digest` hashes the sealed suite: `SPEC_HASH`, the public eval
  set, the sealed set's slots, seed derivation and schemas, the canary construction, the
  case reviews and the governance owner, as one canonical-JSON document
  (`sharpearena.sealed-suite-digest.v1`). The digest is pinned in
  `_sealed_suite/suite-digest.json`; a test fails when the definition and the pin
  disagree, and a sealed run refuses as `suite_digest_stale`. `SPEC_HASH` and its golden
  bytes are unchanged.
