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
