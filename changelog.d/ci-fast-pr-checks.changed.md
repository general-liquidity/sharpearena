- ci: pull requests run Linux only, skip the build and test jobs when they
  change only documentation, and no longer touch `CHANGELOG.md` or
  `paper/evidence/provenance.json`. A change is recorded as a fragment in
  `changelog.d/`, which `scripts/release.py` assembles into `CHANGELOG.md` and
  deletes at release. The provenance job regenerates the manifest from the
  commit under test into a temporary file and validates that; the committed
  manifest is rebound only by the release driver and checked strictly on every
  `v*` tag. The macOS and Windows legs run on every push to main, nightly, and
  on release tags. Publishing waits for full CI on the exact tag and commit.
