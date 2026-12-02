# Releasing SharpeArena

SharpeArena ships from **one Rust engine** to three surfaces: the `sharpearena` crate
(crates.io), the `@general-liquidity/sharpearena` npm package (the WASM build), and the
`sharpearena` PyPI wheel (the pyo3 binding + Gymnasium adapter). It depends on the
**published** `sharpebench-*` crates (the simulator engine) rather than vendoring them.

## Cutting a version

```bash
# Green checks. CI runs the same release rehearsal before a tag can publish.
cargo test --workspace && cargo clippy --workspace --all-targets -- -D warnings && cargo deny check

# Exercise the exact bump -> clean rebind -> validation -> tag sequence in an
# isolated local clone. It creates no tag and pushes nothing from this checkout.
python scripts/release.py rehearse patch

# Cut the release. This is the only supported path: it atomically pushes main and
# the annotated tag only after the prospective tag passes every provenance check.
python scripts/release.py execute patch
```

Release notes arrive as fragments in `changelog.d/`, one file per change, so pull
requests never conflict over `CHANGELOG.md`. The driver folds every fragment into
`## [Unreleased]` and deletes the fragments in one commit
(`docs(changelog): assemble changelog.d fragments`) before it promotes that section,
so the non-empty guard counts fragment entries. A malformed fragment stops the cut
before any commit; `python scripts/changelog_fragments.py preview` shows the section
the release will promote.

Pull requests do not commit `paper/evidence/provenance.json`. CI regenerates it from
each pull request and each push to main into a temporary file and validates that; the
committed manifest is rebound only by this driver, below, and validated exactly as
tagged by CI on the `v*` tag and by `verify-tag`.

The release workflow runs the Rust suite on Linux, macOS and Windows against the
validated commit before any registry job starts, so a platform failure blocks the
publish rather than being found after it.

`release.toml` sets `publish = false`: the local machine never publishes. The `v*`
tag triggers CI, which publishes via **OIDC Trusted Publishing** (no stored tokens).

## Moving the SharpeBench pin

Arena depends only on SharpeBench releases already on crates.io, and main stays on the
current exact pin until the owner approves a move. Two scripts keep that pin movable
without ever committing a path or git dependency:

- `scripts/check-against-bench-main.py --bench <checkout>` (run nightly and on every
  pull request by `.github/workflows/bench-main.yml`) builds and tests Arena with a
  Bench checkout overlaid through `--config patch.crates-io...` flags. It first fails
  on any `CompositeScore` key ending in `_error` or `_refusal` that
  `sharpearena.kernel_score` has not classified, and it restores both lockfiles byte
  for byte afterwards, because a patched build rewrites them with path sources.
- `scripts/bump-bench-pin.py --to <version>` makes the whole pin move once the Bench
  version is published: the exact pins in both manifests, both lockfiles, the kernel
  key audit against the new `sharpebench-core`, the new `SPEC_HASH` read from the
  build script, the three committed copies of it (`spec-hash.json`, `specHash.ts`,
  `_spec_hash.py`), the spec-hash tests, the pyo3 crate check, and the wasm bundle
  rebuild held to `scripts/check-wasm-bundle.mjs`. It stages the change in a copy of
  the tree, so a failure changes nothing here, and a real run refuses a version
  crates.io does not serve unyanked. It does not commit, edit the changelog, or
  rewrite prose; it lists the remaining mentions of the old version for review.

```bash
# Preview against a local Bench checkout at the new version. Nothing here changes.
python scripts/bump-bench-pin.py --to 0.29.0 --dry-run --bench-source ../sharpebench

# After the Bench release is published.
python scripts/bump-bench-pin.py --to 0.29.0
python -m pytest -q crates/sharpearena-py/tests   # after maturin develop
```

Before anything else, a pin move applies every patch in `scripts/release-patches/`
to the staged copy and refuses the bump if one does not apply cleanly. These patches
hold source edits that the next SharpeBench needs but the current pin cannot take
without moving `SPEC_HASH`. `bench-next-market-marks.patch` builds a `market.rs` test
helper through serde, so the `Dataset.marks` field SharpeBench adds after 0.28.0 does
not break it. A real run deletes each patch it applied, so the release commit carries
the edit and drops the patch. The patch files are not spec-hash inputs: `build.rs`
hashes only its listed files under `crates/sharpearena/src` and the exact pins.

`--to` equal to the current pin recomputes `SPEC_HASH` and rebinds its copies, which
is what an edit to a spec-hash source file needs. It does not apply release patches. Moving the pin moves `SPEC_HASH`
every time, because the exact pins are an input of the hash.

## Why the checked driver owns the tag

`release.toml` sets both `tag = false` and `push = false`. Running cargo-release
directly can create local version commits, but it cannot publish an unchecked tag.
`scripts/release.py` owns the complete operation and the order matters for the
tamper-evidence manifest.

The version bump rewrites six files inside the provenance source scope, so a manifest
bound before the release is stale the moment cargo-release commits. The driver waits
until that commit is clean, regenerates the manifest with
`generated_at_head_dirty: false`, and commits only `paper/evidence/provenance.json`.
The annotated tag points at that provenance-only child.

Before pushing, `verify-tag` requires all of the following:

1. the tag commit has one parent and changes only the provenance manifest;
2. the manifest names that parent as a clean generation;
3. the source, artifact, model-artifact, exclusion and identity-field rules equal the
   canonical rules in `provenance_common.py`;
4. every recorded source and artifact digest and every model identity summary matches
   the tagged tree;
5. the snapshot digest recomputes;
6. the Rust, Python and npm version surfaces all equal the tag; and
7. a published tag commit is an ancestor of `origin/main`. The driver's private
   pre-push check additionally accepts the prospective tag as a child of
   `origin/main`; the public `verify-tag` command does not.

`verify-tag` checks a tag against the canonical rules as they stand in
`provenance_common.py` today, so it is a gate on releases being cut now rather than a
durable audit of any past tag: a tag made before a scope or schema change fails on rule
3 because the rules moved, not because that release was bad. `verify-tag v0.18.0` fails
on `schema_version`, `digest_convention` and `source_snapshot_scope` for that reason.

The manifest cannot contain the hash of its own commit without becoming
self-referential. This construction avoids that problem: `provenance.json` is outside
its own scope, and the tag commit is byte-identical to its named parent everywhere the
manifest binds. Main and the tag are pushed together with `git push --atomic`, so an
interrupted client cannot expose only half of the release state.

The release workflow passes the selected tag through the `RELEASE_TAG` environment
variable and quotes every shell use. GitHub expressions never enter a `run:` body;
this is checked structurally because a manually dispatched tag is operator input, not
shell syntax. Validation emits the exact commit object it checked, and every publishing
job checks out that immutable SHA rather than resolving the tag again. The workflow's
actions and downloaded publishing tools are pinned to immutable revisions or exact
versions, including the manylinux container digest.

## Correcting the v0.19.0 provenance gap

Do not move or replace `v0.19.0`. Its packages are already public, and its tag points
at the version-bump commit rather than a clean provenance-only rebind. The tag's
manifest names an older commit and six in-scope version files have different digests;
`python scripts/release.py verify-tag v0.19.0` therefore fails, intentionally.

The honest correction is a patch release containing the disclosure and the checked
release machinery:

```bash
python scripts/release.py rehearse patch   # exercises prospective v0.19.1 locally
python scripts/release.py execute patch    # creates and publishes v0.19.1
```

Do not tag or publish while reviewing this change. The command above is the operator
path once main is green and a patch release is desired.

## Which historical tags `verify-tag` is expected to reject

`verify_tag` compares a tag's recorded manifest rule against the canonical rule as it
stands today, so widening a scope makes every earlier tag fail on the rule comparison
alone. That is the intended trust policy: the current rule is the one that decides, and
a manifest cannot redefine it. It does mean the expected-fail set grows whenever a scope
changes, and an expected failure must never be able to hide a real one.

| Tag | Expected result | Reason |
|---|---|---|
| `v0.19.0` | fails | tag points at the version bump, not a provenance-only rebind |
| `v0.22.0` | fails | `artifact_scope` widened after it was cut, by `a4d6fb8` |
| `v0.23.0` | fails | same widening |
| `v0.24.0` and later | passes | cut under the current rule |

Any tag not in this table must pass. A tag in it that fails for a *different* reason than
the one listed is a real finding: read the message rather than the exit code. When a scope
changes again, add the tags it retires to this table in the same commit.

Never hand-edit a version. `Cargo.toml` is the only place one is authored: the npm
`package.json` and the two `crates/sharpearena-py` manifests (that crate is excluded from
the Cargo workspace) are rewritten from the workspace version by `pre-release-replacements`
in **`crates/sharpearena/release.toml`**; they live on the crate, not at the workspace
root, because cargo-release resolves `file` relative to each crate being processed.

Three guards keep the surfaces in lockstep, because every publish step is skip-if-present
and a stale manifest therefore ships nothing while still reporting green:

1. `pre-release-replacements` rewrite all three non-inherited manifests on every bump.
2. The npm and PyPI jobs assert their manifest equals the tag *before* publishing.
3. The `verify` job queries crates.io, npm and PyPI after the fact and fails the run if
   any of them is not serving the tag version.

## The standing pipeline

The packages are live on all three registries and every publish runs through
`release.yml` on a `v*` tag. No tokens are stored anywhere:

- **crates.io**: `sharpearena` and `sharpearena-wasm` publish via OIDC trusted
  publishing (owner `general-liquidity`, repo `sharpearena`, workflow `release.yml`).
- **npm**: `@general-liquidity/sharpearena` publishes via its trusted publisher.
- **PyPI**: `sharpearena` publishes via its trusted publisher (workflow `release.yml`,
  environment `pypi`); maturin builds and uploads the wheel.

Each publish job is gated by a repo variable (`PUBLISH_CRATES`, `PUBLISH_NPM`,
`PUBLISH_PYPI`) and runs in its GitHub Environment (`crates` / `npm` / `pypi`), so a
registry can be paused by flipping its variable without touching the workflow. After
the publish jobs, the `verify` job queries all three registries and fails the run if
any of them is not serving the tag version.
