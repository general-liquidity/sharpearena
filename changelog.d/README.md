# Changelog fragments

A pull request records its change here, as a new file, instead of editing
`CHANGELOG.md`. Two pull requests that each add a file never conflict; two that
each edit the `[Unreleased]` section always did.

Name the file `<slug>.<section>.md`. The slug is lowercase letters, digits and
hyphens, usually the branch name. The section is one of `breaking`, `added`,
`changed`, `deprecated`, `removed`, `fixed`, `security` or
`documentation`. A change that
belongs under two headings gets two files.

The body is one or more Markdown bullets, written as they should read under the
heading, with no heading of its own:

```markdown
- py: `load_trace_strict` refuses a duplicate JSON key at any depth.
```

`python scripts/changelog_fragments.py check` refuses a malformed fragment, and
CI runs it on every pull request. `python scripts/changelog_fragments.py
preview` prints the `[Unreleased]` section as the release will assemble it.

`scripts/release.py` folds every fragment into `[Unreleased]`, in file-name
order under each heading, deletes the fragments in the same commit, and then
promotes the section as before. Entries already in `[Unreleased]` stay where
they are.
