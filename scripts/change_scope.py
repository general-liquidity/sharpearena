#!/usr/bin/env python3
"""Decide whether a pull request changes only documentation.

CI skips its build and test jobs for a pull request whose every changed path is
documentation, and keeps running the docs, lint and provenance jobs. The rule fails
toward running everything: an empty or unreadable change list, or any path outside the
documentation patterns, counts as a code change.

    python scripts/change_scope.py --base <sha> --head <sha> --github-output "$GITHUB_OUTPUT"
    python scripts/change_scope.py --self-test
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import unittest

DOCS_SUFFIXES = (".md", ".svg", ".png", ".jpg", ".jpeg", ".gif", ".webp")


def is_docs(path: str) -> bool:
    if path.startswith("docs/"):
        return path.endswith(DOCS_SUFFIXES)
    if path.startswith("changelog.d/"):
        return path.endswith(".md")
    if "/" not in path:
        return path.endswith(".md") or path.startswith("LICENSE-")
    return path.rsplit("/", 1)[-1] == "README.md" and path.startswith(("crates/", "npm/"))


def docs_only(paths: list[str]) -> bool:
    return bool(paths) and all(is_docs(path) for path in paths)


def changed_paths(base: str, head: str) -> list[str] | None:
    completed = subprocess.run(
        ["git", "diff", "--name-only", "--no-renames", "-z", base, head, "--"],
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0:
        print(completed.stderr.decode(errors="replace").strip(), file=sys.stderr)
        return None
    return [
        path.decode(errors="replace")
        for path in completed.stdout.split(b"\0")
        if path
    ]


class ScopeTests(unittest.TestCase):
    def test_documentation_paths(self) -> None:
        for path in (
            "README.md",
            "crates/sharpearena-py/README.md",
            "docs/sealed-suite.md",
            "docs/assets/logos/alpha.svg",
            "changelog.d/x.fixed.md",
            "LICENSE-MIT",
        ):
            with self.subTest(path=path):
                self.assertTrue(docs_only([path]))

    def test_any_other_path_is_code(self) -> None:
        for path in (
            "crates/sharpearena/src/lib.rs",
            "paper/sections/A-commands.tex",
            "paper/evidence/provenance.json",
            ".github/workflows/ci.yml",
            "scripts/change_scope.py",
            "docs.rs",
            "docs/example.py",
            "changelog.d/change.rs",
            "paper/evidence/note.md",
        ):
            with self.subTest(path=path):
                self.assertFalse(docs_only(["README.md", path]))

    def test_an_empty_change_list_runs_everything(self) -> None:
        self.assertFalse(docs_only([]))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--base")
    parser.add_argument("--head")
    parser.add_argument("--github-output")
    arguments = parser.parse_args()
    if arguments.self_test:
        unittest.main(argv=[sys.argv[0]])
    if not (arguments.base and arguments.head):
        code = True
        print("no pull request range: run everything")
    else:
        paths = changed_paths(arguments.base, arguments.head)
        code = paths is None or not docs_only(paths)
        listed = "unreadable" if paths is None else f"{len(paths)} path(s)"
        print(f"{listed} changed; {'code' if code else 'documentation only'}")
    if arguments.github_output:
        with open(arguments.github_output, "a", encoding="utf-8") as output:
            output.write(f"code={'true' if code else 'false'}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
