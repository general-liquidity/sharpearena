#!/usr/bin/env python3
"""Changelog fragments: one file per change in ``changelog.d/``, assembled at release.

Every pull request used to edit the ``[Unreleased]`` section of ``CHANGELOG.md``, so
each merge conflicted with the next open pull request. A fragment is a new file, and
two new files never conflict. ``scripts/release.py`` folds the fragments into
``[Unreleased]`` and deletes them in the release tree, before it promotes that section
to the dated release section.

A fragment is named ``<slug>.<section>.md``: ``slug`` is lowercase letters, digits and
hyphens, and ``section`` is one of the keys of ``SECTIONS``. Its body is one or more
Markdown bullets, written exactly as they should appear under the section heading.

    python scripts/changelog_fragments.py check      # CI: refuse a malformed fragment
    python scripts/changelog_fragments.py preview    # print [Unreleased] as assembled
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

FRAGMENT_DIR = "changelog.d"
README = "README.md"
# Keep a Changelog order, with the repository's own "Breaking" heading first.
SECTIONS = {
    "breaking": "Breaking",
    "added": "Added",
    "changed": "Changed",
    "deprecated": "Deprecated",
    "removed": "Removed",
    "fixed": "Fixed",
    "security": "Security",
    "documentation": "Documentation",
}
NAME_RE = re.compile(r"^(?P<slug>[a-z0-9][a-z0-9-]*)\.(?P<section>[a-z]+)\.md$")
UNRELEASED = "## [Unreleased]\n"


class FragmentError(ValueError):
    """A fragment or the changelog it would be assembled into is malformed."""


def fragment_paths(root: Path) -> list[Path]:
    directory = root / FRAGMENT_DIR
    if not directory.is_dir():
        return []
    return sorted(
        path
        for path in directory.iterdir()
        if path.name != README and not path.name.startswith(".")
    )


def fragment_problems(name: str, text: str) -> list[str]:
    """Everything wrong with one fragment, by file name and body."""
    problems: list[str] = []
    match = NAME_RE.match(name)
    if match is None:
        problems.append(
            f"{name}: name must be <slug>.<section>.md with a lowercase slug of "
            "letters, digits and hyphens"
        )
    elif match.group("section") not in SECTIONS:
        problems.append(
            f"{name}: unknown section {match.group('section')!r}; "
            f"use one of {', '.join(SECTIONS)}"
        )
    if "\r" in text:
        problems.append(f"{name}: lone carriage return")
    if not text.strip():
        problems.append(f"{name}: empty fragment")
        return problems
    lines = text.strip("\n").splitlines()
    if not lines[0].startswith("- "):
        problems.append(f"{name}: the first line must start a bullet with '- '")
    for number, line in enumerate(lines, 1):
        if line.lstrip().startswith("#"):
            problems.append(
                f"{name}:{number}: headings come from the file name, not the body"
            )
        if "—" in line:
            problems.append(f"{name}:{number}: em dash; this repository uses none")
        if line != line.rstrip():
            problems.append(f"{name}:{number}: trailing whitespace")
    if not text.endswith("\n"):
        problems.append(f"{name}: missing final newline")
    return problems


def read_text(path: Path) -> str:
    """UTF-8 text with CRLF collapsed to LF, as a Windows autocrlf checkout holds it."""
    return path.read_bytes().decode("utf-8").replace("\r\n", "\n")


def read_fragments(root: Path) -> dict[str, list[tuple[str, str]]]:
    """Fragment bodies grouped by section key, each group sorted by file name."""
    problems: list[str] = []
    grouped: dict[str, list[tuple[str, str]]] = {}
    for path in fragment_paths(root):
        if not path.is_file():
            problems.append(f"{path.name}: not a file")
            continue
        text = read_text(path)
        found = fragment_problems(path.name, text)
        problems.extend(found)
        if found:
            continue
        section = NAME_RE.match(path.name).group("section")  # type: ignore[union-attr]
        grouped.setdefault(section, []).append((path.name, text.strip("\n")))
    if problems:
        raise FragmentError("\n".join(problems))
    return grouped


def _split_unreleased(text: str) -> tuple[str, str, str]:
    """``(before, body, after)`` around the body of the one ``[Unreleased]`` section."""
    if text.count(UNRELEASED) != 1:
        raise FragmentError("CHANGELOG.md must contain exactly one Unreleased heading")
    before, rest = text.split(UNRELEASED, 1)
    match = re.search(r"(?m)^## ", rest)
    if match is None:
        return before + UNRELEASED, rest, ""
    return before + UNRELEASED, rest[: match.start()], rest[match.start() :]


def _subsections(body: str) -> tuple[str, list[tuple[str, str]]]:
    """Split a section body into its preamble and ``(heading, content)`` pairs."""
    parts = re.split(r"(?m)^### (.+)\n", body)
    preamble = parts[0]
    pairs = [(parts[index], parts[index + 1]) for index in range(1, len(parts), 2)]
    return preamble, pairs


def assemble(changelog: str, grouped: dict[str, list[tuple[str, str]]]) -> str:
    """``changelog`` with every fragment appended under its section in [Unreleased].

    Entries already in the section stay where they are; fragment entries follow them in
    file-name order. A section the changelog does not have yet is inserted before the
    first existing section that comes after it in ``SECTIONS`` order.
    """
    if not grouped:
        return changelog
    before, body, after = _split_unreleased(changelog)
    preamble, pairs = _subsections(body)
    order = list(SECTIONS.values())

    def rank(heading: str) -> int:
        return order.index(heading) if heading in order else len(order)

    for key in SECTIONS:
        if key not in grouped:
            continue
        heading = SECTIONS[key]
        addition = "\n".join(entry for _, entry in grouped[key])
        for index, (existing, content) in enumerate(pairs):
            if existing == heading:
                kept = content.rstrip("\n")
                joined = f"{kept}\n{addition}" if kept.strip() else f"\n{addition}"
                pairs[index] = (existing, joined + "\n\n")
                break
        else:
            position = next(
                (i for i, (h, _) in enumerate(pairs) if rank(h) > rank(heading)),
                len(pairs),
            )
            pairs.insert(position, (heading, f"\n{addition}\n\n"))

    if not preamble.strip():
        preamble = "\n"
    rebuilt = preamble + "".join(f"### {h}\n{c}" for h, c in pairs)
    if after:
        rebuilt = rebuilt.rstrip("\n") + "\n\n"
    return before + rebuilt + after


def assemble_into(root: Path) -> list[Path]:
    """Assemble ``changelog.d`` into ``CHANGELOG.md`` and delete the fragments.

    Returns the deleted fragment paths, so the caller can stage the removal. Nothing is
    written when a fragment is malformed.
    """
    grouped = read_fragments(root)
    paths = fragment_paths(root)
    if not grouped:
        return []
    changelog = root / "CHANGELOG.md"
    text = read_text(changelog)
    changelog.write_bytes(assemble(text, grouped).encode("utf-8"))
    for path in paths:
        path.unlink()
    return paths


def check(root: Path) -> list[str]:
    try:
        grouped = read_fragments(root)
        text = read_text(root / "CHANGELOG.md")
        assemble(text, grouped)
    except FragmentError as error:
        return str(error).splitlines()
    return []


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("command", choices=("check", "preview"))
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    arguments = parser.parse_args(argv)
    root = arguments.repo
    problems = check(root)
    if problems:
        print("\n".join(problems))
        return 1
    if arguments.command == "preview":
        text = read_text(root / "CHANGELOG.md")
        _, body, _ = _split_unreleased(assemble(text, read_fragments(root)))
        sys.stdout.write(UNRELEASED + body)
        return 0
    count = len(fragment_paths(root))
    print(f"changelog fragments: {count} well-formed, assembled without conflict")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
