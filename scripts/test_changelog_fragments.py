"""Tests for scripts/changelog_fragments.py. Run: python -m unittest scripts/test_changelog_fragments.py"""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent / "changelog_fragments.py"
_spec = importlib.util.spec_from_file_location("changelog_fragments", SCRIPT)
fragments = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(fragments)

CHANGELOG = (
    "# Changelog\n\n"
    "[Unreleased]: https://example.invalid/compare/v0.1.0...HEAD\n\n"
    "## [Unreleased]\n\n"
    "### Fixed\n\n"
    "- an existing fix\n\n"
    "## [0.1.0] - 2026-01-01\n\n"
    "### Added\n\n"
    "- the first release\n\n"
    "[0.1.0]: https://example.invalid/releases/v0.1.0\n"
)


class FragmentTree:
    def __init__(self, changelog: str = CHANGELOG) -> None:
        self._temp = tempfile.TemporaryDirectory()
        self.root = Path(self._temp.name)
        (self.root / "CHANGELOG.md").write_bytes(changelog.encode("utf-8"))
        (self.root / fragments.FRAGMENT_DIR).mkdir()
        (self.root / fragments.FRAGMENT_DIR / "README.md").write_bytes(b"# notes\n")

    def add(self, name: str, body: str) -> Path:
        path = self.root / fragments.FRAGMENT_DIR / name
        path.write_bytes(body.encode("utf-8"))
        return path

    def changelog(self) -> str:
        return (self.root / "CHANGELOG.md").read_bytes().decode("utf-8")

    def close(self) -> None:
        self._temp.cleanup()


class FragmentTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tree = FragmentTree()

    def tearDown(self) -> None:
        self.tree.close()

    def test_no_fragments_is_a_clean_pass_and_changes_nothing(self) -> None:
        self.assertEqual(fragments.check(self.tree.root), [])
        self.assertEqual(fragments.assemble_into(self.tree.root), [])
        self.assertEqual(self.tree.changelog(), CHANGELOG)

    def test_fragments_land_under_their_sections_in_order(self) -> None:
        self.tree.add("b-second.fixed.md", "- second fix\n")
        self.tree.add("a-first.fixed.md", "- first fix\n  wrapped line\n")
        self.tree.add("new-thing.added.md", "- a new thing\n")
        self.tree.add("drop.removed.md", "- a removal\n")
        deleted = fragments.assemble_into(self.tree.root)

        self.assertEqual(len(deleted), 4)
        self.assertEqual(
            sorted(p.name for p in (self.tree.root / "changelog.d").iterdir()),
            ["README.md"],
        )
        text = self.tree.changelog()
        unreleased = text.split("## [Unreleased]\n", 1)[1].split("## [0.1.0]", 1)[0]
        self.assertEqual(
            unreleased,
            "\n### Added\n\n- a new thing\n\n"
            "### Removed\n\n- a removal\n\n"
            "### Fixed\n\n- an existing fix\n- first fix\n  wrapped line\n"
            "- second fix\n\n",
        )
        # Released sections and link definitions are untouched.
        self.assertTrue(text.endswith(CHANGELOG.split("## [0.1.0]", 1)[1]))

    def test_an_empty_unreleased_section_gains_its_headings(self) -> None:
        tree = FragmentTree(CHANGELOG.replace("### Fixed\n\n- an existing fix\n\n", ""))
        try:
            tree.add("x.security.md", "- a security fix\n")
            tree.add("y.breaking.md", "- a breaking change\n")
            fragments.assemble_into(tree.root)
            unreleased = tree.changelog().split("## [Unreleased]\n", 1)[1]
            self.assertTrue(
                unreleased.startswith(
                    "\n### Breaking\n\n- a breaking change\n\n"
                    "### Security\n\n- a security fix\n\n## [0.1.0]"
                ),
                unreleased,
            )
        finally:
            tree.close()

    def test_malformed_fragments_are_refused_and_nothing_is_written(self) -> None:
        cases = {
            "Bad_Name.fixed.md": "- x\n",
            "nosection.md": "- x\n",
            "x.improved.md": "- x\n",
            "heading.fixed.md": "### Fixed\n- x\n",
            "prose.fixed.md": "not a bullet\n",
            "empty.fixed.md": "\n",
            "cr.fixed.md": "- x\ry\n",
            "dash.fixed.md": "- a — b\n",
            "noeol.fixed.md": "- x",
            "trailing.fixed.md": "- x \n",
        }
        for name, body in cases.items():
            with self.subTest(name=name):
                path = self.tree.add(name, body)
                self.assertTrue(fragments.check(self.tree.root))
                with self.assertRaises(fragments.FragmentError):
                    fragments.assemble_into(self.tree.root)
                self.assertEqual(self.tree.changelog(), CHANGELOG)
                self.assertTrue(path.exists())
                path.unlink()

    def test_a_crlf_checkout_assembles_to_lf(self) -> None:
        """Windows checkouts with core.autocrlf hold both files with CRLF endings."""
        tree = FragmentTree(CHANGELOG.replace("\n", "\r\n"))
        try:
            tree.add("x.fixed.md", "- a fix\r\n")
            self.assertEqual(fragments.check(tree.root), [])
            fragments.assemble_into(tree.root)
            text = tree.changelog()
            self.assertNotIn("\r", text)
            self.assertIn("- an existing fix\n- a fix\n", text)
        finally:
            tree.close()

    def test_a_changelog_without_one_unreleased_heading_is_refused(self) -> None:
        tree = FragmentTree(CHANGELOG.replace("## [Unreleased]\n", ""))
        try:
            tree.add("x.fixed.md", "- x\n")
            self.assertTrue(fragments.check(tree.root))
        finally:
            tree.close()

    def test_the_repository_fragments_are_well_formed(self) -> None:
        self.assertEqual(fragments.check(SCRIPT.parents[1]), [])


if __name__ == "__main__":
    unittest.main()
