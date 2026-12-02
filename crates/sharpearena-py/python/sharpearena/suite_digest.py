"""One hash for the sealed suite, carried on every sealed-set result.

``SPEC_HASH`` fingerprints the engine's tape semantics: seven Rust sources and the exact
SharpeBench pins (``crates/sharpearena/build.rs``). It does not cover what the eval set
*is*: which slots it has, which public seeds, how a sealed seed and a canary are derived,
what a sealed result reports, and which cases a person has admitted. The suite digest
covers those, and names ``SPEC_HASH`` inside it, so one value identifies the engine and
the case set a sealed result was scored on.

:func:`suite_definition` is the document; :func:`suite_digest` is its
``sharpebench/canonical-json/v1`` SHA-256. The value is pinned in
``_sealed_suite/suite-digest.json``. :func:`check_suite_digest` refuses a sealed run when
the definition no longer matches the pin (``suite_digest_stale``), the same way a stale
wrapper is refused against ``SPEC_HASH``: a change to the slots, the public seeds, a
derivation, the result schema or the case reviews moves the digest, and the pin has to be
moved on purpose (``python -m sharpearena.suite_digest pin``), never silently.

The digest is separate from ``SPEC_HASH`` so the engine fingerprint, its golden bytes and
every artifact that cites it stay where they are.
"""

from __future__ import annotations

import argparse
import json
import sys
from importlib import resources
from pathlib import Path
from typing import Optional, Sequence

from .canonical_json import canonical_sha256_v1

SUITE_DIGEST_SCHEMA = "sharpearena.sealed-suite-digest.v1"
SUITE_PIN_FILE = "suite-digest.json"
_DATA = "_sealed_suite"


class SuiteDigestStale(RuntimeError):
    """The sealed-suite definition no longer matches its pinned digest."""

    code = "suite_digest_stale"


def suite_definition() -> dict:
    """Everything that defines the sealed suite, as one canonical document."""
    from . import case_review
    from ._spec_hash import EXPECTED_SPEC_HASH
    from .eval_seeds import (
        EVAL_SEED_BASE,
        EVAL_SEEDS,
        EVAL_SET_VERSION,
        MIN_SEALED_SALT_BYTES,
        SEALED_RESULT_SCHEMA,
        SEALED_SET_ID,
    )
    from .sealed_material import CANARY_DOMAIN, CANARY_WARNING, SEALED_MATERIAL_SCHEMA

    reviews = json.loads(case_review._read_data(case_review.REVIEWS_FILE))
    governance = json.loads(case_review._read_data(case_review.GOVERNANCE_FILE))
    return {
        "schema": SUITE_DIGEST_SCHEMA,
        "spec_hash": EXPECTED_SPEC_HASH,
        "public_set": {
            "eval_set_version": EVAL_SET_VERSION,
            "eval_seed_base": str(EVAL_SEED_BASE),
            "seeds": {name: str(seed) for name, seed in EVAL_SEEDS.items()},
        },
        "sealed_set": {
            "set_id": SEALED_SET_ID,
            "slots": list(EVAL_SEEDS),
            "seed_derivation": "sharpearena::sealed_seed(salt, slot_index)",
            "min_salt_bytes": MIN_SEALED_SALT_BYTES,
            "material_schema": SEALED_MATERIAL_SCHEMA,
            "result_schema": SEALED_RESULT_SCHEMA,
        },
        "canary": {
            "construction": "sharpebench_attest::make_canary",
            "domain": CANARY_DOMAIN,
            "warning": CANARY_WARNING,
        },
        "case_reviews": reviews,
        "governance": governance,
    }


def suite_digest() -> str:
    """The sealed suite's digest: canonical-JSON SHA-256 of :func:`suite_definition`."""
    return canonical_sha256_v1(suite_definition())


def pinned_suite_digest(text: Optional[str] = None) -> str:
    """The committed pin."""
    if text is None:
        text = resources.files("sharpearena").joinpath(_DATA, SUITE_PIN_FILE).read_text(
            encoding="utf-8"
        )
    try:
        row = json.loads(text)
    except json.JSONDecodeError as exc:
        raise SuiteDigestStale(f"{SUITE_PIN_FILE} is not JSON: {exc.msg}") from exc
    if (
        not isinstance(row, dict)
        or row.get("schema") != SUITE_DIGEST_SCHEMA
        or not isinstance(row.get("suite_digest"), str)
    ):
        raise SuiteDigestStale(f"{SUITE_PIN_FILE} is not a {SUITE_DIGEST_SCHEMA} pin")
    return row["suite_digest"]


def check_suite_digest() -> str:
    """Return the digest, or refuse when the definition moved away from its pin."""
    current, pinned = suite_digest(), pinned_suite_digest()
    if current != pinned:
        raise SuiteDigestStale(
            f"{SuiteDigestStale.code}: the sealed-suite definition hashes to {current}, "
            f"but {SUITE_PIN_FILE} pins {pinned}. A slot, seed, derivation, result schema "
            "or case review changed; review the change and repin with "
            "`python -m sharpearena.suite_digest pin`."
        )
    return current


def _pin_text(digest: str) -> str:
    return json.dumps({"schema": SUITE_DIGEST_SCHEMA, "suite_digest": digest}, indent=2) + "\n"


def _main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m sharpearena.suite_digest")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("show", help="print the digest and whether it matches the pin")
    pin = sub.add_parser("pin", help="write the current digest to the pin file")
    pin.add_argument("--file", type=Path, help="the pin file (default: the package's own)")
    args = parser.parse_args(argv)
    digest = suite_digest()
    if args.command == "pin":
        target = args.file or Path(__file__).resolve().parent / _DATA / SUITE_PIN_FILE
        target.write_text(_pin_text(digest), encoding="utf-8", newline="\n")
        print(f"pinned {digest} in {target}")
        return 0
    pinned = pinned_suite_digest()
    print(json.dumps({"suite_digest": digest, "pinned": pinned, "matches": digest == pinned}))
    return 0 if digest == pinned else 1


__all__ = [
    "SUITE_DIGEST_SCHEMA",
    "SuiteDigestStale",
    "check_suite_digest",
    "pinned_suite_digest",
    "suite_definition",
    "suite_digest",
]


if __name__ == "__main__":
    raise SystemExit(_main())
