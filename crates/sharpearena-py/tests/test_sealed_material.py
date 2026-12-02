"""Sealed material: the salt, a canary per sealed set and per slot, and the scan for them.

The canary construction must match ``sharpebench_attest::make_canary`` byte for byte; the
shared fixture ``contract/attestation/canary.json`` is checked here and by the Rust test
``crates/sharpearena/tests/sealed_canary.rs`` against the published crate.
"""

from __future__ import annotations

import gzip
import json
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("sharpearena.sharpearena_py")

from sharpearena.eval_seeds import EVAL_SEEDS, SEALED_SET_ID, sealed_eval_seeds  # noqa: E402
from sharpearena.sealed_material import (  # noqa: E402
    CANARY_WARNING,
    SCAN_METHOD,
    SET_LEVEL,
    SealedMaterialRefused,
    canary_seed_material,
    embed_canary,
    load_sealed_material,
    make_canary,
    new_sealed_material,
    parse_sealed_material,
    scan_for_canaries,
    write_sealed_material,
)

FIXTURE = (
    Path(__file__).resolve().parents[2]
    / "sharpearena"
    / "contract"
    / "attestation"
    / "canary.json"
)
SALT = bytes(range(1, 33))


def _material():
    return new_sealed_material(SALT)


def test_canary_matches_the_shared_fixture() -> None:
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    for case in fixture["cases"]:
        canary = make_canary(bytes.fromhex(case["seed_material_hex"]))
        assert canary.id == case["id"]
        assert canary.token == case["token"]
        assert canary.marker() == case["marker"]
    derived = fixture["sealed_slot"]
    seed = canary_seed_material(bytes.fromhex(derived["salt_hex"]), derived["set_id"], derived["slot"])
    assert seed.hex() == derived["seed_material_hex"]


def test_every_slot_and_the_set_carry_a_distinct_canary() -> None:
    material = _material()
    canaries = material.canaries()
    assert set(canaries) == {SET_LEVEL, *EVAL_SEEDS}
    tokens = [c.token for c in canaries.values()]
    assert len(set(tokens)) == len(tokens)
    assert all(len(t) == 64 and len(c.id) == 16 for t, c in zip(tokens, canaries.values()))
    other = new_sealed_material(bytes(reversed(SALT)))
    assert not set(tokens) & {c.token for c in other.canaries().values()}


def test_the_marker_line_carries_the_warning_and_embeds_as_a_prefix() -> None:
    canary = _material().set_canary
    assert canary.marker().startswith(CANARY_WARNING)
    embedded = embed_canary("body\nline two", canary)
    assert embedded.splitlines()[0] == canary.marker()
    assert embedded.endswith("body\nline two")


def test_the_salt_never_prints() -> None:
    material = _material()
    assert SALT.hex() not in repr(material)
    assert repr(SALT) not in repr(material)


def test_material_round_trips_and_is_never_overwritten(tmp_path) -> None:
    path = tmp_path / "sealed.json"
    write_sealed_material(path, _material())
    loaded = load_sealed_material(path)
    assert loaded == _material()
    assert loaded.set_id == SEALED_SET_ID
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["canary"] == loaded.set_canary.marker()
    with pytest.raises(SealedMaterialRefused) as exc:
        write_sealed_material(path, new_sealed_material())
    assert exc.value.code == "material_exists"
    assert load_sealed_material(path) == loaded


def _record() -> dict:
    from sharpearena.sealed_material import _record as record

    return record(_material())


@pytest.mark.parametrize(
    ("edit", "code"),
    [
        (lambda r: r.update(schema="sharpearena.sealed-material.v0"), "unknown_material_schema"),
        (lambda r: r.update(set_id="another-set"), "unknown_sealed_set"),
        (lambda r: r.update(slots=r["slots"][:-1]), "slot_mismatch"),
        (lambda r: r.update(salt_hex="00" * 8), "invalid_salt"),
        (lambda r: r.update(salt_hex="not hex"), "invalid_salt"),
        (lambda r: r.pop("canaries"), "missing_canary"),
        (lambda r: r["canaries"].pop("held_out_03"), "missing_canary"),
        (lambda r: r["canaries"]["held_out_03"].update(token="0" * 64), "canary_mismatch"),
        (lambda r: r["canaries"][SET_LEVEL].update(id="0" * 16), "canary_mismatch"),
        (lambda r: r.update(canary="stripped"), "canary_mismatch"),
        (lambda r: r.pop("canary"), "canary_mismatch"),
    ],
)
def test_a_defective_record_is_refused_by_code(edit, code) -> None:
    record = _record()
    edit(record)
    with pytest.raises(SealedMaterialRefused) as exc:
        parse_sealed_material(json.dumps(record))
    assert exc.value.code == code


def test_unreadable_and_malformed_material_is_refused(tmp_path) -> None:
    with pytest.raises(SealedMaterialRefused) as exc:
        load_sealed_material(tmp_path / "absent.json")
    assert exc.value.code == "material_unreadable"
    with pytest.raises(SealedMaterialRefused) as exc:
        parse_sealed_material("{not json")
    assert exc.value.code == "malformed_material"


def test_a_planted_token_is_found_and_named(tmp_path) -> None:
    material = _material()
    (tmp_path / "clean.txt").write_text("nothing sealed here")
    slot_canary = material.case_canaries["held_out_05"]
    (tmp_path / "prompt.md").write_text(f"few-shot example\n{slot_canary.token}\n")
    (tmp_path / "result.json.gz").write_bytes(
        gzip.compress(embed_canary("{}", material.set_canary).encode())
    )
    report = scan_for_canaries([tmp_path], material)
    assert not report.passed
    found = {(Path(h.path).name, h.marker, h.slot) for h in report.hits}
    assert ("prompt.md", "canary_token", "held_out_05") in found
    assert ("result.json.gz", "canary_token", SET_LEVEL) in found
    assert len(report.scanned) == 3
    assert report.as_record()["method"] == SCAN_METHOD


def test_a_planted_seed_or_salt_is_found(tmp_path) -> None:
    material = _material()
    seed = sealed_eval_seeds(SALT)["held_out_02"]
    (tmp_path / "memory.jsonl").write_text(json.dumps({"seed": seed}))
    (tmp_path / "notes.txt").write_text(f"salt={SALT.hex().upper()}")
    found = {(Path(h.path).name, h.marker, h.slot) for h in scan_for_canaries([tmp_path], material).hits}
    assert ("memory.jsonl", "sealed_seed", "held_out_02") in found
    assert ("notes.txt", "salt:hex_upper", SET_LEVEL) in found


def test_the_scan_fails_closed(tmp_path) -> None:
    material = _material()
    assert not scan_for_canaries([tmp_path], material).passed  # no file at all
    report = scan_for_canaries([tmp_path / "absent.txt"], material)
    assert not report.passed and report.unreadable


def test_near_misses_pass_and_the_limit_is_stated(tmp_path) -> None:
    """The scan is an exact substring search; these defeat it, and the method says so."""
    token = _material().set_canary.token
    (tmp_path / "upper.txt").write_text(token.upper())
    (tmp_path / "split.txt").write_text(token[:32] + "\n" + token[32:])
    (tmp_path / "reversed.txt").write_text(token[::-1])
    report = scan_for_canaries([tmp_path], _material())
    assert report.passed, report.hits
    assert "exact byte substring" in report.method


def _cli(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "sharpearena.sealed_material", *args],
        capture_output=True,
        text=True,
        check=False,
    )


def test_cli_exit_codes_and_no_token_in_output(tmp_path) -> None:
    material_path = tmp_path / "private" / "sealed.json"
    material_path.parent.mkdir()
    created = _cli("create", str(material_path))
    assert created.returncode == 0, created.stderr
    material = load_sealed_material(material_path)
    work = tmp_path / "work"
    work.mkdir()
    (work / "a.txt").write_text("clean")
    assert _cli("scan", "--material", str(material_path), str(work)).returncode == 0
    (work / "b.txt").write_text(material.case_canaries["held_out_01"].token)
    hit = _cli("scan", "--material", str(material_path), str(work))
    assert hit.returncode == 1
    assert '"slot": "held_out_01"' in hit.stdout
    for canary in material.canaries().values():
        assert canary.token not in hit.stdout + hit.stderr
    refused = _cli("scan", "--material", str(tmp_path / "missing.json"), str(work))
    assert refused.returncode == 2
    assert _cli("create", str(material_path)).returncode == 2
