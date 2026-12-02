"""The sealed-suite digest: pinned, sensitive to every part of the suite, and on the record."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("sharpearena.sharpearena_py")

from sharpearena import _spec_hash, case_review, eval_seeds, sealed_material, suite_digest  # noqa: E402
from sharpearena.sharpearena_py import spec_hash  # noqa: E402
from sharpearena.suite_digest import (  # noqa: E402
    SuiteDigestStale,
    check_suite_digest,
    pinned_suite_digest,
    suite_definition,
)


def test_the_pin_matches_the_suite_definition() -> None:
    """The CI gate: a change to the suite fails here until the pin is moved on purpose."""
    assert check_suite_digest() == pinned_suite_digest()


@pytest.mark.parametrize("text", ["{broken", "[1]", '{"schema": "other", "suite_digest": "x"}', "{}"])
def test_a_corrupt_pin_is_refused_by_type(text) -> None:
    with pytest.raises(SuiteDigestStale):
        pinned_suite_digest(text)


def test_the_digest_names_the_engine_spec_hash() -> None:
    definition = suite_definition()
    assert definition["spec_hash"] == _spec_hash.EXPECTED_SPEC_HASH == str(spec_hash())
    assert definition["sealed_set"]["result_schema"] == eval_seeds.SEALED_RESULT_SCHEMA


def _reviews_with(edit):
    real = case_review._read_data

    def read(name: str) -> str:
        text = real(name)
        if name != case_review.REVIEWS_FILE:
            return text
        row = json.loads(text)
        edit(row)
        return json.dumps(row)

    return read


@pytest.mark.parametrize(
    "change",
    [
        "public_seed",
        "added_slot",
        "result_schema",
        "spec_hash",
        "canary_domain",
        "case_review",
        "owner",
    ],
)
def test_every_part_of_the_suite_moves_the_digest(change, monkeypatch) -> None:
    before = suite_digest.suite_digest()
    if change == "public_seed":
        seeds = dict(eval_seeds.EVAL_SEEDS, held_out_07=eval_seeds.EVAL_SEEDS["held_out_07"] + 1)
        monkeypatch.setattr(eval_seeds, "EVAL_SEEDS", seeds)
    elif change == "added_slot":
        seeds = dict(eval_seeds.EVAL_SEEDS, held_out_08=eval_seeds.EVAL_SEED_BASE + 9001)
        monkeypatch.setattr(eval_seeds, "EVAL_SEEDS", seeds)
    elif change == "result_schema":
        monkeypatch.setattr(eval_seeds, "SEALED_RESULT_SCHEMA", "sharpearena.sealed-eval-result.v9")
    elif change == "spec_hash":
        monkeypatch.setattr(_spec_hash, "EXPECTED_SPEC_HASH", "0000000000000000")
    elif change == "canary_domain":
        monkeypatch.setattr(sealed_material, "CANARY_DOMAIN", "sharpearena/sealed-canary/v2")
    elif change == "case_review":
        review = {
            "slot": "held_out_00",
            "status": "reviewed",
            "reviewer": "Tiberiu Toca",
            "date": "2026-12-01",
            "decision": "admit",
            "notes": "Replayed the scenario and checked the tape.",
        }
        monkeypatch.setattr(
            case_review, "_read_data", _reviews_with(lambda r: r["cases"].__setitem__(0, review))
        )
    elif change == "owner":
        real = case_review._read_data
        monkeypatch.setattr(
            case_review,
            "_read_data",
            lambda name: real(name).replace("Tiberiu Toca", "Someone Else")
            if name == case_review.GOVERNANCE_FILE
            else real(name),
        )
    after = suite_digest.suite_digest()
    assert after != before
    with pytest.raises(SuiteDigestStale, match="suite_digest_stale"):
        check_suite_digest()


def test_reformatting_the_review_file_does_not_move_the_digest(monkeypatch) -> None:
    before = suite_digest.suite_digest()
    real = case_review._read_data
    monkeypatch.setattr(
        case_review,
        "_read_data",
        lambda name: json.dumps(json.loads(real(name)), separators=(",", ":"))
        if name == case_review.REVIEWS_FILE
        else real(name),
    )
    assert suite_digest.suite_digest() == before


def _sealed_run(tmp_path, **kwargs):
    private = tmp_path / "private"
    private.mkdir()
    material = sealed_material.new_sealed_material()
    material_file = sealed_material.write_sealed_material(private / "sealed.json", material)
    workspace = tmp_path / "agent"
    workspace.mkdir()
    (workspace / "prompt.md").write_text("Return one Decision.")
    manifest = workspace / "context.json"
    manifest.write_text(
        json.dumps(
            {
                "schema": "sharpearena.context-manifest.v1",
                "inputs": [{"kind": "prompt", "path": "prompt.md"}],
            }
        )
    )
    record = eval_seeds.evaluate_sealed_eval_set(
        material_file=material_file, workspace=workspace, context_manifest=manifest, **kwargs
    )
    return record, material, workspace


def test_a_sealed_record_names_the_suite_and_the_engine(tmp_path) -> None:
    record, material, workspace = _sealed_run(
        tmp_path, n_symbols=2, n_days=30, max_steps=6, n_trials=8
    )
    assert record["schema"] == "sharpearena.sealed-eval-result.v2"
    assert record["suite_digest"] == pinned_suite_digest()
    assert record["spec_hash"] == _spec_hash.EXPECTED_SPEC_HASH
    assert record["set_id"] == eval_seeds.SEALED_SET_ID
    assert record["canary"] == material.set_canary.marker()
    assert record["admission"]["unreviewed"] == list(eval_seeds.EVAL_SEEDS)
    assert record["context_scan"]["input_kinds"] == ["prompt"]
    assert record["context_scan"]["passed"] is True
    assert list(record["results"]) == list(eval_seeds.EVAL_SEEDS)
    text = json.dumps(record)
    assert material.salt.hex() not in text
    assert str(workspace) not in text


def test_a_stale_suite_refuses_the_run_before_any_episode(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(suite_digest, "pinned_suite_digest", lambda text=None: "0" * 64)

    def must_not_run(**_kwargs):
        raise AssertionError("an episode ran on an unpinned suite")

    monkeypatch.setattr(eval_seeds, "evaluate_eval_set", must_not_run)
    with pytest.raises(SuiteDigestStale):
        _sealed_run(tmp_path)


def test_show_cli_reports_a_match() -> None:
    import subprocess
    import sys

    out = subprocess.run(
        [sys.executable, "-m", "sharpearena.suite_digest", "show"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert out.returncode == 0, out.stderr
    assert json.loads(out.stdout)["matches"] is True
