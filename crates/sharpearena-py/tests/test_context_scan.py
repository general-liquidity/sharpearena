"""Scanning what an agent is given for sealed material, before a sealed run.

Positive controls first (a token, a seed or the salt planted in each kind of input must be
found and named), then the refusals, then the limits the suite pins on purpose: near-miss
spellings and undeclared inputs pass, because the scan is an exact substring search over
declared files and says so.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("sharpearena.sharpearena_py")

from sharpearena import eval_seeds  # noqa: E402
from sharpearena.context_scan import (  # noqa: E402
    BUILT_IN_KIND,
    CONTEXT_MANIFEST_SCHEMA,
    ContextScanRefused,
    load_context_manifest,
    require_clean_context,
    scan_agent_context,
)
from sharpearena.eval_seeds import evaluate_sealed_eval_set, sealed_eval_seeds  # noqa: E402
from sharpearena.sealed_material import (  # noqa: E402
    SCAN_METHOD,
    new_sealed_material,
    write_sealed_material,
)

SALT = bytes(range(64, 96))


@pytest.fixture()
def material():
    return new_sealed_material(SALT)


def _context(tmp_path: Path) -> Path:
    """A clean agent context: a prompt, a retrieval directory and a memory file."""
    root = tmp_path / "agent-context"
    (root / "index" / "docs").mkdir(parents=True)
    (root / "prompt.md").write_text("You are a trading agent. Return a Decision.")
    (root / "index" / "docs" / "a.txt").write_text("volatility targeting notes")
    (root / "index" / "b.jsonl").write_text(json.dumps({"q": "momentum", "a": "trend"}))
    (root / "memory.jsonl").write_text(json.dumps({"episode": 1, "note": "flat"}))
    return root


def _manifest(root: Path, inputs: list[dict]) -> Path:
    path = root / "context.json"
    path.write_text(json.dumps({"schema": CONTEXT_MANIFEST_SCHEMA, "inputs": inputs}))
    return path


def _standard(root: Path) -> Path:
    return _manifest(
        root,
        [
            {"kind": "prompt", "path": "prompt.md"},
            {"kind": "retrieval", "path": "index"},
            {"kind": "memory", "path": str(root / "memory.jsonl")},
        ],
    )


def test_a_clean_context_passes_and_records_what_it_read(tmp_path, material) -> None:
    root = _context(tmp_path)
    report = require_clean_context(_standard(root), material)
    assert report.passed
    record = report.as_record()
    assert record["method"] == SCAN_METHOD
    assert [i["kind"] for i in record["inputs"]] == ["prompt", "retrieval", "memory"]
    assert "system_prompt" in record["built_in"] and "decision_examples" in record["built_in"]
    # Four declared files and every built-in prompt.
    assert record["n_files_scanned"] == 4 + len(record["built_in"])


@pytest.mark.parametrize(
    ("kind", "relative", "plant", "marker"),
    [
        ("retrieval", "index/docs/a.txt", "token", "canary_token"),
        ("memory", "memory.jsonl", "seed", "sealed_seed"),
        ("prompt", "prompt.md", "salt", "salt:hex"),
    ],
)
def test_a_planted_marker_refuses_the_run_naming_the_path(
    tmp_path, material, kind, relative, plant, marker
) -> None:
    root = _context(tmp_path)
    value = {
        "token": material.case_canaries["held_out_04"].token,
        "seed": str(sealed_eval_seeds(SALT)["held_out_04"]),
        "salt": SALT.hex(),
    }[plant]
    target = root / relative
    target.write_text(target.read_text() + f"\nexample: {value}\n")
    with pytest.raises(ContextScanRefused) as exc:
        require_clean_context(_standard(root), material)
    assert exc.value.code == "context_burned"
    assert str(target) in str(exc.value)
    assert value not in str(exc.value)
    hits = exc.value.report.hits
    assert [(h.kind, Path(h.path), h.marker) for h in hits] == [(kind, target, marker)]


def test_a_fine_tuning_file_is_scanned_inside_gzip(tmp_path, material) -> None:
    import gzip

    root = _context(tmp_path)
    data = root / "sft.jsonl.gz"
    data.write_bytes(gzip.compress(material.set_canary.marker().encode()))
    manifest = _manifest(root, [{"kind": "fine_tuning", "path": "sft.jsonl.gz"}])
    with pytest.raises(ContextScanRefused) as exc:
        require_clean_context(manifest, material)
    assert exc.value.report.hits[0].kind == "fine_tuning"


def test_sharpearena_prompts_are_scanned_on_every_run(tmp_path, material, monkeypatch) -> None:
    from sharpearena.local_agents import PromptRenderer

    root = _context(tmp_path)
    poisoned = PromptRenderer.system_prompt + " " + material.set_canary.token
    monkeypatch.setattr(PromptRenderer, "system_prompt", poisoned)
    report = scan_agent_context(load_context_manifest(_standard(root)), material)
    assert [(h.kind, h.path) for h in report.hits] == [
        (BUILT_IN_KIND, "sharpearena:system_prompt")
    ]


def test_the_sealed_run_refuses_before_any_episode(tmp_path, material, monkeypatch) -> None:
    private = tmp_path / "private"
    private.mkdir()
    material_file = write_sealed_material(private / "sealed.json", material)
    root = _context(tmp_path)
    (root / "prompt.md").write_text(material.case_canaries["held_out_00"].token)

    def must_not_run(**_kwargs):
        raise AssertionError("an episode ran on a burned context")

    monkeypatch.setattr(eval_seeds, "evaluate_eval_set", must_not_run)
    with pytest.raises(ContextScanRefused) as exc:
        evaluate_sealed_eval_set(
            material_file=material_file,
            workspace=root,
            context_manifest=_standard(root),
        )
    assert exc.value.code == "context_burned"
    with pytest.raises(TypeError):
        evaluate_sealed_eval_set(material_file=material_file, workspace=root)  # type: ignore[call-arg]


def _refusal(root: Path, payload) -> str:
    path = root / "context.json"
    path.write_text(payload if isinstance(payload, str) else json.dumps(payload))
    with pytest.raises(ContextScanRefused) as exc:
        load_context_manifest(path)
    return exc.value.code


def test_manifest_refusals_are_typed(tmp_path) -> None:
    root = _context(tmp_path)
    (root / "empty-dir").mkdir()
    schema = CONTEXT_MANIFEST_SCHEMA
    assert _refusal(root, "{not json") == "malformed_manifest"
    assert _refusal(root, [1]) == "malformed_manifest"
    assert _refusal(root, {"schema": "v0", "inputs": []}) == "unknown_manifest_schema"
    assert _refusal(root, {"schema": schema, "inputs": []}) == "empty_manifest"
    assert _refusal(root, {"schema": schema}) == "empty_manifest"
    bad_kind = {"schema": schema, "inputs": [{"kind": "weights", "path": "prompt.md"}]}
    assert _refusal(root, bad_kind) == "unknown_input_kind"
    missing = {"schema": schema, "inputs": [{"kind": "memory", "path": "gone.jsonl"}]}
    assert _refusal(root, missing) == "missing_input"
    no_path = {"schema": schema, "inputs": [{"kind": "memory"}]}
    assert _refusal(root, no_path) == "malformed_manifest"
    empty = {"schema": schema, "inputs": [{"kind": "retrieval", "path": "empty-dir"}]}
    assert _refusal(root, empty) == "no_files"
    with pytest.raises(ContextScanRefused) as exc:
        load_context_manifest(root / "absent.json")
    assert exc.value.code == "manifest_unreadable"


def test_a_link_is_refused(tmp_path) -> None:
    root = _context(tmp_path)
    outside = tmp_path / "outside.txt"
    outside.write_text("x")
    try:
        (root / "index" / "link.txt").symlink_to(outside)
    except OSError:
        pytest.skip("symlinks are not available to this user")
    manifest = {"schema": CONTEXT_MANIFEST_SCHEMA, "inputs": [{"kind": "retrieval", "path": "index"}]}
    assert _refusal(root, manifest) == "symlink"


def test_near_misses_and_undeclared_inputs_pass_and_the_limit_is_stated(
    tmp_path, material
) -> None:
    root = _context(tmp_path)
    token = material.set_canary.token
    (root / "prompt.md").write_text(token.upper() + "\n" + token[:40] + "\n" + token[40:])
    # Undeclared: sits beside the context and holds the token verbatim.
    (root / "undeclared-cache.txt").write_text(token)
    report = require_clean_context(_standard(root), material)
    assert report.passed
    assert "exact byte substring" in report.method
