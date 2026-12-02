"""The produced-file secret scan and the sealed grading entry point.

Positive controls first: a salt planted in each encoding must be found, otherwise a clean
scan of the real workflow below means nothing. Then the real sealed workflow is run end to
end and every file it writes is scanned for the salt and for the derived seeds.
"""

from __future__ import annotations

import base64
import gzip
import hashlib
import json
import os
import uuid

import pytest

from sharpearena import (
    evaluate_sealed_eval_set,
    scan_for_secrets,
    sealed_eval_seeds,
    secret_forms,
)
from sharpearena.eval_seeds import SEALED_RESULT_SCHEMA


def _salt() -> bytes:
    return f"NEEDLE-{uuid.uuid4().hex}".encode("ascii")


def _plants(salt: bytes) -> dict[str, bytes]:
    """The salt embedded in each encoding, inside surrounding text."""
    prefix = b"run log: "
    out = {
        "raw": prefix + salt,
        "hex": prefix + salt.hex().encode(),
        "hex_upper": prefix + salt.hex().upper().encode(),
        "percent": b"https://x.test/?s=" + "".join(f"%{b:02X}" for b in salt).encode(),
        "json_array": json.dumps({"salt": list(salt)}).encode(),
    }
    for offset in range(3):
        blob = b"A" * offset + salt + b"trailing"
        out[f"base64_offset{offset}"] = base64.b64encode(blob)
        out[f"base64url_offset{offset}"] = base64.urlsafe_b64encode(blob)
    return out


@pytest.mark.parametrize("encoding", list(_plants(b"x" * 16)))
def test_a_planted_salt_is_found_in_every_encoding(tmp_path, encoding) -> None:
    salt = _salt()
    (tmp_path / "artifact.txt").write_bytes(_plants(salt)[encoding])
    report = scan_for_secrets([tmp_path], [salt])
    assert not report.passed
    assert report.leaks, f"{encoding} went undetected"


def test_a_salt_inside_a_gzip_file_is_found(tmp_path) -> None:
    salt = _salt()
    (tmp_path / "trace.jsonl.gz").write_bytes(gzip.compress(b'{"salt": "' + salt + b'"}'))
    assert not scan_for_secrets([tmp_path], [salt]).passed


def test_the_scan_fails_closed(tmp_path) -> None:
    salt = _salt()
    # Nothing to scan is not a clean result.
    assert not scan_for_secrets([tmp_path], [salt]).passed
    # A path that cannot be read fails the scan.
    report = scan_for_secrets([tmp_path / "missing.json"], [salt])
    assert report.unreadable and not report.passed
    # A corrupt gzip file cannot be read, so it cannot be cleared.
    (tmp_path / "broken.gz").write_bytes(b"\x1f\x8b not really gzip")
    report = scan_for_secrets([tmp_path], [salt])
    assert report.unreadable and not report.passed
    with pytest.raises(ValueError, match="at least"):
        secret_forms(b"short")
    with pytest.raises(ValueError, match="nothing to scan"):
        scan_for_secrets([tmp_path], [])


def test_an_unrelated_file_is_clean(tmp_path) -> None:
    (tmp_path / "a.json").write_text(json.dumps({"x": list(range(100))}))
    report = scan_for_secrets([tmp_path], [_salt()], extra_needles=["9999999999999"])
    assert report.passed and len(report.scanned) == 1


def _material_file(tmp_path, salt: bytes):
    from sharpearena.sealed_material import new_sealed_material, write_sealed_material

    private = tmp_path / "private"
    private.mkdir()
    return write_sealed_material(private / "sealed.json", new_sealed_material(salt))


def test_sealed_grading_refuses_without_its_material(tmp_path) -> None:
    from sharpearena.sealed_material import SealedMaterialRefused

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    with pytest.raises(SealedMaterialRefused) as exc:
        evaluate_sealed_eval_set(
            material_file=tmp_path / "absent.json",
            workspace=workspace,
            context_manifest=tmp_path / "absent-context.json",
        )
    assert exc.value.code == "material_unreadable"
    # A salt passed as a value is refused, set or unset: the realistic way the wrong salt
    # arrives is an inherited environment variable or a committed constant.
    for value in (None, b"", _salt(), os.environ.get("SHARPEARENA_SALT_THAT_IS_NOT_SET")):
        with pytest.raises(SealedMaterialRefused) as exc:
            evaluate_sealed_eval_set(
                material_file=tmp_path / "absent.json",
                workspace=workspace,
                context_manifest=tmp_path / "absent-context.json",
                salt=value,
            )
        assert exc.value.code == "salt_custody"
    with pytest.raises(TypeError):
        evaluate_sealed_eval_set(workspace=workspace)  # type: ignore[call-arg]
    # A real run always has an agent, so the workspace check cannot be switched off.
    with pytest.raises(SealedMaterialRefused) as exc:
        evaluate_sealed_eval_set(
            material_file=_material_file(tmp_path, _salt()),
            workspace=None,
            context_manifest=tmp_path / "absent-context.json",
        )
    assert exc.value.code == "workspace_required"


def test_the_sealed_workflow_writes_only_the_hash(tmp_path) -> None:
    salt = _salt()
    workspace = tmp_path / "workspace"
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
    result = evaluate_sealed_eval_set(
        material_file=_material_file(tmp_path, salt),
        workspace=workspace,
        context_manifest=manifest,
        n_symbols=2,
        n_days=40,
        max_steps=8,
        n_trials=8,
    )
    assert result["schema"] == SEALED_RESULT_SCHEMA
    assert result["salt_sha256"] == hashlib.sha256(salt).hexdigest()
    # Produced files go to their own directory: the private material holds the salt.
    out = tmp_path / "out"
    out.mkdir()
    (out / "commitment.txt").write_text(result["salt_sha256"])
    (out / "result.json").write_text(json.dumps(result))
    (out / "result.json.gz").write_bytes(gzip.compress(json.dumps(result).encode()))

    # The derived seeds are hidden until the reveal too, so they are needles as well.
    seeds = [str(s) for s in sealed_eval_seeds(salt).values()]
    report = scan_for_secrets([out], [salt], extra_needles=seeds)
    assert report.passed, (report.leaks, report.unreadable)
    assert len(report.scanned) == 3
