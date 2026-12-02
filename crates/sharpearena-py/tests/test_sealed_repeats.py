"""Repeated runs of each sealed case (pass^k), and the audit of what the agent produced."""

from __future__ import annotations

import itertools
import json

import numpy as np
import pytest

pytest.importorskip("sharpearena.sharpearena_py")

from sharpearena import eval_seeds  # noqa: E402
from sharpearena.sealed_material import (  # noqa: E402
    SealedMaterialRefused,
    new_sealed_material,
    write_sealed_material,
)

SMALL = {"n_symbols": 2, "n_days": 30, "max_steps": 12, "n_trials": 8}


@pytest.fixture()
def sealed(tmp_path):
    private = tmp_path / "private"
    private.mkdir()
    material = new_sealed_material()
    material_file = write_sealed_material(private / "sealed.json", material)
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
    args = {"material_file": material_file, "workspace": workspace, "context_manifest": manifest}
    return args, material, workspace


def test_a_deterministic_policy_repeats_itself_and_says_so(sealed) -> None:
    args, _, _ = sealed
    record = eval_seeds.evaluate_sealed_eval_set(**args, repeats=3, **SMALL)
    repeats = record["repeats"]
    assert repeats["k"] == 3 and repeats["runs_identical"] is True
    for slot, row in repeats["per_slot"].items():
        passed = record["results"][slot]["passed_k"]
        assert row == {"passes": 3 if passed else 0, "pass_hat_k": passed}


def test_pass_hat_k_needs_every_run_to_pass(sealed) -> None:
    """A stochastic agent: each fresh policy draws its own weights."""
    args, _, _ = sealed
    counter = itertools.count()

    class Noisy:
        def __init__(self) -> None:
            self.rng = np.random.default_rng(next(counter))

        def __call__(self, obs):
            n = int(np.asarray(obs["closes"]).reshape(-1).shape[0])
            return self.rng.uniform(-1.0, 1.0, size=n).astype(np.float32)

    record = eval_seeds.evaluate_sealed_eval_set(**args, repeats=4, policy=Noisy, **SMALL)
    repeats = record["repeats"]
    assert repeats["runs_identical"] is False
    for row in repeats["per_slot"].values():
        assert 0 <= row["passes"] <= 4
        assert row["pass_hat_k"] is (row["passes"] == 4)


@pytest.mark.parametrize("bad", [0, -1, True, 1.5, "3"])
def test_invalid_repeats_are_refused_before_any_episode(sealed, bad, monkeypatch) -> None:
    args, _, _ = sealed
    monkeypatch.setattr(eval_seeds, "evaluate_eval_set", lambda **_: pytest.fail("ran"))
    with pytest.raises(SealedMaterialRefused) as exc:
        eval_seeds.evaluate_sealed_eval_set(**args, repeats=bad)
    assert exc.value.code == "invalid_repeats"


def _logging_policy(log_path, leak: bytes = b""):
    """An agent that writes a trace line per step, optionally with something it found."""

    class Logged:
        def __call__(self, obs):
            n = int(np.asarray(obs["closes"]).reshape(-1).shape[0])
            with open(log_path, "ab") as handle:
                handle.write(json.dumps({"closes": list(map(float, obs["closes"]))}).encode())
                handle.write(leak + b"\n")
            return np.full((n,), 1.0 / n, dtype=np.float32)

    return Logged


def test_a_clean_trace_is_audited_and_recorded(sealed) -> None:
    args, _, workspace = sealed
    traces = workspace / "traces"
    traces.mkdir()
    policy = _logging_policy(traces / "run.jsonl")
    record = eval_seeds.evaluate_sealed_eval_set(**args, policy=policy, trace_paths=[traces], **SMALL)
    assert record["trace_audit"]["passed"] is True
    assert record["trace_audit"]["n_files_scanned"] == 1
    assert eval_seeds.evaluate_sealed_eval_set(**args, **SMALL)["trace_audit"] is None


def test_an_agent_that_held_the_salt_gets_no_record(sealed) -> None:
    """Positive control: the agent read the material and logged what it found."""
    args, material, workspace = sealed
    traces = workspace / "traces"
    traces.mkdir()
    leaked = args["material_file"].read_bytes()
    policy = _logging_policy(traces / "run.jsonl", leak=leaked)
    with pytest.raises(SealedMaterialRefused) as exc:
        eval_seeds.evaluate_sealed_eval_set(**args, policy=policy, trace_paths=[traces], **SMALL)
    assert exc.value.code == "trace_burned"
    assert str(traces / "run.jsonl") in str(exc.value)
    assert material.salt.hex() not in str(exc.value)


def test_an_empty_or_missing_trace_is_refused(sealed) -> None:
    args, _, workspace = sealed
    empty = workspace / "empty"
    empty.mkdir()
    for paths in ([empty], [workspace / "absent.jsonl"]):
        with pytest.raises(SealedMaterialRefused) as exc:
            eval_seeds.evaluate_sealed_eval_set(**args, trace_paths=paths, **SMALL)
        assert exc.value.code == "trace_unreadable"
