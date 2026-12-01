"""Trace schema 1.1.0: a native, validated episode identity block, opt-in at the writer."""

from __future__ import annotations

import json
from copy import deepcopy

import pytest

import sharpearena
from sharpearena._spec_hash import EXPECTED_SPEC_HASH
from sharpearena.trace import (
    SCHEMA_VERSION,
    SCHEMA_VERSION_1_1,
    SUPPORTED_SCHEMA_VERSIONS,
    RolloutTraceWriter,
)
from sharpearena.trace_identity import (
    DECLARED_FIELDS,
    IDENTITY_KEYS,
    EpisodeIdentityError,
    IdentityDefect,
    validate_episode_identity,
)
from sharpearena.trace_promotion import (
    TraceDefect,
    TraceIntegrityError,
    load_trace_strict,
)

LINEAGE = {
    "environment_id": "sharpearena-gym-v0",
    "model_digest": "sha256:model",
    "scaffold_digest": "sha256:scaffold",
    "contract_version": "1.0",
    "dataset_sha256": "sha256:data",
}


def _declared(**overrides):
    block = {
        "env_kind": "gym_scalar",
        "lane": None,
        "mode": "train",
        "reset_seed": 7,
        "seed_semantics": "gym_seedsequence_split",
        "native_seeds": {"scenario": 11, "execution": 12},
        "dataset": {
            "source": "synthetic",
            "dataset_fnv1a64": "00ff00ff00ff00ff",
            "n_symbols": 2,
            "n_bars": 40,
            "window_start": 0,
            "window_end": 40,
        },
        "symbols": ["AAA", "BBB"],
        "max_weight": 1.0,
        "allow_short": False,
        "env_kwargs": {},
        "episode_cap": None,
        "autoreset": {"mode": "none", "scenarios": "none"},
        "episode_index": 0,
        "wrapper_stack": [],
        "reward_definition": "engine_bar_return",
        "observation_form": "gym_dict",
        "observation_timing": "pre_action",
        "decision_form": "target_weight_vector",
        "action_label_convention": "sign_of_target",
    }
    block.update(overrides)
    return block


def _vector_lane():
    return _declared(
        env_kind="gym_vector_lane",
        lane=1,
        seed_semantics="vector_literal",
        episode_cap=8,
        autoreset={"mode": "next_step", "scenarios": "replay"},
    )


def _record(writer, n=3):
    for step in range(n):
        writer.record_step(
            step=step,
            observation={"close": 100.0 + step},
            decision={"orders": []},
            reward=0.01 * (step + 1),
            info={"scenario_seed": 7},
        )


def _write(path, identity=None, meta_extra=None):
    with RolloutTraceWriter(str(path), episode_identity=identity) as writer:
        _record(writer)
        return writer.finalize(dict(LINEAGE) if meta_extra is None else meta_extra)


def test_field_set_is_sharpeval_identity_block_without_its_schema_key():
    assert len(DECLARED_FIELDS) == 20
    assert IDENTITY_KEYS == frozenset(DECLARED_FIELDS) | {"arena_version", "spec_hash"}
    assert SUPPORTED_SCHEMA_VERSIONS == (
        "sharpearena.trace/1.0.0",
        "sharpearena.trace/1.1.0",
    )


def test_default_writer_output_is_unchanged_1_0(tmp_path):
    meta = _write(tmp_path / "plain.jsonl")
    assert meta["schema_version"] == SCHEMA_VERSION == "sharpearena.trace/1.0.0"
    assert "episode_identity" not in meta
    assert load_trace_strict(tmp_path / "plain.jsonl").meta["schema_version"] == SCHEMA_VERSION


@pytest.mark.parametrize("declared", [_declared(), _vector_lane()], ids=["scalar", "lane"])
def test_identity_opts_into_1_1_and_reads_back(tmp_path, declared):
    path = tmp_path / "identity.jsonl"
    meta = _write(path, identity=declared)
    assert meta["schema_version"] == SCHEMA_VERSION_1_1
    block = meta["episode_identity"]
    assert block["arena_version"] == sharpearena.__version__
    assert block["spec_hash"] == EXPECTED_SPEC_HASH
    assert {k: block[k] for k in DECLARED_FIELDS} == declared

    trace = load_trace_strict(path)
    assert trace.meta["schema_version"] == SCHEMA_VERSION_1_1
    assert trace.meta["episode_identity"] == block
    line = path.read_bytes().splitlines()[-1]
    assert json.loads(line)["episode_identity"] == block


@pytest.mark.parametrize(
    "mutate, reason, field",
    [
        (lambda b: b.update(extra=1), IdentityDefect.UNKNOWN_KEY, ""),
        (lambda b: b.pop("mode"), IdentityDefect.MISSING_KEY, ""),
        (lambda b: b.update(mode="test"), IdentityDefect.UNKNOWN_VARIANT, "mode"),
        (lambda b: b.update(reset_seed=-1), IdentityDefect.OUT_OF_RANGE, "reset_seed"),
        (lambda b: b.update(reset_seed=True), IdentityDefect.WRONG_TYPE, "reset_seed"),
        (lambda b: b.update(max_weight=1.5), IdentityDefect.OUT_OF_RANGE, "max_weight"),
        (lambda b: b.update(max_weight=10**400), IdentityDefect.OUT_OF_RANGE, "max_weight"),
        (lambda b: b.update(max_weight=float("nan")), IdentityDefect.OUT_OF_RANGE, "max_weight"),
        (lambda b: b.update(lane=0), IdentityDefect.INCONSISTENT, "lane"),
        (lambda b: b.update(symbols=["AAA"]), IdentityDefect.INCONSISTENT, "symbols"),
        (lambda b: b.update(symbols=["AAA", "AAA"]), IdentityDefect.INCONSISTENT, "symbols"),
        (lambda b: b.update(wrapper_stack=["Clip"]), IdentityDefect.INCONSISTENT, "wrapper_stack"),
        (lambda b: b["dataset"].update(window_end=41), IdentityDefect.INCONSISTENT, "dataset"),
        (lambda b: b["native_seeds"].pop("execution"), IdentityDefect.MISSING_KEY, "native_seeds"),
        (lambda b: b.update(arena_version="0.0.1"), IdentityDefect.WRITER_FIELD_CONFLICT, "arena_version"),
    ],
)
def test_writer_refuses_a_malformed_identity_before_recording(tmp_path, mutate, reason, field):
    declared = deepcopy(_declared())
    mutate(declared)
    with pytest.raises(EpisodeIdentityError) as caught:
        RolloutTraceWriter(str(tmp_path / "never.jsonl"), episode_identity=declared)
    assert caught.value.reason is reason
    assert caught.value.field == field
    assert not (tmp_path / "never.jsonl").exists()


def test_a_matching_declared_writer_field_is_accepted():
    declared = _declared(arena_version=sharpearena.__version__, spec_hash=EXPECTED_SPEC_HASH)
    RolloutTraceWriter(None, episode_identity=declared)


def test_writer_freezes_the_validated_identity(tmp_path):
    path = tmp_path / "snapshot.jsonl"
    declared = _declared(env_kwargs={"custom": ["original"]})
    with RolloutTraceWriter(str(path), episode_identity=declared) as writer:
        declared["dataset"]["window_end"] = 41
        declared["symbols"].append("CCC")
        declared["env_kwargs"]["custom"].append("changed")
        _record(writer)
        result = writer.finalize(dict(LINEAGE))

    recorded = load_trace_strict(path).meta["episode_identity"]
    assert recorded["dataset"]["window_end"] == 40
    assert recorded["symbols"] == ["AAA", "BBB"]
    assert recorded["env_kwargs"] == {"custom": ["original"]}
    assert result["episode_identity"] == recorded


@pytest.mark.parametrize("key", ["schema_version", "episode_identity", "kind"])
def test_meta_extra_cannot_override_writer_owned_1_1_keys(tmp_path, key):
    writer = RolloutTraceWriter(None, episode_identity=_declared())
    _record(writer)
    with pytest.raises(ValueError, match="the writer owns them"):
        writer.finalize({**LINEAGE, key: "x"})


def test_a_1_0_trace_carrying_identity_in_meta_extra_still_reads(tmp_path):
    # SharpeVal's adapter writes its block through meta_extra under 1.0.0.
    meta_extra = {**LINEAGE, "episode_identity": {"identity_schema": "x", "free": "form"}}
    _write(tmp_path / "legacy.jsonl", meta_extra=meta_extra)
    trace = load_trace_strict(tmp_path / "legacy.jsonl")
    assert trace.meta["schema_version"] == SCHEMA_VERSION
    assert trace.meta["episode_identity"]["free"] == "form"


def _rewrite_meta(path, change):
    lines = path.read_bytes().splitlines()
    meta = json.loads(lines[-1])
    change(meta)
    lines[-1] = json.dumps(meta).encode()
    path.write_bytes(b"\n".join(lines) + b"\n")


@pytest.mark.parametrize(
    "change, reason",
    [
        (lambda m: m.pop("episode_identity"), TraceDefect.MISSING_EPISODE_IDENTITY),
        (lambda m: m["episode_identity"].update(mode="test"), TraceDefect.INVALID_EPISODE_IDENTITY),
        (lambda m: m["episode_identity"].update(spec_hash="XYZ"), TraceDefect.INVALID_EPISODE_IDENTITY),
        (lambda m: m.update(schema_version="sharpearena.trace/2.0.0"), TraceDefect.UNSUPPORTED_SCHEMA_VERSION),
    ],
)
def test_strict_reader_refuses_a_bad_1_1_meta(tmp_path, change, reason):
    path = tmp_path / "bad.jsonl"
    _write(path, identity=_declared())
    _rewrite_meta(path, change)
    with pytest.raises(TraceIntegrityError) as caught:
        load_trace_strict(path)
    assert caught.value.reason is reason


def test_validator_returns_a_plain_copy():
    block = {**_declared(), "arena_version": "0.32.0", "spec_hash": EXPECTED_SPEC_HASH}
    copy = validate_episode_identity(block)
    assert copy == block and copy is not block
