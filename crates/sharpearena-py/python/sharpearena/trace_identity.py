"""The episode identity block of a ``sharpearena.trace/1.1.0`` rollout trace.

A 1.0.0 trace records almost nothing that identifies the episode it holds, so a
consumer that needs the scenario, the seeds or the recording conventions has had to
carry them in ``finalize(meta_extra=...)`` under a key of its own. Schema 1.1.0 gives
that block a native home: the meta record's ``episode_identity`` object, with the
field set and enumerations below, validated by the writer before it is written and by
:func:`~sharpearena.trace_promotion.load_trace_strict` when it is read.

The field set is the one SharpeVal's Arena adapter reads (SE-09 decision 1), without
its ``identity_schema`` key: in a 1.1.0 trace the trace schema version is the identity
version. ``arena_version`` and ``spec_hash`` are filled in by the writer from the
installed package rather than taken from the caller. Every other field is a
declaration by the producer. This module checks its shape and internal consistency; it
does not replay the episode.
"""

from __future__ import annotations

import re
from copy import deepcopy
from enum import Enum
from typing import Any, Mapping, Optional

#: Fields the writer fills from the installed package.
WRITER_FIELDS = ("arena_version", "spec_hash")

#: Fields the producer declares.
DECLARED_FIELDS = (
    "env_kind",
    "lane",
    "mode",
    "reset_seed",
    "seed_semantics",
    "native_seeds",
    "dataset",
    "symbols",
    "max_weight",
    "allow_short",
    "env_kwargs",
    "episode_cap",
    "autoreset",
    "episode_index",
    "wrapper_stack",
    "reward_definition",
    "observation_form",
    "observation_timing",
    "decision_form",
    "action_label_convention",
)

#: Every key of a 1.1.0 ``episode_identity`` block.
IDENTITY_KEYS = frozenset(WRITER_FIELDS + DECLARED_FIELDS)

DATASET_KEYS = frozenset(
    {"source", "dataset_fnv1a64", "n_symbols", "n_bars", "window_start", "window_end"}
)

#: The closed value sets, as the wire names them.
ENUMS: Mapping[str, frozenset] = {
    "env_kind": frozenset({"gym_scalar", "gym_vector_lane"}),
    "mode": frozenset({"train", "eval"}),
    "seed_semantics": frozenset(
        {"gym_seedsequence_split", "vector_literal", "vector_construction_fixed"}
    ),
    "autoreset.mode": frozenset({"none", "next_step", "same_step", "disabled"}),
    "autoreset.scenarios": frozenset({"none", "replay", "fresh_v1"}),
    "reward_definition": frozenset({"engine_bar_return", "wrapped"}),
    "observation_form": frozenset({"gym_dict", "wire_observation"}),
    "observation_timing": frozenset({"pre_action", "post_action"}),
    "decision_form": frozenset({"wire_decision", "target_weight_vector"}),
    "action_label_convention": frozenset(
        {"sign_of_target", "relative_to_current", "undeclared"}
    ),
}

_SPEC_HASH = re.compile(r"[0-9a-f]{16}")


class IdentityDefect(str, Enum):
    """Why an ``episode_identity`` block was refused. The value is the stable name."""

    NOT_AN_OBJECT = "not_an_object"
    MISSING_KEY = "missing_key"
    UNKNOWN_KEY = "unknown_key"
    WRONG_TYPE = "wrong_type"
    UNKNOWN_VARIANT = "unknown_variant"
    OUT_OF_RANGE = "out_of_range"
    INCONSISTENT = "inconsistent"
    WRITER_FIELD_CONFLICT = "writer_field_conflict"


class EpisodeIdentityError(ValueError):
    """An ``episode_identity`` block is malformed. ``field`` is a dotted path."""

    def __init__(self, reason: IdentityDefect, field: str, detail: str) -> None:
        super().__init__(f"episode_identity.{field}: {detail}" if field else detail)
        self.reason = reason
        self.field = field


def _fail(reason: IdentityDefect, field: str, detail: str) -> EpisodeIdentityError:
    return EpisodeIdentityError(reason, field, detail)


def _object(value: Any, field: str, keys: frozenset) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise _fail(IdentityDefect.NOT_AN_OBJECT, field, "must be an object")
    missing = sorted(keys - set(value))
    if missing:
        raise _fail(IdentityDefect.MISSING_KEY, field, f"missing keys {missing}")
    unknown = sorted(set(value) - keys)
    if unknown:
        raise _fail(IdentityDefect.UNKNOWN_KEY, field, f"unknown keys {unknown}")
    return value


def _count(value: Any, field: str, *, nullable: bool = False) -> Optional[int]:
    if value is None and nullable:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        kind = "a non-negative integer or null" if nullable else "a non-negative integer"
        raise _fail(IdentityDefect.WRONG_TYPE, field, f"must be {kind}")
    if value < 0:
        raise _fail(IdentityDefect.OUT_OF_RANGE, field, "must be non-negative")
    return value


def _text(value: Any, field: str) -> str:
    if not isinstance(value, str) or value == "":
        raise _fail(IdentityDefect.WRONG_TYPE, field, "must be a non-empty string")
    return value


def _variant(value: Any, field: str) -> str:
    text = _text(value, field)
    if text not in ENUMS[field]:
        raise _fail(
            IdentityDefect.UNKNOWN_VARIANT,
            field,
            f"{text!r} is not one of {sorted(ENUMS[field])}",
        )
    return text


def _texts(value: Any, field: str) -> list:
    if not isinstance(value, list):
        raise _fail(IdentityDefect.WRONG_TYPE, field, "must be an array of strings")
    for index, item in enumerate(value):
        _text(item, f"{field}[{index}]")
    return value


def validate_episode_identity(block: Any) -> dict:
    """Check a complete 1.1.0 ``episode_identity`` block and return a plain copy.

    Raises :class:`EpisodeIdentityError` naming the first defect. The consistency
    rules cover the declared environment kind, lane, cap and autoreset. They also
    require no wrappers for ``engine_bar_return``, distinct symbols matching
    ``dataset.n_symbols`` and a window inside the dataset. The returned copy owns
    the nested data so later changes to the declaration cannot change the identity.
    """

    o = _object(block, "", IDENTITY_KEYS)
    _text(o["arena_version"], "arena_version")
    if not isinstance(o["spec_hash"], str) or not _SPEC_HASH.fullmatch(o["spec_hash"]):
        raise _fail(
            IdentityDefect.WRONG_TYPE, "spec_hash", "must be 16 lowercase hex digits"
        )
    env_kind = _variant(o["env_kind"], "env_kind")
    lane = _count(o["lane"], "lane", nullable=True)
    _variant(o["mode"], "mode")
    _count(o["reset_seed"], "reset_seed")
    seed_semantics = _variant(o["seed_semantics"], "seed_semantics")
    seeds = _object(o["native_seeds"], "native_seeds", frozenset({"scenario", "execution"}))
    _count(seeds["scenario"], "native_seeds.scenario")
    _count(seeds["execution"], "native_seeds.execution")
    dataset = _object(o["dataset"], "dataset", DATASET_KEYS)
    _text(dataset["source"], "dataset.source")
    _text(dataset["dataset_fnv1a64"], "dataset.dataset_fnv1a64")
    n_symbols = _count(dataset["n_symbols"], "dataset.n_symbols")
    n_bars = _count(dataset["n_bars"], "dataset.n_bars")
    start = _count(dataset["window_start"], "dataset.window_start")
    end = _count(dataset["window_end"], "dataset.window_end")
    symbols = _texts(o["symbols"], "symbols")
    weight = o["max_weight"]
    if isinstance(weight, bool) or not isinstance(weight, (int, float)):
        raise _fail(IdentityDefect.WRONG_TYPE, "max_weight", "must be a number")
    if not 0 < weight <= 1:
        raise _fail(IdentityDefect.OUT_OF_RANGE, "max_weight", "must lie in (0, 1]")
    if not isinstance(o["allow_short"], bool):
        raise _fail(IdentityDefect.WRONG_TYPE, "allow_short", "must be a boolean")
    env_kwargs = o["env_kwargs"]
    if not isinstance(env_kwargs, Mapping):
        raise _fail(IdentityDefect.WRONG_TYPE, "env_kwargs", "must be an object")
    cap = _count(o["episode_cap"], "episode_cap", nullable=True)
    reset = _object(o["autoreset"], "autoreset", frozenset({"mode", "scenarios"}))
    reset_mode = _variant(reset["mode"], "autoreset.mode")
    reset_scenarios = _variant(reset["scenarios"], "autoreset.scenarios")
    _count(o["episode_index"], "episode_index")
    wrappers = _texts(o["wrapper_stack"], "wrapper_stack")
    reward_definition = _variant(o["reward_definition"], "reward_definition")
    for name in (
        "observation_form",
        "observation_timing",
        "decision_form",
        "action_label_convention",
    ):
        _variant(o[name], name)

    def inconsistent(field: str, detail: str) -> EpisodeIdentityError:
        return _fail(IdentityDefect.INCONSISTENT, field, detail)

    if env_kind == "gym_scalar":
        if lane is not None:
            raise inconsistent("lane", "a scalar env has no lane")
        if cap is not None:
            raise inconsistent("episode_cap", "a scalar env records no episode cap")
        if reset_mode != "none" or reset_scenarios != "none":
            raise inconsistent("autoreset", "a scalar env does not autoreset")
        if seed_semantics != "gym_seedsequence_split":
            raise inconsistent("seed_semantics", "a scalar env splits its reset seed")
    else:
        if lane is None:
            raise inconsistent("lane", "a vector lane names its lane")
        if seed_semantics == "gym_seedsequence_split":
            raise inconsistent("seed_semantics", "a vector lane does not split its seed")
        if reset_mode == "none" or reset_scenarios == "none":
            raise inconsistent("autoreset", "a vector lane declares its autoreset")
        if cap == 0:
            raise inconsistent("episode_cap", "an episode cap is positive")
    if reward_definition == "engine_bar_return" and wrappers:
        raise inconsistent("wrapper_stack", "an unwrapped reward has no wrappers")
    if len(symbols) != n_symbols or len(set(symbols)) != len(symbols):
        raise inconsistent("symbols", "must list dataset.n_symbols distinct symbols")
    if not (start < end <= n_bars):
        raise inconsistent("dataset", "window must satisfy start < end <= n_bars")
    return {
        **o,
        "native_seeds": dict(seeds),
        "dataset": dict(dataset),
        "symbols": list(symbols),
        "env_kwargs": deepcopy(dict(env_kwargs)),
        "autoreset": dict(reset),
        "wrapper_stack": list(wrappers),
    }


def complete_episode_identity(
    declared: Mapping[str, Any], *, arena_version: str, spec_hash: str
) -> dict:
    """Add the writer fields to a producer's declaration and validate the result.

    ``declared`` may repeat ``arena_version`` or ``spec_hash`` only with the
    installed values; a different value is refused, because a writer that relabelled
    its own release would make the field a declaration again.
    """

    if not isinstance(declared, Mapping):
        raise _fail(IdentityDefect.NOT_AN_OBJECT, "", "episode_identity must be an object")
    block = dict(declared)
    for name, installed in (("arena_version", arena_version), ("spec_hash", spec_hash)):
        if name in block and block[name] != installed:
            raise _fail(
                IdentityDefect.WRITER_FIELD_CONFLICT,
                name,
                f"declared {block[name]!r} but the installed package is {installed!r}",
            )
        block[name] = installed
    return validate_episode_identity(block)


__all__ = [
    "DECLARED_FIELDS",
    "ENUMS",
    "EpisodeIdentityError",
    "IDENTITY_KEYS",
    "IdentityDefect",
    "WRITER_FIELDS",
    "complete_episode_identity",
    "validate_episode_identity",
]
