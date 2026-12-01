"""Versioned, leak-free rollout-trace recording for :class:`~sharpearena.gym.SharpeArenaEnv`.

A :class:`RolloutTraceWriter` records a run as an append-only JSONL of per-step records
plus a single run ``meta`` record carrying the config, scenario seeds, and the **real**
SharpeBench :func:`score_run` scores over the collected returns. The artifact is the
production-trace→eval substrate: :func:`load_trace` + :func:`trace_to_returns` feed a
RECORDED trace back into the SharpeBench process-checks / ``pass^k`` kernel offline, with
no live env spawn.

Leak-safety is the load-bearing invariant. A point-in-time backtest is only valid if the
trace contains the observation the agent actually saw at bar ``t`` and the decision it made
— never the future bars or the full underlying series. The writer therefore records only
caller-supplied per-step records and **rejects** a raw dataset / env handle (anything that
exposes a ``reset``/``step`` market surface or is a known dataset type); a leaked series
would let an offline re-scorer peek ahead and silently inflate the score.

:func:`load_trace` stays permissive about lines: a malformed or blank line is skipped so a
half-written trace can still be inspected. Rewards are not defaulted. :func:`trace_rewards`
returns a :class:`MissingReward` where a step has no usable reward, and
:func:`trace_to_returns` refuses such a trace with :class:`RewardUnavailableError` rather
than reading the gap as ``0.0``, which would score a bar that was never observed as flat.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping, Optional, Sequence, Union

import numpy as np

from .kernel_score import kernel_score_or_unavailable

# PUBLIC contract — bump on any breaking change to the record/meta shape.
SCHEMA_VERSION = "sharpearena.trace/1.0.0"

#: The opt-in schema whose meta record carries a native, validated ``episode_identity``
#: block (:mod:`sharpearena.trace_identity`). The writer emits it only when given an
#: ``episode_identity``; otherwise it writes :data:`SCHEMA_VERSION`, unchanged.
SCHEMA_VERSION_1_1 = "sharpearena.trace/1.1.0"

#: Every trace schema this package reads.
SUPPORTED_SCHEMA_VERSIONS = (SCHEMA_VERSION, SCHEMA_VERSION_1_1)

#: Meta keys a 1.1.0 trace's ``meta_extra`` may not set: the writer owns them.
_WRITER_OWNED_1_1 = frozenset({"kind", "schema_version", "episode_identity"})

_STEP = "step"
_META = "meta"

# Type names that must never be serialized into a trace: a raw dataset / env handle
# carries the full (incl. future) series. Matched by class name so we don't import the
# native binding here.
_LEAKY_TYPE_NAMES = frozenset({"TradingEnv", "Dataset", "SharpeArenaEnv"})


def _is_leaky(value: Any) -> bool:
    """True if ``value`` is a raw dataset / env handle rather than a point-in-time record."""
    if type(value).__name__ in _LEAKY_TYPE_NAMES:
        return True
    return callable(getattr(value, "reset", None)) and callable(getattr(value, "step", None))


def _reject_leaky(name: str, value: Any) -> None:
    if _is_leaky(value):
        raise TypeError(
            f"refusing to record {name}={type(value).__name__!r}: a raw dataset/env handle "
            "would leak future bars into the trace; pass the point-in-time "
            f"{name} the agent actually saw, not the underlying series."
        )


def _jsonify(x: Any) -> Any:
    """Recursively coerce numpy arrays/scalars to JSON-native types; pass everything else."""
    if isinstance(x, dict):
        return {str(k): _jsonify(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonify(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    return x


def _composite(returns: Sequence[float], n_trials: int) -> dict:
    """The real SharpeBench ``CompositeScore`` for a return series, ``{}`` for < 2 bars.

    Imported lazily so this module is importable (and ``py_compile``-able) without the
    native binding built.
    """
    rets = [float(r) for r in returns]
    if len(rets) < 2:
        return {}
    from .sharpearena_py import score_run

    return json.loads(score_run(rets, int(n_trials)))


class RolloutTraceWriter:
    """Append-only JSONL writer for one rollout.

    Per-step records are ``{"kind": "step", "step": int, "observation": ..., "decision":
    ..., "reward": float, "info": dict}``; the run is closed by a single ``{"kind": "meta",
    ...}`` record holding config, ``schema_version``, scenario seeds, and the SharpeBench
    scores over the collected returns. ``path=None`` keeps the trace in memory only.

    Passing ``episode_identity`` opts the trace into :data:`SCHEMA_VERSION_1_1`. The
    block is the producer's declaration of the fields in
    :data:`sharpearena.trace_identity.DECLARED_FIELDS`; the writer adds
    ``arena_version`` and ``spec_hash`` from the installed package and validates the
    whole block at construction, so a malformed identity is refused before any step
    is recorded.
    """

    def __init__(
        self,
        path: Optional[str] = None,
        *,
        config: Optional[dict] = None,
        n_trials: int = 0,
        episode_identity: Optional[Mapping[str, Any]] = None,
    ) -> None:
        self._identity: Optional[dict] = None
        if episode_identity is not None:
            from . import __version__
            from ._spec_hash import EXPECTED_SPEC_HASH
            from .trace_identity import complete_episode_identity

            self._identity = complete_episode_identity(
                episode_identity,
                arena_version=__version__,
                spec_hash=EXPECTED_SPEC_HASH,
            )
        self.path = path
        self._config = dict(config or {})
        self._n_trials = int(n_trials)
        self._records: list[dict] = []
        self._seeds: set[int] = set()
        # newline="\n": text mode on Windows would otherwise translate every "\n"
        # into "\r\n", so the same run wrote different bytes per platform.
        self._fh = (
            open(path, "w", encoding="utf-8", newline="\n")
            if path is not None
            else None
        )

    # -- recording ---------------------------------------------------------

    def record_step(
        self,
        *,
        step: int,
        observation: Any,
        decision: Any,
        reward: float,
        info: Optional[dict] = None,
    ) -> dict:
        """Append one point-in-time step. Rejects a raw dataset/env as observation/decision."""
        _reject_leaky("observation", observation)
        _reject_leaky("decision", decision)
        info = info or {}
        seed = info.get("scenario_seed")
        if seed is not None:
            try:
                self._seeds.add(int(seed))
            except (TypeError, ValueError):
                pass
        record = {
            "kind": _STEP,
            "step": int(step),
            "observation": _jsonify(observation),
            "decision": _jsonify(decision),
            "reward": float(reward),
            "info": _jsonify(info),
        }
        self._records.append(record)
        self._write(record)
        return record

    def returns(self) -> list[float]:
        """The realized per-bar return series collected so far."""
        return trace_to_returns(self._records)

    def finalize(self, meta_extra: Optional[dict] = None) -> dict:
        """Write and return the run ``meta`` record (config + seeds + SharpeBench scores).

        ``scores`` is the kernel's full composite; ``deflated_sharpe`` beside it is the
        ranked number read through the kernel's typed unavailability (the
        ``unavailable_scoring_kernel_error: ...`` reason when withheld), or ``None``
        when fewer than two bars were recorded and nothing was scored.
        """
        if self._identity is not None and meta_extra:
            owned = sorted(_WRITER_OWNED_1_1 & set(meta_extra))
            if owned:
                raise ValueError(
                    f"meta_extra may not set {owned} in a {SCHEMA_VERSION_1_1} trace; "
                    "the writer owns them"
                )
        returns = self.returns()
        scores = _composite(returns, self._n_trials)
        meta = {
            "kind": _META,
            "schema_version": SCHEMA_VERSION if self._identity is None else SCHEMA_VERSION_1_1,
            "config": self._config,
            "n_trials": self._n_trials,
            "n_steps": len(self._records),
            "scenario_seeds": sorted(self._seeds),
            "scores": scores,
            "deflated_sharpe": kernel_score_or_unavailable(scores) if scores else None,
        }
        if self._identity is not None:
            meta["episode_identity"] = self._identity
        if meta_extra:
            meta.update(meta_extra)
        self._write(meta)
        if self._fh is not None:
            self._fh.flush()
        return meta

    # -- file plumbing -----------------------------------------------------

    def _write(self, record: dict) -> None:
        if self._fh is None:
            return
        self._fh.write(json.dumps(record, separators=(",", ":")) + "\n")

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    def __enter__(self) -> "RolloutTraceWriter":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def load_trace(path: str) -> tuple[list[dict], dict]:
    """Read a JSONL trace into ``(step_records, meta)``. Malformed/blank lines are skipped."""
    records: list[dict] = []
    meta: dict = {}
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(obj, dict):
                continue
            if obj.get("kind") == _META:
                meta = obj
            else:
                records.append(obj)
    return records, meta


class RewardMissingReason(str, Enum):
    """Why a step record has no usable reward. The value is the stable machine name."""

    #: The record has no ``reward`` key, or its value is ``null``.
    ABSENT = "absent"
    #: The value is not a JSON number: a string, a boolean, an array or an object.
    NOT_A_NUMBER = "not_a_number"


@dataclass(frozen=True)
class MissingReward:
    """The reward slot of a step record that carries no usable reward.

    ``position`` is the record's 0-based index among the step records passed in;
    ``step`` is the record's own ``step`` field, or ``None`` when it has none.
    """

    position: int
    step: Any
    reason: RewardMissingReason


class RewardUnavailableError(ValueError):
    """A return series was requested from step records that lack a reward.

    ``missing`` lists every gap, in record order, so a caller can report all of
    them at once or decide explicitly what to put in their place.
    """

    def __init__(self, missing: Sequence[MissingReward]) -> None:
        self.missing = tuple(missing)
        shown = ", ".join(
            f"record {gap.position} (step {gap.step!r}): {gap.reason.value}"
            for gap in self.missing[:5]
        )
        more = f" and {len(self.missing) - 5} more" if len(self.missing) > 5 else ""
        super().__init__(
            f"{len(self.missing)} step record(s) have no usable reward: {shown}{more}; "
            "a missing reward is not a zero return"
        )


def _is_number(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return False
    return isinstance(value, (int, float, np.integer, np.floating))


def trace_rewards(records: Sequence[dict]) -> list[Union[float, MissingReward]]:
    """The per-step rewards in recorded order, with each gap kept as a :class:`MissingReward`.

    Meta records and non-dict entries are skipped. A number is returned as ``float``,
    including a non-finite one; the scorer and the promotion checks own that refusal.
    Nothing is substituted for a gap.
    """
    out: list[Union[float, MissingReward]] = []
    position = 0
    for rec in records:
        if not isinstance(rec, dict) or rec.get("kind") == _META:
            continue
        value = rec.get("reward")
        if value is None:
            out.append(MissingReward(position, rec.get("step"), RewardMissingReason.ABSENT))
        elif _is_number(value):
            out.append(float(value))
        else:
            out.append(
                MissingReward(position, rec.get("step"), RewardMissingReason.NOT_A_NUMBER)
            )
        position += 1
    return out


def trace_to_returns(records: Sequence[dict]) -> list[float]:
    """Reconstruct the realized per-bar return series from step records (in recorded order).

    Raises :class:`RewardUnavailableError` when any step record lacks a numeric reward.
    Up to 0.32.0 such a record contributed ``0.0``. A caller that needs the old series
    must now choose the fill itself, from :func:`trace_rewards`::

        [r if isinstance(r, float) else 0.0 for r in trace_rewards(records)]
    """
    rewards = trace_rewards(records)
    missing = [r for r in rewards if isinstance(r, MissingReward)]
    if missing:
        raise RewardUnavailableError(missing)
    return [r for r in rewards if isinstance(r, float)]


__all__ = [
    "SCHEMA_VERSION",
    "SCHEMA_VERSION_1_1",
    "SUPPORTED_SCHEMA_VERSIONS",
    "MissingReward",
    "RewardMissingReason",
    "RewardUnavailableError",
    "RolloutTraceWriter",
    "load_trace",
    "trace_rewards",
    "trace_to_returns",
]
