"""Export a recorded SharpeArena rollout trace to a `Minari <https://minari.farama.org>`_
offline-RL dataset.

Minari (Farama) is the offline-RL trajectory dataset standard. This module converts the
versioned JSONL rollout trace produced by :mod:`sharpearena.trace`
(:class:`~sharpearena.trace.RolloutTraceWriter`) into a :class:`minari.MinariDataset`
**without spawning a live env**: it assembles one ``EpisodeBuffer`` per episode by direct
field assignment and calls :func:`minari.create_dataset_from_buffers`.

The field map is::

    trace ``decision``     -> Minari ``actions``
    trace ``observation``  -> Minari ``observations``   (n+1 convention, see below)
    trace ``reward``       -> Minari ``rewards``
    (synthesized)          -> Minari ``terminations`` / ``truncations``
    trace ``info`` (subset)-> Minari ``infos``          (scalar fields only)

**The n+1 vs n convention.** Minari stores ``T+1`` observations against ``T`` actions: a
reset observation plus one observation after each of the ``T`` steps. The SharpeArena trace
records the ``T`` *point-in-time* observations the agent actually saw (one per decision); it
does not capture the post-final observation. We therefore emit the ``T`` recorded
observations as ``observations[0..T-1]`` and synthesize the terminal ``observations[T]`` by
repeating the last recorded observation (override with ``terminal_observation=``). The
invariant ``len(observations) == len(actions) + 1`` always holds.

**Termination is run-level.** The trace records a single rollout outcome, not a per-step
terminated/truncated flag. We synthesize: every non-final step is ``terminated=False,
truncated=False``; the final step is ``terminated=True`` iff the run truly terminated (the
gym env's bankruptcy/absorbing state, inferred from ``info['nav'] <= 0`` or an explicit
``terminated=`` override), else ``truncated=True`` (it merely ran out of bars). Every episode
thus ends on exactly one of the two flags, as Minari requires.

**Leak-safety** carries over from :mod:`sharpearena.trace`: a raw dataset/env handle in any
record is rejected (it would carry the full, future-inclusive series), and only a whitelist
of scalar ``info`` fields is serialized — never a full series.

``minari`` is an OPTIONAL dependency (install the ``minari`` extra). This module imports
cleanly without it; :func:`to_minari` raises a clear error if called when it is missing.
``minari.create_dataset_from_buffers`` is the only entry used, so the heavy ``jax`` dependency
of ``EpisodeBuffer.add_step_data`` is avoided by assembling buffers by direct field
assignment.

Verified against ``minari`` 0.5.3: ``EpisodeBuffer(id, seed, observations, actions, rewards,
terminations, truncations, infos)``; ``create_dataset_from_buffers(dataset_id, buffer,
env=None, observation_space=, action_space=, ...)``; per-step ``StepData = {observation,
action, reward, terminated, truncated, info}``.
"""

from __future__ import annotations

import math
import re
from numbers import Integral, Real
from typing import Any, Optional, Sequence, Union

import numpy as np

from ._seed_bands import EVAL_SEED_BASE
from .trace import _is_leaky, load_trace, trace_to_returns

try:  # pragma: no cover - exercised only when minari is installed
    import minari  # noqa: F401
    from minari import create_dataset_from_buffers
    from minari.data_collector.episode_buffer import EpisodeBuffer

    _HAS_MINARI = True
except Exception:  # noqa: BLE001 - any import failure means "not available"
    minari = None  # type: ignore[assignment]
    create_dataset_from_buffers = None  # type: ignore[assignment]
    EpisodeBuffer = None  # type: ignore[assignment,misc]
    _HAS_MINARI = False


# Scalar `info` fields safe to serialize into Minari `infos`. Anything not on this list and
# not a bare scalar is dropped, so a full (future-inclusive) series can never leak through.
_DEFAULT_INFO_FIELDS = ("scenario_seed", "nav", "reward", "invalid", "step")

_SCALAR_TYPES = (bool, int, float, str)


def _require_minari() -> None:
    if not _HAS_MINARI:
        raise RuntimeError(
            "minari is not installed. Install the 'minari' extra "
            "(pip install 'sharpearena[minari]') to export rollout traces to an offline-RL "
            "dataset; the rest of the sharpearena package works without it."
        )


# ---------------------------------------------------------------------------
# Trace ingestion
# ---------------------------------------------------------------------------


def _resolve_trace(trace: Any) -> tuple[list[dict], dict]:
    """Normalize the ``trace`` argument into ``(step_records, meta)``.

    Accepts a JSONL path (``str``/``os.PathLike``), an in-memory ``(records, meta)`` tuple,
    or a bare list of step records (``meta`` defaults to ``{}``).
    """
    if isinstance(trace, (str, bytes)) or hasattr(trace, "__fspath__"):
        return load_trace(str(trace))
    if isinstance(trace, tuple) and len(trace) == 2:
        records, meta = trace
        return list(records), dict(meta or {})
    if isinstance(trace, Sequence):
        return list(trace), {}
    raise TypeError(
        "trace must be a JSONL path, an in-memory (records, meta) tuple, or a list of "
        f"step records; got {type(trace).__name__!r}"
    )


def _step_records(records: Sequence[dict]) -> list[dict]:
    """Drop the run ``meta`` record and any non-step rows, preserving recorded order."""
    return [r for r in records if isinstance(r, dict) and r.get("kind") != "meta"]


def _split_episodes(records: Sequence[dict]) -> list[list[dict]]:
    """Partition step records into episodes.

    A new episode starts when the per-step ``step`` counter resets to 0 (a fresh rollout) or
    when the ``info['scenario_seed']`` changes. A trace from a single rollout yields one
    episode; a concatenated multi-rollout trace yields several.
    """
    episodes: list[list[dict]] = []
    current: list[dict] = []
    cur_seed: Any = object()  # sentinel that compares unequal to any real seed
    for rec in records:
        step = rec.get("step")
        seed = (rec.get("info") or {}).get("scenario_seed")
        boundary = bool(current) and ((step == 0) or (seed != cur_seed))
        if boundary:
            episodes.append(current)
            current = []
        current.append(rec)
        cur_seed = seed
    if current:
        episodes.append(current)
    return episodes


def _scenario_seed(rec: dict, *, required: bool = False) -> Optional[int]:
    """Read a seed without truncating floats or treating booleans as identities."""
    raw = (rec.get("info") or {}).get("scenario_seed")
    if raw is None and not required:
        return None
    if isinstance(raw, bool) or not isinstance(raw, Integral) or not 0 <= raw < 2**64:
        raise ValueError("scenario_seed must be a recorded unsigned 64-bit integer")
    return int(raw)


def _episode_terminated(ep: Sequence[dict], override: Optional[bool]) -> bool:
    if override is not None:
        if not isinstance(override, bool):
            raise ValueError("terminated override must be a boolean")
        return override
    raw = (ep[-1].get("info") or {}).get("nav")
    if isinstance(raw, bool) or not isinstance(raw, Real) or not math.isfinite(raw):
        raise ValueError(
            "terminal classification requires a recorded finite numeric nav"
        )
    return raw <= 0.0


# ---------------------------------------------------------------------------
# Field mapping
# ---------------------------------------------------------------------------


def _reject_leaky_record(rec: dict) -> None:
    """Refuse to export a record carrying a raw dataset/env handle (full-series leak)."""
    for field in ("observation", "decision"):
        value = rec.get(field)
        if _is_leaky(value):
            raise TypeError(
                f"refusing to export {field}={type(value).__name__!r}: a raw dataset/env "
                "handle would leak future bars into the dataset."
            )


def _coerce_action(decision: Any, action_space: Any, action_fn: Any) -> np.ndarray:
    """Map a recorded ``decision`` onto an action array matching ``action_space``."""
    raw = action_fn(decision) if action_fn is not None else decision
    try:
        arr = np.asarray(raw, dtype=action_space.dtype)
    except (TypeError, ValueError) as exc:
        raise TypeError(
            f"cannot map decision {decision!r} to an action of dtype "
            f"{action_space.dtype}; pass action_fn= to convert raw decisions "
            "(e.g. a label) into a target-weight vector."
        ) from exc
    if action_space.shape is not None and arr.shape != tuple(action_space.shape):
        raise ValueError(
            f"mapped action shape {arr.shape} != action_space.shape "
            f"{tuple(action_space.shape)}; pass action_fn= to reshape."
        )
    return arr


def _assemble_observations(samples: Sequence[Any], space: Any) -> Any:
    """Stack per-step observation ``samples`` into Minari's tree-of-lists structure.

    For a ``Dict`` observation space the result is a dict whose leaves are per-key lists; for
    a ``Box`` (or any leaf space) it is a flat list of coerced arrays. Mirrors the structure
    ``EpisodeBuffer.add_step_data`` builds, but without importing jax.
    """
    spaces_dict = getattr(space, "spaces", None)
    if isinstance(spaces_dict, dict):
        return {
            key: _assemble_observations([s[key] for s in samples], sub)
            for key, sub in spaces_dict.items()
        }
    dtype = getattr(space, "dtype", None)
    if dtype is not None:
        return [np.asarray(s, dtype=dtype) for s in samples]
    return list(samples)


def _whitelisted_infos(
    records: Sequence[dict], info_fields: Sequence[str]
) -> Optional[dict]:
    """Per-step ``infos`` as a dict of per-field lists, keeping only scalar whitelisted keys.

    A field is emitted only if it is a bare scalar (bool/int/float/str) in every step where it
    appears; missing values read as ``None``. Lists/dicts (a potential full-series leak) are
    dropped. Returns ``None`` when nothing survives so the buffer's ``infos`` stays empty.
    """
    allow = set(info_fields)
    out: dict[str, list] = {}
    for field in info_fields:
        column: list = []
        seen = False
        for rec in records:
            value = (rec.get("info") or {}).get(field)
            if isinstance(value, _SCALAR_TYPES):
                seen = True
                column.append(value)
            else:
                column.append(None)
        if seen and field in allow:
            out[field] = column
    return out or None


def _flatten_scores(scores: Any, prefix: str = "sharpebench") -> dict:
    """Flatten the (possibly nested) SharpeBench score dict to ``prefix_path -> scalar``.

    HDF5 / JSON attribute stores keep flat scalars; nested dicts are joined with ``_`` and
    non-scalar leaves are coerced to ``float`` when possible, else dropped.
    """
    flat: dict[str, Any] = {}

    def _walk(node: Any, path: str) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                _walk(v, f"{path}_{k}" if path else str(k))
            return
        if isinstance(node, bool):
            flat[path] = node
        elif isinstance(node, (int, float)):
            flat[path] = node
        elif isinstance(node, str):
            flat[path] = node
        else:
            try:
                flat[path] = float(node)
            except (TypeError, ValueError):
                pass

    _walk(scores or {}, prefix)
    return flat


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def to_minari(
    trace: Union[str, "os.PathLike[str]", tuple, Sequence[dict]],  # noqa: F821
    dataset_id: str,
    *,
    observation_space: Any,
    action_space: Any,
    terminated: Optional[bool] = None,
    terminal_observation: Any = None,
    action_fn: Any = None,
    info_fields: Sequence[str] = _DEFAULT_INFO_FIELDS,
    env: Any = None,
    **kwargs: Any,
):
    """Convert a recorded SharpeArena rollout ``trace`` into a :class:`minari.MinariDataset`.

    Parameters
    ----------
    trace:
        A JSONL trace path, an in-memory ``(records, meta)`` tuple (e.g. from
        :func:`sharpearena.trace.load_trace`), or a bare list of step records.
    dataset_id:
        Minari dataset id of the form ``namespace/name-vN``.
    observation_space, action_space:
        Gymnasium spaces describing the trajectories — required so Minari can build the
        dataset WITHOUT a live env. Use ``SharpeArenaEnv(...).observation_space`` /
        ``.action_space``.
    terminated:
        Override the run-level outcome. ``None`` (default) infers it per episode from the
        final step's required finite numeric ``info['nav']`` (``<= 0`` means terminated,
        else truncated). Missing or non-finite NAV is an error, not an assumed solvent
        outcome. An explicit boolean override permits traces without NAV.
    terminal_observation:
        The synthesized ``observations[T]`` (post-final). ``None`` repeats the last recorded
        observation.
    action_fn:
        Optional ``decision -> action`` callable for traces whose ``decision`` is not already
        an action-shaped vector (e.g. a textual label).
    info_fields:
        Whitelist of scalar ``info`` keys to carry into per-step ``infos``.
    env:
        Optional environment id / spec recorded on the dataset so
        :meth:`minari.MinariDataset.recover_environment` can re-instantiate it. Leave as
        ``None`` to build the dataset purely from buffers (no live env); pass a registered id
        such as ``"SharpeArena/<Tier>-v1"`` once the gymnasium ids are registered to make
        ``recover_environment()`` work out of the box.
    **kwargs:
        Forwarded to :func:`minari.create_dataset_from_buffers` (e.g. ``author``,
        ``description``, ``code_permalink``, ``data_format``).

    Returns
    -------
    minari.MinariDataset
        The created dataset. The flattened SharpeBench scores from the run ``meta`` are
        written to dataset-level metadata (and per-episode metadata) as flat scalars.
        Metadata write failures raise ``RuntimeError``; a partially created dataset may
        remain in Minari's store and is not reported as a successful export. Missing seed
        identity is allowed for a standalone export, but supplied seeds must be exact
        unsigned 64-bit integers. Train/test export requires identities on every step.
        A step with no numeric ``reward`` raises
        :class:`~sharpearena.trace.RewardUnavailableError` instead of exporting ``0.0``.
    """
    _require_minari()

    records, meta = _resolve_trace(trace)
    steps = _step_records(records)
    if not steps:
        raise ValueError("trace contains no step records to export")

    score_attrs = _flatten_scores(meta.get("scores"))

    buffers = []
    for ep_id, ep in enumerate(_split_episodes(steps)):
        for rec in ep:
            _reject_leaky_record(rec)

        actions = [
            _coerce_action(r.get("decision"), action_space, action_fn) for r in ep
        ]
        # Refuses a step with no numeric reward (RewardUnavailableError); a gap is
        # never exported as a zero reward.
        rewards = trace_to_returns(ep)

        obs_samples = [r.get("observation") for r in ep]
        term = _episode_terminated(ep, terminated)
        terminations = [False] * len(ep)
        truncations = [False] * len(ep)
        terminations[-1] = bool(term)
        truncations[-1] = not bool(term)

        terminal = (
            terminal_observation
            if terminal_observation is not None
            else obs_samples[-1]
        )
        observations = _assemble_observations(
            [*obs_samples, terminal], observation_space
        )

        seeds = [_scenario_seed(rec) for rec in ep]
        seed = seeds[-1]

        buffers.append(
            EpisodeBuffer(
                id=ep_id,
                seed=seed,
                observations=observations,
                actions=actions,
                rewards=rewards,
                terminations=terminations,
                truncations=truncations,
                infos=_whitelisted_infos(ep, info_fields),
            )
        )

    dataset = create_dataset_from_buffers(
        dataset_id,
        buffer=buffers,
        env=env,
        observation_space=observation_space,
        action_space=action_space,
        **kwargs,
    )

    # Carry SharpeBench scores into dataset- and episode-level metadata as flat scalars.
    if score_attrs:
        try:
            dataset.storage.update_metadata({"sharpebench_scores": score_attrs})
            for ep_id in range(len(buffers)):
                dataset.storage.update_episode_metadata(
                    [score_attrs], episode_indices=[ep_id]
                )
        except Exception as exc:
            raise RuntimeError(
                f"Minari dataset {dataset_id!r} was created but score metadata could not be written"
            ) from exc

    return dataset


# ---------------------------------------------------------------------------
# Disjoint-seed-interval train/test split
# ---------------------------------------------------------------------------

_VERSION_RE = re.compile(r"^(?P<stem>.+)-v(?P<ver>\d+)$")


def _split_dataset_id(base_dataset_id: str, split: str) -> str:
    """Derive the ``split`` dataset id from ``base_dataset_id``.

    Minari ids must end in the version (``-vN``), so the split label is inserted *before*
    the version when present (``ns/name-v0`` → ``ns/name-train-v0``); otherwise it is
    appended (``ns/name`` → ``ns/name-train``).
    """
    match = _VERSION_RE.match(base_dataset_id)
    if match:
        return f"{match.group('stem')}-{split}-v{match.group('ver')}"
    return f"{base_dataset_id}-{split}"


def _trace_scenario_seeds(records: Sequence[dict]) -> set:
    """Distinct ``info['scenario_seed']`` values across a trace's step records."""
    seeds: set = set()
    for rec in _step_records(records):
        seeds.add(_scenario_seed(rec, required=True))
    if not seeds:
        raise ValueError("split trace contains no step records with scenario seeds")
    return seeds


def seed_band_metadata(
    split: str,
    seed_start: Optional[int],
    n: Optional[int],
    *,
    seed_end: Optional[int] = None,
    eval_seed_base: int = EVAL_SEED_BASE,
) -> dict:
    """Flat-scalar provenance for a disjoint-seed-interval split (HDF5-attr safe).

    Stamps the split side, the observed seed band, and a note that the train/test boundary
    is a **disjoint seed interval** (leak-safe across ``EVAL_SEED_BASE``), not a random
    episode shuffle (``minari.split_dataset``).
    """
    attrs: dict[str, Any] = {
        "split": split,
        "split_method": "disjoint_seed_interval",
        "split_note": (
            "train/test split by disjoint seed interval, not random episode shuffle "
            "(minari.split_dataset); leak-safe across the EVAL_SEED_BASE boundary"
        ),
        "eval_seed_base": int(eval_seed_base),
    }
    if seed_start is not None:
        attrs["seed_band_start"] = int(seed_start)
    if seed_end is not None:
        attrs["seed_band_end"] = int(seed_end)
    if n is not None:
        attrs["seed_band_n"] = int(n)
    return attrs


def _stamp_split(dataset: Any, split: str, seeds: set) -> None:
    seed_start = min(seeds) if seeds else None
    seed_end = max(seeds) if seeds else None
    attrs = seed_band_metadata(split, seed_start, len(seeds) or None, seed_end=seed_end)
    try:
        dataset.storage.update_metadata(attrs)
    except Exception as exc:
        raise RuntimeError(
            f"Minari {split!r} dataset was created but seed-band provenance could not be written"
        ) from exc


def to_minari_train_test(
    train_trace: Union[str, "os.PathLike[str]", tuple, Sequence[dict]],  # noqa: F821
    test_trace: Union[str, "os.PathLike[str]", tuple, Sequence[dict]],  # noqa: F821
    base_dataset_id: str,
    *,
    observation_space: Any,
    action_space: Any,
    **kwargs: Any,
) -> tuple:
    """Export a ``train`` and a ``test`` Minari dataset over validated disjoint seed bands.

    The split label is inserted before the version so the ids stay valid Minari ids
    (``ns/name-v0`` → ``ns/name-train-v0`` / ``ns/name-test-v0``; see
    :func:`_split_dataset_id`).

    Minari ships :func:`minari.split_dataset` (random episode shuffle) and
    :func:`minari.combine_datasets`, but a random split would tear SharpeArena's leak-safe
    seed-interval boundary: a train scenario could land in the test set. Instead this emits
    two datasets whose episodes come from disjoint seed intervals (train below
    :data:`~sharpearena.dataset.EVAL_SEED_BASE`, test at/above it) and stamps each dataset's
    metadata with the seed-band provenance.

    Every step must carry an exact unsigned 64-bit scenario seed. Train seeds must be
    below ``EVAL_SEED_BASE`` and test seeds at/above it; distinct but misplaced seeds are
    rejected before either dataset is created. Public seed separation does not establish
    secrecy or absence of prior exposure to evaluation data.

    The two traces are checked to share no scenario seed; each side is built via
    :func:`to_minari` (so SharpeBench scores, leak rejection, and the n+1 convention all
    carry over). ``**kwargs`` are forwarded to both :func:`to_minari` calls.

    Returns
    -------
    tuple[minari.MinariDataset, minari.MinariDataset]
        ``(train_dataset, test_dataset)``.
    """
    _require_minari()

    train_records, train_meta = _resolve_trace(train_trace)
    test_records, test_meta = _resolve_trace(test_trace)

    train_seeds = _trace_scenario_seeds(train_records)
    test_seeds = _trace_scenario_seeds(test_records)
    if train_seeds and test_seeds and not train_seeds.isdisjoint(test_seeds):
        raise ValueError(
            "train and test traces share scenario seeds "
            f"{sorted(train_seeds & test_seeds)}; the split must be over disjoint seed "
            "bands (train below EVAL_SEED_BASE, test at/above it), not overlapping — that "
            "is the whole point of a seed-interval split over minari.split_dataset."
        )

    if any(seed >= EVAL_SEED_BASE for seed in train_seeds):
        raise ValueError("train scenario seeds must be below EVAL_SEED_BASE")
    if any(seed < EVAL_SEED_BASE for seed in test_seeds):
        raise ValueError("test scenario seeds must be at/above EVAL_SEED_BASE")
    # Validate both outcomes before creating either persistent dataset.
    for records in (train_records, test_records):
        for episode in _split_episodes(_step_records(records)):
            _episode_terminated(episode, kwargs.get("terminated"))

    train_dataset = to_minari(
        (train_records, train_meta),
        _split_dataset_id(base_dataset_id, "train"),
        observation_space=observation_space,
        action_space=action_space,
        **kwargs,
    )
    test_dataset = to_minari(
        (test_records, test_meta),
        _split_dataset_id(base_dataset_id, "test"),
        observation_space=observation_space,
        action_space=action_space,
        **kwargs,
    )

    _stamp_split(train_dataset, "train", train_seeds)
    _stamp_split(test_dataset, "test", test_seeds)
    return train_dataset, test_dataset


__all__ = ["to_minari", "to_minari_train_test", "seed_band_metadata"]
