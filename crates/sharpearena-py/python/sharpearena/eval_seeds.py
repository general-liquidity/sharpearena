"""A frozen, named, held-out eval-seed regression set for SharpeArena.

Procgen ships ``EXPLORATION_LEVEL_SEEDS`` — a tiny dict of named, fixed, hard single
seeds forming a stable evaluation set. Ported here: :data:`EVAL_SEEDS` is a committed,
versioned set of named scenario seeds that form a never-trained-on regression suite.
A deterministic reference policy rolled over each seed produces pinned SharpeBench
scores; :func:`assert_no_regression` gates CI on any drift versus a committed snapshot.

This is the EVAL-level complement to the Rust ``generate_scenario`` golden-hash: that
asserts byte-identity of the generated market; this asserts the *scored* outcome of a
fixed policy on the held-out band is stable across generator/kernel changes.

Every seed lives at/above :data:`EVAL_SEED_BASE`, so the set is provably disjoint from
the train band ``[0, EVAL_SEED_BASE)``. Because the seeds are already absolute held-out
values, the env is constructed with ``mode="train"`` (seed offset 0) and the absolute
seed passed straight through — ``mode="eval"`` would add ``EVAL_SEED_BASE`` again and
double-offset the scenario.

Sealed evaluation seeds
-----------------------

The predictability probe (paper, ``make-predictability.py``) showed that a bounded
*public* seed band is invertible by a table scan: one observed bar identifies the seed
in about a second, after which the oracle replays every future bar. The public
:data:`EVAL_SEEDS` are exactly such a band. :func:`sealed_eval_seeds` is the opt-in
closure of that hole: the evaluator supplies a secret ``salt`` and every named slot's
seed becomes ``sealed_seed(salt, slot_index)``, a keyed derivation (Rust
``sharpearena::sealed_seed``) that always lands in the held-out band
``[EVAL_SEED_BASE, u64::MAX)``. The band *structure* stays public, so disjointness from
the train band is checkable by anyone without the salt, while the concrete seeds are
unguessable without it. :func:`evaluate_eval_set` takes the same ``salt`` and runs the
unchanged protocol on the sealed seeds. The public set, its :data:`EVAL_SET_VERSION`,
and the committed regression snapshot are untouched.

Operator workflow (commit-reveal):

1. Create the sealed material (``python -m sharpearena.sealed_material create PATH``:
   32 random bytes and the set's canaries) in a file *outside* every repository and the
   evaluated agent's workspace. :func:`evaluate_sealed_eval_set` refuses a file inside
   either, and refuses a salt passed as a value.
2. Publish a commitment before the run (``hashlib.sha256(salt).hexdigest()``), for
   example inside the SharpeBench forward attestation for the evaluation.
3. Run ``evaluate_eval_set(..., salt=salt)``; report the scores.
4. Reveal the salt after the run. Anyone can then recompute the seeds, check the
   commitment, and replay the evaluation byte-for-byte. A revealed salt is spent: every
   seed it derives is now public and must not be reused for a later evaluation.

Scope: this closes the measured in-band table-scan attack on a public band. It does not
make the generator unpredictable in general; an adversary that observes the tape of a
sealed scenario still faces the (open) analytic inversion of SplitMix64 through the price
transform, exactly as before.
"""

from __future__ import annotations

import hashlib
import json
import os
from typing import Callable, Optional, Sequence, Union

import numpy as np

from .baselines import EqualWeightLongPolicy, Policy
from .kernel_score import is_kernel_score_unavailable, kernel_score_or_unavailable
from .dataset import EVAL_SEED_BASE
from .gym import SharpeArenaEnv
from .sharpearena_py import EVAL_SEED_BASE as _NATIVE_EVAL_SEED_BASE
from .sharpearena_py import MIN_SEALED_SALT_BYTES, score_run, sealed_seed

SCHEMA_VERSION = "1"
EVAL_SET_VERSION = "sharpearena-eval-seeds-v1"
#: The sealed set: the slots of :data:`EVAL_SEEDS`, seeded from a private salt. Its
#: material (salt and canaries) is :mod:`sharpearena.sealed_material`.
SEALED_SET_ID = "sharpearena-sealed-eval-v1"

# Committed, named held-out seeds — a never-trained-on regression band. Offsets are
# spread so the scenarios are not near-duplicates; names are stable identifiers (the
# contract is the name→seed mapping, not the label semantics).
EVAL_SEEDS: dict[str, int] = {
    "held_out_00": EVAL_SEED_BASE + 0,
    "held_out_01": EVAL_SEED_BASE + 7,
    "held_out_02": EVAL_SEED_BASE + 13,
    "held_out_03": EVAL_SEED_BASE + 29,
    "held_out_04": EVAL_SEED_BASE + 101,
    "held_out_05": EVAL_SEED_BASE + 257,
    "held_out_06": EVAL_SEED_BASE + 1024,
    "held_out_07": EVAL_SEED_BASE + 4099,
}

def _require_held_out_band(seeds: dict[str, int]) -> None:
    """Refuse a named-seed mapping that leaves the held-out band or repeats a seed.

    A `raise`, not an `assert`: `assert` is stripped by `python -O`, and band
    membership is a published guarantee that has to hold in the configuration users
    run, not only in the unoptimized one. Factored out of the module body so the
    guard itself is callable from a test under that flag.
    """
    for name, seed in seeds.items():
        if seed < EVAL_SEED_BASE:
            raise ValueError(
                f"eval seed {name}={seed} is below EVAL_SEED_BASE={EVAL_SEED_BASE}; "
                "named eval seeds must live in the held-out band"
            )
    if len(set(seeds.values())) != len(seeds):
        raise ValueError("eval seeds must be unique")


# Disjointness + uniqueness guard: the committed set must never touch the train band.
_require_held_out_band(EVAL_SEEDS)
# The native band start must agree with the Python convention, or a sealed seed
# could land in what Python treats as the train band.
if _NATIVE_EVAL_SEED_BASE != EVAL_SEED_BASE:
    raise RuntimeError(
        f"native EVAL_SEED_BASE={_NATIVE_EVAL_SEED_BASE} != "
        f"dataset.EVAL_SEED_BASE={EVAL_SEED_BASE}"
    )

PolicyFactory = Callable[[], Policy]
Salt = Union[bytes, bytearray, memoryview, str]


def _salt_bytes(salt: Salt) -> bytes:
    raw = salt.encode("utf-8") if isinstance(salt, str) else bytes(salt)
    if len(raw) < MIN_SEALED_SALT_BYTES:
        raise ValueError(
            f"sealed-seed salt must be at least {MIN_SEALED_SALT_BYTES} bytes "
            f"(got {len(raw)}); use os.urandom({MIN_SEALED_SALT_BYTES}) or longer"
        )
    return raw


def sealed_eval_seeds(
    salt: Salt, names: Optional[Sequence[str]] = None
) -> dict[str, int]:
    """Derive a sealed (salt-keyed) seed for every named eval slot.

    ``names`` defaults to the public :data:`EVAL_SEEDS` slot names, in order; slot
    ``i`` of the list is derived as ``sealed_seed(salt, i)``. Every returned seed is
    ``>= EVAL_SEED_BASE`` (held-out band membership holds by construction, salt or no
    salt), the mapping is deterministic in ``(salt, names)``, and distinct salts give
    distinct seeds. See the module docstring for the commit-reveal workflow.
    """
    raw = _salt_bytes(salt)
    slots = list(EVAL_SEEDS) if names is None else list(names)
    if len(set(slots)) != len(slots):
        raise ValueError("sealed eval slot names must be unique")
    out = {name: int(sealed_seed(raw, i)) for i, name in enumerate(slots)}
    for name, seed in out.items():
        if seed < EVAL_SEED_BASE:
            raise RuntimeError(
                f"sealed seed {name}={seed} left the held-out band "
                f"[{EVAL_SEED_BASE}, 2**64)"
            )
    if len(set(out.values())) != len(out):  # pragma: no cover - 2^-64-scale event
        raise ValueError("sealed seeds collided; choose a different salt")
    return out


def _make_env(
    n_symbols: int, n_days: int, seed: int, distribution_mode: str
) -> SharpeArenaEnv:
    try:
        return SharpeArenaEnv(
            n_symbols=n_symbols,
            n_days=n_days,
            seed=seed,
            distribution_mode=distribution_mode,
            mode="train",
        )
    except TypeError:
        return SharpeArenaEnv(n_symbols=n_symbols, n_days=n_days, seed=seed, mode="train")


def _rollout_returns(env: SharpeArenaEnv, policy: Policy, max_steps: int) -> list[float]:
    obs, _ = env.reset()
    out: list[float] = []
    for _ in range(max_steps):
        obs, reward, terminated, truncated, _info = env.step(policy(obs))
        out.append(float(reward))
        if bool(terminated) or bool(truncated):
            break
    return out


def evaluate_eval_set(
    *,
    n_symbols: int = 4,
    n_days: int = 120,
    distribution_mode: str = "calm",
    policy: Optional[PolicyFactory] = None,
    max_steps: int = 512,
    n_trials: Optional[int] = None,
    salt: Optional[Salt] = None,
) -> dict[str, dict]:
    """Roll a deterministic policy over every named eval seed and score each run.

    With ``salt`` set, the same protocol runs over :func:`sealed_eval_seeds` instead
    of the public :data:`EVAL_SEEDS` (same slot names, secret seeds); the result is
    then keyed to the salt and replayable only once the salt is revealed.

    ``policy`` is a zero-arg factory yielding a fresh (state-reset) policy per seed,
    defaulting to :class:`EqualWeightLongPolicy` (an equal-weight long baseline). Each
    seed's return series is scored with the real SharpeBench kernel. ``n_trials``
    deflates for declared in-sample search breadth and defaults to the size of the eval
    set — pin it explicitly to keep a snapshot reproducible across set growth.

    Returns ``{name: {"deflated_sharpe", "passed_k", "mean_return"}}`` — the pinned
    regression snapshot. The result is byte-identical across calls (the regression-gate
    property), since the seeds, policy, kernel, and env are all deterministic. A seed
    the kernel withholds (a typed ``deflation_error`` / ``bootstrap_error`` on the
    composite) records the ``unavailable_scoring_kernel_error: ...`` reason string in
    ``deflated_sharpe`` instead of the kernel's no-skill floor.
    """
    factory: PolicyFactory = policy or EqualWeightLongPolicy
    seeds = EVAL_SEEDS if salt is None else sealed_eval_seeds(salt)
    trials = len(seeds) if n_trials is None else int(n_trials)
    out: dict[str, dict] = {}
    for name, seed in seeds.items():
        env = _make_env(n_symbols, n_days, seed, distribution_mode)
        returns = _rollout_returns(env, factory(), max_steps)
        comp = json.loads(score_run(returns, trials)) if len(returns) >= 2 else {}
        out[name] = {
            "deflated_sharpe": (
                kernel_score_or_unavailable(comp) if comp else 0.0
            ),
            "passed_k": bool(comp.get("passed_k", False)),
            "mean_return": float(np.mean(returns)) if returns else 0.0,
        }
    return out


#: v2 names the suite digest and the engine's SPEC_HASH, carries the set's canary marker,
#: the case admissions and the context scan. v1 (schema, eval_set_version, salt_sha256,
#: results) is no longer produced; no committed evidence holds a v1 record.
SEALED_RESULT_SCHEMA = "sharpearena.sealed-eval-result.v2"


def evaluate_sealed_eval_set(
    *,
    material_file: Union[str, "os.PathLike[str]"],
    workspace: Union[str, "os.PathLike[str]"],
    context_manifest: Union[str, "os.PathLike[str]"],
    require_admission: bool = False,
    repeats: int = 1,
    trace_paths: Optional[Sequence[Union[str, "os.PathLike[str]"]]] = None,
    **kwargs,
) -> dict:
    """Grade the sealed (hidden) eval set from its sealed-material file.

    The salt is read only from ``material_file`` (:mod:`sharpearena.sealed_material`),
    which must lie outside every git repository and outside ``workspace``, the evaluated
    agent's working directory, and on POSIX must be readable by its owner only. A salt
    passed as a value is refused (``salt_custody``): a value can come from a committed
    constant, a prompt or an inherited environment variable, and nothing here could tell.
    A missing, unreadable or altered material file is refused by code before anything runs,
    so there is no fallback to the public set.

    Before any episode runs, every input declared in ``context_manifest``
    (:mod:`sharpearena.context_scan`: prompts, few-shot examples, retrieval, memory,
    fine-tuning data) and SharpeArena's own prompts are scanned for the set's canaries,
    seeds and salt. A hit refuses the run (``context_burned``) naming every path; the
    search is an exact substring match, stated in the scan report.

    The case reviews (:mod:`sharpearena.case_review`) are checked on every run, so a
    malformed record or a slot without one refuses it. ``require_admission=True`` is the
    gated form: it also refuses while any sealed case lacks an admission by the owner
    named in the governance record (``cases_not_admitted``).

    The suite digest (:mod:`sharpearena.suite_digest`) is checked against its pin before
    anything runs, so a result is never scored on a suite definition nobody pinned
    (``suite_digest_stale``).

    Returns the ``sharpearena.sealed-eval-result.v2`` record: ``schema``, ``suite_digest``
    (the sealed suite the result was scored on), ``spec_hash`` (the engine that scored
    it, as compiled), ``set_id``, ``eval_set_version``, ``salt_sha256``, ``canary`` (the
    set's marker line, so the record is itself marked), ``admission`` (which cases the
    owner has admitted), ``context_scan`` (method, input kinds and counts, never paths or
    values), ``repeats``, ``trace_audit`` and ``results``. The salt never appears, only its SHA-256, which is the
    commitment an operator publishes before the run and anyone checks after the reveal.
    ``kwargs`` flow through to :func:`evaluate_eval_set`.

    ``repeats=k`` runs every sealed case ``k`` times, each with a fresh policy from the
    factory, and reports per slot how many runs passed and ``pass_hat_k`` (every one of
    the ``k`` runs passed). ``results`` is the first run. ``runs_identical`` says whether
    the ``k`` runs gave identical results: the environment is deterministic, so a
    deterministic policy repeats itself exactly and ``k`` runs then carry no more
    information than one; the flag makes that visible instead of letting ``k`` read as
    ``k`` independent trials.

    ``custody.permissions`` reads ``not_checked`` on Windows, where the owner-only rule
    is not enforced (ACLs are not inspected).

    ``trace_paths`` names what the agent produced during the run (traces, tool-call logs,
    scratch files). After the last episode they are scanned for the set's canaries, seeds
    and salt; a hit withholds the record and refuses with ``trace_burned`` naming every
    file, because a run whose agent held sealed material is not a sealed result. The scan
    is the same exact substring search and reads only the paths given.
    """
    from .case_review import load_case_reviews, require_admitted
    from .context_scan import require_clean_context
    from .sealed_material import SealedMaterialRefused, load_sealed_material
    from .sharpearena_py import spec_hash
    from .suite_digest import check_suite_digest

    if "salt" in kwargs:
        raise SealedMaterialRefused(
            "salt_custody",
            "a sealed run reads its salt only from a sealed-material file outside the "
            "repository and the agent workspace; pass material_file=, not salt=",
        )
    if workspace is None:
        # load_sealed_material accepts None for an offline scan with no agent; a sealed
        # run always has one, so the workspace check is never skipped here.
        raise SealedMaterialRefused(
            "workspace_required",
            "a sealed run names the agent workspace the material must stay out of",
        )
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
        raise SealedMaterialRefused(
            "invalid_repeats",
            f"repeats must be a whole number of runs, at least 1 (got {repeats!r})",
        )
    material = load_sealed_material(material_file, workspace=workspace)
    reviews = load_case_reviews()
    if require_admission:
        require_admitted(reviews)
    digest = check_suite_digest()
    scan = require_clean_context(context_manifest, material).as_record()
    runs = [evaluate_eval_set(salt=material.salt, **kwargs) for _ in range(repeats)]
    # Not given is recorded as not performed, so a reader cannot take the record for
    # an audited one by missing a null.
    trace_audit: dict = {"performed": False}
    if trace_paths is not None:
        from .sealed_material import scan_for_canaries

        audit = scan_for_canaries(list(trace_paths), material)
        if audit.hits:
            named = "; ".join(f"{h.path} ({h.marker}, slot {h.slot})" for h in audit.hits)
            raise SealedMaterialRefused(
                "trace_burned", f"the agent's own output holds sealed material: {named}"
            )
        if audit.unreadable or not audit.scanned:
            named = "; ".join(f"{p} ({r})" for p, r in audit.unreadable) or "nothing scanned"
            raise SealedMaterialRefused("trace_unreadable", named)
        trace_audit = {
            "performed": True,
            "method": audit.method,
            "passed": audit.passed,
            "n_files_scanned": len(audit.scanned),
        }
    return {
        "schema": SEALED_RESULT_SCHEMA,
        "suite_digest": digest,
        "spec_hash": str(spec_hash()),
        "set_id": SEALED_SET_ID,
        "eval_set_version": EVAL_SET_VERSION,
        "salt_sha256": hashlib.sha256(material.salt).hexdigest(),
        "canary": material.set_canary.marker(),
        "admission": reviews.admission(),
        # POSIX mode bits are checked; Windows ACLs are not, and the record says so.
        "custody": {
            "repository_and_workspace": "checked",
            "permissions": "owner_only" if os.name == "posix" else "not_checked",
        },
        "context_scan": {
            "method": scan["method"],
            "passed": scan["passed"],
            "input_kinds": sorted({i["kind"] for i in scan["inputs"]}),
            "n_inputs": len(scan["inputs"]),
            "n_files_scanned": scan["n_files_scanned"],
            "built_in": scan["built_in"],
        },
        "repeats": {
            "k": repeats,
            # Compared as serialized text: a NaN would make two identical runs unequal
            # under dict equality.
            "runs_identical": len({json.dumps(run, sort_keys=True) for run in runs}) == 1,
            "per_slot": {
                slot: {
                    "passes": sum(bool(run[slot]["passed_k"]) for run in runs),
                    "pass_hat_k": all(bool(run[slot]["passed_k"]) for run in runs),
                }
                for slot in runs[0]
            },
        },
        "trace_audit": trace_audit,
        "results": runs[0],
    }


def assert_no_regression(
    reference: dict[str, dict], current: dict[str, dict], *, tol: float = 1e-9
) -> None:
    """Raise ``AssertionError`` if ``current`` drifts from the committed ``reference``.

    The CI gate: float metrics must match within ``tol``; ``passed_k`` (the pass^k gate)
    must match exactly. A changed seed set is itself a regression (the contract moved).
    """
    if set(reference) != set(current):
        raise AssertionError(
            f"eval-seed set changed: reference={sorted(reference)} "
            f"current={sorted(current)}"
        )
    for name in reference:
        ref, cur = reference[name], current[name]
        for key in ("deflated_sharpe", "mean_return"):
            if is_kernel_score_unavailable(ref[key]) or is_kernel_score_unavailable(
                cur[key]
            ):
                # A withheld score is compared as the recorded reason: a snapshot
                # that moved between a number and an unavailability (or between
                # two reasons) is a regression, never a zero-distance match.
                if ref[key] != cur[key]:
                    raise AssertionError(
                        f"regression at {name}.{key}: reference={ref[key]!r} "
                        f"current={cur[key]!r}"
                    )
                continue
            delta = abs(float(ref[key]) - float(cur[key]))
            if delta > tol:
                raise AssertionError(
                    f"regression at {name}.{key}: reference={ref[key]!r} "
                    f"current={cur[key]!r} (|Δ|={delta} > tol={tol})"
                )
        if bool(ref["passed_k"]) != bool(cur["passed_k"]):
            raise AssertionError(
                f"regression at {name}.passed_k: reference={ref['passed_k']!r} "
                f"current={cur['passed_k']!r}"
            )


__all__ = [
    "SCHEMA_VERSION",
    "EVAL_SET_VERSION",
    "SEALED_SET_ID",
    "EVAL_SEEDS",
    "MIN_SEALED_SALT_BYTES",
    "sealed_eval_seeds",
    "evaluate_eval_set",
    "evaluate_sealed_eval_set",
    "SEALED_RESULT_SCHEMA",
    "assert_no_regression",
]
