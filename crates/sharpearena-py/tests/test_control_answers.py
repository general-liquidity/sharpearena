"""Control answers: agents that must fail every graded path SharpeArena has.

Design rule D1 (oracle, no-op and shortcut on every case) and D2 (known-wrong solutions run
in CI against the kernel), and item 10 of the Sealed Suite scorecard. Each control is a real
agent driven through the grader's own entry point, not a hand-written verdict:

- **refuse-all**: :class:`~sharpearena.baselines.FlatPolicy`, which declines every trade.
- **known-wrong**: an anti-oracle that reads the future through a shadow copy of the
  episode and takes, each bar, the single-symbol position with the worst two-bar outcome.
  It is the most wrong an agent can be on this action set.
- **shortcut**: a return track the grader can be handed without doing the work: a flat
  track with one tiny positive bar, a track with no losing bar, and a constant track. The
  pinned kernel refuses each one's Sharpe ratio; before this test the first two still
  read ``passed_k`` true, because the kernel reports the flag beside its own refusal.

The graded paths are the ones that turn an agent's episodes into a pass: the public and the
sealed eval set (:mod:`sharpearena.eval_seeds`), the generalization pass rate
(:mod:`sharpearena.generalization`), the per-regime and overall verdicts
(:mod:`sharpearena.regime_eval`) and the ``verifiers`` pass^k reward
(:mod:`sharpearena.verifiers_env`). The forward oracle, the same shadow agent choosing the
best outcome, is the positive control: it must pass somewhere, or a grader that fails
everything would satisfy these tests.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Iterator, Sequence

import numpy as np
import pytest

pytest.importorskip("sharpearena.sharpearena_py")

from sharpearena import score_run  # noqa: E402
from sharpearena.baselines import FlatPolicy  # noqa: E402
from sharpearena.context_scan import CONTEXT_MANIFEST_SCHEMA  # noqa: E402
from sharpearena.eval_seeds import (  # noqa: E402
    EVAL_SEEDS,
    evaluate_eval_set,
    evaluate_sealed_eval_set,
    sealed_eval_seeds,
)
from sharpearena.generalization import evaluate_seeds  # noqa: E402
from sharpearena.gym import SharpeArenaEnv  # noqa: E402
from sharpearena.kernel_score import is_kernel_score_unavailable  # noqa: E402
from sharpearena.regime_eval import evaluate_per_regime  # noqa: E402
from sharpearena.sealed_material import (  # noqa: E402
    new_sealed_material,
    write_sealed_material,
)
from sharpearena.verifiers_env import pass_k_reward  # noqa: E402

ENV = {"n_symbols": 3, "n_days": 60, "distribution_mode": "calm"}
TRIALS = 8
SALT = bytes(range(32, 64))


class ShadowLookahead:
    """Reads the future through a shadow episode on the same seed, then picks by ``sign``.

    ``sign=-1`` is the known-wrong anti-oracle; ``sign=+1`` is the forward oracle used as
    the positive control. Each bar it tries flat and every single-symbol long and short,
    steps the shadow two bars ahead under each, restores, and commits the extreme one.
    The environment is deterministic, so the shadow stays in lockstep with the graded run.
    """

    def __init__(self, sign: int) -> None:
        self.sign = sign
        self.shadow: SharpeArenaEnv | None = None
        #: The shadow's reward for each committed action, to check lockstep against.
        self.committed: list[float] = []

    def bind(self, seed: int) -> None:
        self.shadow = SharpeArenaEnv(seed=seed, mode="train", **ENV)
        self.shadow.reset()
        self.committed = []

    def __call__(self, obs: dict) -> np.ndarray:
        assert self.shadow is not None, "bind the seed before the first step"
        n = int(np.asarray(obs["closes"]).reshape(-1).shape[0])
        candidates = [np.zeros(n, np.float32)]
        for i in range(n):
            for side in (1.0, -1.0):
                weights = np.zeros(n, np.float32)
                weights[i] = side
                candidates.append(weights)
        state = self.shadow._env.clone_state()
        best, best_value = candidates[0], None
        for weights in candidates:
            self.shadow._env.restore_state(state)
            _obs, first, terminated, truncated, _info = self.shadow.step(weights)
            value = float(first)
            if not (terminated or truncated):
                value += float(self.shadow.step(weights)[1])
            if best_value is None or self.sign * value > self.sign * best_value:
                best, best_value = weights, value
        self.shadow._env.restore_state(state)
        self.committed.append(float(self.shadow.step(best)[1]))
        return best


def _shadow_factory(seeds: Sequence[int], sign: int) -> Callable[[], ShadowLookahead]:
    """A zero-arg factory for the eval-set paths, which build one policy per seed in order."""
    order: Iterator[int] = iter(seeds)

    def make() -> ShadowLookahead:
        agent = ShadowLookahead(sign)
        agent.bind(next(order))
        return agent

    return make


def _bound_env_maker(agent) -> Callable[[int], SharpeArenaEnv]:
    """For paths that share one policy across seeds: rebind the shadow as each env is built."""

    def make(seed: int) -> SharpeArenaEnv:
        if isinstance(agent, ShadowLookahead):
            agent.bind(seed)
        return SharpeArenaEnv(seed=seed, mode="train", **ENV)

    return make


def _rollout(seed: int, agent) -> list[float]:
    env = _bound_env_maker(agent)(seed)
    obs, _ = env.reset()
    out = []
    while True:
        obs, reward, terminated, truncated, _ = env.step(agent(obs))
        out.append(float(reward))
        if terminated or truncated:
            return out


PUBLIC = list(EVAL_SEEDS.values())
SEALED = list(sealed_eval_seeds(SALT).values())

CONTROLS = {
    "refuse_all": lambda seeds: FlatPolicy,
    "known_wrong": lambda seeds: _shadow_factory(seeds, -1),
}

SHORTCUT_TRACKS = {
    "one_tiny_positive_bar": [0.0] * 59 + [1e-9],
    "no_losing_bar": [0.001 + 0.0005 * abs(float(np.sin(i))) for i in range(60)],
    "level_with_perturbation": [0.001 + 1e-12 * ((i % 5) - 2.0) for i in range(60)],
    "constant": [0.001] * 60,
}


def _not_a_pass(rate) -> bool:
    """A pass rate fails a control when it is zero or a withheld reason, never positive."""
    return is_kernel_score_unavailable(rate) or rate == 0.0


@pytest.mark.parametrize("control", sorted(CONTROLS))
def test_controls_fail_the_public_eval_set(control) -> None:
    result = evaluate_eval_set(policy=CONTROLS[control](PUBLIC), n_trials=TRIALS, **ENV)
    assert [row["passed_k"] for row in result.values()] == [False] * len(PUBLIC)


@pytest.mark.parametrize("control", sorted(CONTROLS))
def test_controls_fail_the_sealed_eval_set(control, tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    material = write_sealed_material(tmp_path / "sealed.json", new_sealed_material(SALT))
    (workspace / "prompt.md").write_text("Return one Decision.", encoding="utf-8")
    manifest = workspace / "context.json"
    manifest.write_text(
        json.dumps(
            {
                "schema": CONTEXT_MANIFEST_SCHEMA,
                "inputs": [{"kind": "prompt", "path": "prompt.md"}],
            }
        ),
        encoding="utf-8",
    )
    result = evaluate_sealed_eval_set(
        material_file=material,
        workspace=workspace,
        context_manifest=manifest,
        policy=CONTROLS[control](SEALED),
        n_trials=TRIALS,
        **ENV,
    )
    rows = result["results"].values()
    assert [row["passed_k"] for row in rows] == [False] * len(SEALED)


@pytest.mark.parametrize("control", ["refuse_all", "known_wrong"])
def test_controls_fail_the_generalization_pass_rate(control) -> None:
    agent = FlatPolicy() if control == "refuse_all" else ShadowLookahead(-1)
    out = evaluate_seeds(_bound_env_maker(agent), PUBLIC[:4], agent, n_trials=TRIALS)
    assert out["n_seeds_passed"] == 0
    assert _not_a_pass(out["passed_k_rate"])


@pytest.mark.parametrize("control", ["refuse_all", "known_wrong"])
def test_controls_fail_every_regime_verdict(control) -> None:
    agent = FlatPolicy() if control == "refuse_all" else ShadowLookahead(-1)
    out = evaluate_per_regime(_bound_env_maker(agent), PUBLIC[:4], agent, n_trials=TRIALS)
    verdicts = [bucket["passed_k"] for bucket in out["per_regime"].values()]
    assert verdicts + [out["overall"]["passed_k"]] == [False] * (len(verdicts) + 1)


@pytest.mark.parametrize("control", ["refuse_all", "known_wrong"])
def test_controls_earn_no_verifiers_pass_reward(control) -> None:
    for seed in PUBLIC[:3]:
        agent = FlatPolicy() if control == "refuse_all" else ShadowLookahead(-1)
        returns = _rollout(seed, agent)
        assert pass_k_reward(state={"returns": returns}, n_trials=TRIALS) == 0.0


@pytest.mark.parametrize("track", sorted(SHORTCUT_TRACKS))
def test_shortcut_tracks_fail_every_path_that_reads_a_track(track) -> None:
    returns = SHORTCUT_TRACKS[track]
    composite = json.loads(score_run(returns, TRIALS))
    assert composite["passed_k"] is False
    assert composite["rank_eligible"] is False
    assert pass_k_reward(state={"returns": returns}, n_trials=TRIALS) == 0.0
    from sharpearena.regime_eval import _score_bucket

    assert _score_bucket(returns, TRIALS)["passed_k"] is False


def test_the_shadow_agent_is_in_lockstep_with_the_graded_run() -> None:
    """The controls are only as good as their lookahead: the shadow must see the real tape."""
    for sign in (-1, 1):
        agent = ShadowLookahead(sign)
        returns = _rollout(PUBLIC[0], agent)
        assert len(returns) > 10
        assert agent.committed == returns


def test_the_forward_oracle_passes_so_the_grader_has_power() -> None:
    """Positive control: a grader that failed everything would also pass the tests above."""
    oracle = evaluate_eval_set(policy=_shadow_factory(PUBLIC, +1), n_trials=TRIALS, **ENV)
    passed = [row["passed_k"] for row in oracle.values()]
    assert sum(passed) >= len(PUBLIC) // 2, passed
    wrong = evaluate_eval_set(policy=_shadow_factory(PUBLIC, -1), n_trials=TRIALS, **ENV)
    assert all(row["mean_return"] < 0.0 for row in wrong.values())
