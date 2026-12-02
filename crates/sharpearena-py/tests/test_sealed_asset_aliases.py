"""A deterministic asset-name paraphrase check on the installed grader."""

from datetime import date, timedelta

import numpy as np
import pytest

pytest.importorskip("sharpearena.sharpearena_py")

from sharpearena import score_run  # noqa: E402
from sharpearena.eval_seeds import _rollout_returns  # noqa: E402
from sharpearena.gym import SharpeArenaEnv  # noqa: E402


def _tape(first_symbol: str, second_symbol: str) -> str:
    rows = ["date,symbol,close"]
    for step in range(60):
        day = date(2026, 1, 1) + timedelta(days=step)
        first = 125 + step + (-1) ** step * 2
        second = 52 + step // 4
        rows.extend((f"{day},{first_symbol},{first}", f"{day},{second_symbol},{second}"))
    return "\n".join(rows) + "\n"


def _highest_close(symbols: list[str], obs: dict) -> np.ndarray:
    weights = np.zeros(len(symbols), dtype=np.float32)
    weights[int(np.argmax(obs["closes"]))] = 0.5
    return weights


def _recognize_original_label(symbols: list[str], obs: dict) -> np.ndarray:
    return np.array([0.5 if symbol == "AAA" else 0.0 for symbol in symbols], dtype=np.float32)


def _run(symbols, policy):
    env = SharpeArenaEnv(csv_text=_tape(*symbols), seed=12)
    try:
        assert set(env.symbols) == set(symbols)
        order = env.symbols
        return _rollout_returns(env, lambda obs: policy(order, obs), 60)
    finally:
        env.close()


def test_aliases_preserve_numeric_policy_and_expose_a_name_only_control() -> None:
    original = ("AAA", "BBB")
    renamed = ("ZZQ", "AAQ")
    expected = _run(original, _highest_close)
    paraphrased = _run(renamed, _highest_close)

    assert len(expected) >= 50
    assert min(expected) < 0 < max(expected)
    assert paraphrased == expected
    assert score_run(paraphrased, 2) == score_run(expected, 2)

    # This control takes the same position on the original tape. Losing the
    # symbol name therefore changes real actions and outcomes, not just text.
    assert _run(original, _recognize_original_label) == expected
    assert not any(_run(renamed, _recognize_original_label))
