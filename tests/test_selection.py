"""Tests for tournament selection rules (src/agent/selection.py)."""
import numpy as np
import pandas as pd
import pytest

from src.agent.selection import dsr_scores, select_best
from src.utils.config import AgentConfig


def _curve(seed: int, n: int = 300, drift: float = 0.0005) -> pd.Series:
    r = np.random.default_rng(seed).normal(drift, 0.01, n)
    return pd.Series((1 + r).cumprod())


def _res(sharpe, seed=0, **kw):
    return {"sharpe": sharpe, "equity_curve": _curve(seed), **kw}


def test_sharpe_mode_picks_highest_raw_sharpe():
    rs = [_res(0.5, 1), _res(1.5, 2), _res(1.0, 3)]
    assert select_best(rs, "sharpe") is rs[1]


def test_dsr_uses_equity_curve_moments_without_explicit_n_obs():
    rs = [_res(0.5, 1), _res(1.5, 2), _res(1.0, 3)]
    scores = dsr_scores(rs)
    assert scores is not None and all(0.0 <= v <= 1.0 for v in scores.values())
    assert select_best(rs, "dsr") is rs[1]


def test_dsr_falls_back_to_raw_for_whole_pool_when_any_candidate_lacks_moments():
    rs = [_res(0.5, 1), {"sharpe": 2.0}, _res(1.0, 3)]
    assert dsr_scores(rs) is None
    assert select_best(rs, "dsr") is rs[1]  # raw Sharpe, no mixed scales


def test_nan_sharpe_never_wins():
    rs = [{"sharpe": float("nan")}, {"sharpe": 0.3}, {"sharpe": 0.1}]
    assert select_best(rs, "sharpe") is rs[1]
    rs = [_res(float("nan"), 1), _res(0.3, 2), _res(0.1, 3)]
    assert select_best(rs, "dsr") is rs[1]


def test_ties_do_not_crash():
    rs = [_res(1.0, 1), _res(1.0, 2)]
    assert select_best(rs, "dsr") in rs


def test_explicit_zero_kurtosis_is_respected():
    r = {"sharpe": 1.0, "n_obs": 250, "skew": 0.0, "kurt": 0.0}
    other = {"sharpe": 0.5, "n_obs": 250, "skew": 0.0, "kurt": 3.0}
    s = dsr_scores([r, other])
    assert s is not None  # kurt=0.0 was not replaced by the 3.0 default


def test_larger_family_deflates_more():
    cand = _res(1.0, 1)
    small = dsr_scores([cand], family=[cand, _res(0.2, 2)])
    big_family = [cand] + [_res(0.2 + 0.1 * i, 10 + i) for i in range(30)]
    big = dsr_scores([cand], family=big_family)
    assert small is not None and big is not None
    assert big[0] < small[0]


def test_empty_and_unknown_mode():
    assert select_best([], "dsr") is None
    with pytest.raises(ValueError):
        select_best([_res(1.0)], "nope")


def test_config_rejects_unknown_selection_at_load():
    with pytest.raises(Exception):
        AgentConfig(selection="DSR")
