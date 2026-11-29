"""Synthetic lookahead patterns must fail Peek preflight (#48 M4)."""
import pandas as pd
import pytest

from src.backtest.peek import peek_preflight
from src.exceptions import FutureDataLeakageError
from tests.helpers import make_ohlcv


class _CheatTomorrowReturn:
    def generate_signal(self, df: pd.DataFrame, params: dict) -> pd.Series:
        ret = df["Close"].pct_change().shift(-1).fillna(0)
        return (ret > 0).astype(int)


def test_peek_rejects_shift_minus_one_cheat():
    df = make_ohlcv(n=600, seed=3)
    eval_start = df.index[260]

    class Strat:
        generate_signal = _CheatTomorrowReturn().generate_signal

    from src.strategies.strategy_registry import STRATEGY_REGISTRY
    name = "_peek_test_cheat"
    STRATEGY_REGISTRY[name] = Strat()
    try:
        with pytest.raises(FutureDataLeakageError):
            peek_preflight({"SPY": df}, ["SPY"], name, {}, eval_start, n_cuts=3)
    finally:
        del STRATEGY_REGISTRY[name]
