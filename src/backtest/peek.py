"""Peek preflight: mandatory lookahead check before graded backtests (#48 M4)."""
from __future__ import annotations

import pandas as pd

from src.backtest.runner import assert_equity_invariant_to_future_truncation


def peek_preflight(
    ohlcv_data,
    assets,
    strategy_name: str,
    params: dict,
    eval_start: pd.Timestamp,
    *,
    n_cuts: int = 5,
    peek_preflight: bool = True,
) -> None:
    """Run cut-date perturbation; raises on apparent future-data use."""
    assert_equity_invariant_to_future_truncation(
        ohlcv_data,
        assets,
        strategy_name,
        params,
        eval_start,
        n_cuts=n_cuts,
        peek_preflight=peek_preflight,
    )
