"""Point-in-time market view for generated strategies (#48 M4)."""
from __future__ import annotations

import pandas as pd

from src.features.lookback_guard import WarmupEnforcer


class PointInTimeView:
    """OHLCV visible only through ``as_of``; enforces warmup before ``eval_start``."""

    def __init__(
        self,
        df: pd.DataFrame,
        *,
        as_of: pd.Timestamp,
        eval_start: pd.Timestamp | None = None,
        min_warmup_periods: int = 252,
    ):
        as_of = pd.Timestamp(as_of)
        self.as_of = as_of
        self.eval_start = pd.Timestamp(eval_start) if eval_start is not None else None
        self._frame = df.loc[:as_of].copy()
        self._enforcer = WarmupEnforcer(min_warmup_periods=min_warmup_periods)

    @property
    def frame(self) -> pd.DataFrame:
        return self._frame

    def check_warmup(self, *, min_window: int) -> None:
        if self.eval_start is None:
            return
        self._enforcer.check(self._frame, self.eval_start, min_window=int(min_window))
