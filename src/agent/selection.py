"""Tournament selection rules.

``sharpe`` (default) ranks candidates by raw in-sample Sharpe, the original
behavior. ``dsr`` ranks by deflated Sharpe (Bailey & Lopez de Prado 2014),
using the variance across the whole family of trials as the
multiple-testing correction: a config that only "wins" because many configs
were tried is penalized.

Per-candidate ``n_obs``, ``skew`` and ``kurt`` come from the result dict if
present, otherwise they are derived from its ``equity_curve``. The rule is
all-or-nothing: if any candidate in the pool lacks them, every candidate is
ranked by raw Sharpe, so probabilities and Sharpe ratios are never mixed.

The deflation hurdle uses ``family``, the full set of trials seen so far
(all iterations), when given, not just the current batch.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.gate.dsr import deflated_sharpe_ratio, expected_max_sharpe

PERIODS_PER_YEAR = 252.0
MODES = ("sharpe", "dsr")


def _finite(x: Any) -> Optional[float]:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _per_period_sharpe(result: Dict[str, Any]) -> Optional[float]:
    s = _finite(result.get("sharpe"))
    return None if s is None else s / (PERIODS_PER_YEAR ** 0.5)


def _moments(result: Dict[str, Any]) -> Optional[Tuple[int, float, float]]:
    """(n_obs, skew, kurtosis) for a result, or None if unavailable."""
    n_obs = result.get("n_obs")
    skew, kurt = _finite(result.get("skew")), _finite(result.get("kurt"))
    if n_obs is not None and skew is not None and kurt is not None:
        return int(n_obs), skew, kurt
    eq = result.get("equity_curve")
    if eq is None:
        return None
    try:
        r = eq.pct_change().dropna()
        r = r[np.isfinite(r)]
    except Exception:
        return None
    if len(r) < 3:
        return None
    s, k = _finite(r.skew()), _finite(r.kurt())  # pandas kurt() is excess
    if s is None or k is None:
        return None
    return len(r), s, k + 3.0


def dsr_scores(
    results: List[Dict[str, Any]],
    family: Optional[List[Dict[str, Any]]] = None,
) -> Optional[Dict[int, float]]:
    """Deflated-Sharpe probability per result index, or None when DSR cannot
    be applied consistently (family < 2 finite trials, or any candidate
    lacks Sharpe or return moments)."""
    fam = [s for s in (_per_period_sharpe(r) for r in (family or results)) if s is not None]
    if len(fam) < 2:
        return None
    sr0 = expected_max_sharpe(len(fam), float(np.var(fam, ddof=1)))
    out: Dict[int, float] = {}
    for i, r in enumerate(results):
        s, m = _per_period_sharpe(r), _moments(r)
        if s is None or m is None:
            return None
        n_obs, skew, kurt = m
        out[i] = deflated_sharpe_ratio(s, sr0, n_obs, skew=skew, kurt=kurt)
    return out


def select_best(
    results: List[Dict[str, Any]],
    mode: str = "sharpe",
    family: Optional[List[Dict[str, Any]]] = None,
) -> Optional[Dict[str, Any]]:
    """Pick the winning result under the given selection rule."""
    if mode not in MODES:
        raise ValueError(f"unknown selection mode: {mode!r}")
    if not results:
        return None

    def raw(r: Dict[str, Any]) -> float:
        v = _finite(r.get("sharpe"))
        return float("-inf") if v is None else v

    if mode == "dsr":
        scores = dsr_scores(results, family)
        if scores is not None:
            # ties on DSR fall back to raw Sharpe, then list order
            best = max(range(len(results)), key=lambda i: (scores[i], raw(results[i])))
            return results[best]
    return max(results, key=raw)
