"""Tournament selection rules.

``sharpe`` (default) ranks candidates by raw in-sample Sharpe — the original
behavior. ``dsr`` ranks by deflated Sharpe (Bailey & Lopez de Prado 2014),
using the variance across the whole family of trials as the
multiple-testing correction: a config that only "wins" because many configs
were tried is penalized. Candidates may carry ``n_obs`` (bars), ``skew`` and
``kurt`` (of per-period strategy returns) for the deflation; without them the
rule degrades gracefully to raw Sharpe.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from src.gate.dsr import deflated_sharpe_ratio, expected_max_sharpe

PERIODS_PER_YEAR = 252.0


def _per_period_sharpe(result: Dict[str, Any]) -> Optional[float]:
    sharpe = result.get("sharpe")
    if sharpe is None:
        return None
    return float(sharpe) / (PERIODS_PER_YEAR ** 0.5)


def dsr_scores(results: List[Dict[str, Any]]) -> Dict[int, float]:
    """Deflated-Sharpe probability for each result, keyed by list index.

    Falls back to the raw per-period Sharpe when the family is too small to
    deflate (fewer than 2 trials) or a candidate lacks Sharpe.
    """
    srs = [_per_period_sharpe(r) for r in results]
    valid = [s for s in srs if s is not None]
    if len(valid) < 2:
        return {i: (s if s is not None else float("-inf")) for i, s in enumerate(srs)}
    sr0 = expected_max_sharpe(len(valid), float(np.var(valid, ddof=1)))
    out: Dict[int, float] = {}
    for i, (r, s) in enumerate(zip(results, srs)):
        if s is None:
            out[i] = float("-inf")
            continue
        n_obs = int(r.get("n_obs") or 0)
        if n_obs < 2:
            out[i] = s
            continue
        out[i] = deflated_sharpe_ratio(
            s, sr0, n_obs,
            skew=float(r.get("skew", 0.0) or 0.0),
            kurt=float(r.get("kurt", 3.0) or 3.0),
        )
    return out


def select_best(results: List[Dict[str, Any]], mode: str = "sharpe") -> Optional[Dict[str, Any]]:
    """Pick the winning result under the given selection rule."""
    if not results:
        return None
    if mode == "dsr":
        scores = dsr_scores(results)
        return results[max(scores, key=scores.get)]
    if mode == "sharpe":
        return max(results, key=lambda r: float(r.get("sharpe", 0.0) or 0.0))
    raise ValueError(f"unknown selection mode: {mode!r}")
