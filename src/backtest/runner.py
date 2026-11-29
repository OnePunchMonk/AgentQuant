"""
Backtest Runner — Unified Engine with Warmup Enforcement & Parallel Execution
==============================================================================

run_backtest() supports all strategy types. Signals are pd.Series of {-1,0,1}.
Uses concurrent.futures for parallel multi-proposal backtests.
"""

import logging
import math
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.backtest.core import required_warmup_bars, strategy_returns
from src.backtest.metrics import PerformanceMetrics
from src.exceptions import (
    BacktestFailedError,
    FutureDataLeakageError,
    SignalGenerationError,
    StrategyNotFoundError,
)
from src.features.lookback_guard import WarmupEnforcer
from src.utils.config import config

logger = logging.getLogger(__name__)


def _get_close(df: pd.DataFrame) -> pd.Series:
    """Extract Close price series robustly."""
    if isinstance(df, pd.Series):
        return pd.to_numeric(df, errors="coerce").dropna()
    col_map = {str(c).lower(): c for c in df.columns}
    for cand in ("close", "adj close", "adjclose", "price"):
        if cand in col_map:
            return pd.to_numeric(df[col_map[cand]], errors="coerce").dropna()
    for col in df.columns:
        s = pd.to_numeric(df[col], errors="coerce")
        if s.notna().any():
            return s.dropna()
    raise KeyError("No close-like column found.")


def _backtest_single_asset(
    asset: str,
    df: pd.DataFrame,
    strategy,
    params: Dict[str, Any],
    weight: float,
    eval_start: Optional[pd.Timestamp],
    enforcer: WarmupEnforcer,
) -> Dict[str, Any]:
    """Run backtest for a single asset. Called from parallel workers."""
    close = _get_close(df)
    asset_cash = config.backtest.initial_cash * weight

    try:
        signal = strategy.generate_signal(df, params)
        signal = signal.reindex(close.index).fillna(0)
    except Exception as e:
        raise SignalGenerationError(f"Signal generation failed for {asset}: {e}") from e

    # Warmup check — insufficient history before eval_start means signals in
    # the warmup window are unreliable, so this must block the backtest
    # rather than merely log.
    if eval_start is not None:
        needed = required_warmup_bars(params, default=config.backtest.min_warmup_periods)
        enforcer.check(df, eval_start, min_window=int(needed))

    # Lag, cost and compounding live in src.backtest.core so the benchmark arms
    # use exactly the same arithmetic.
    cost_per_unit = (
        config.backtest.commission
        + config.backtest.slippage
        + config.backtest.market_impact_bps / 10_000.0
    )
    strat_ret, _ = strategy_returns(close, signal, cost_per_unit)
    equity = (1 + strat_ret).cumprod() * asset_cash

    if eval_start is not None:
        # Keep the bar just before eval_start as the base of the curve, so the
        # first scored day's return is counted (equity.pct_change() would
        # otherwise drop it).
        first_scored = int(equity.index.searchsorted(pd.Timestamp(eval_start)))
        equity = equity.iloc[max(first_scored - 1, 0):]

    metrics = PerformanceMetrics.from_equity(equity)
    # Round trips, as before (entry + exit = 1, flip = 1), but rounded up: the old
    # `int(sum(|diff|) / 2)` truncated an enter-once-and-hold signal to 0 trades.
    turnover = signal.diff().abs()
    if len(signal):
        turnover.iloc[0] = abs(float(signal.iloc[0]))  # count a position held from bar 0
    if eval_start is not None:
        # Count only trades inside the scored window; the position carried in from
        # the warmup history is not a trade, but a change on the first scored bar is.
        turnover = turnover.loc[turnover.index >= pd.Timestamp(eval_start)]
    metrics["num_trades"] = int(math.ceil(float(turnover.fillna(0).sum()) / 2.0))
    metrics["asset"] = asset
    return {"asset": asset, "equity": equity, "metrics": metrics}


def run_backtest(
    ohlcv_data,
    assets: List[str],
    strategy_name: str,
    params: Dict[str, Any],
    allocation_weights: Optional[Dict[str, float]] = None,
    eval_start: Optional[pd.Timestamp] = None,
    *,
    peek_preflight: Optional[bool] = None,
) -> Optional[Dict[str, Any]]:
    """
    Execute a backtest for a given strategy and asset list.

    Uses ThreadPoolExecutor to run each asset in parallel.

    Args:
        ohlcv_data: Dict[ticker -> DataFrame] or single DataFrame.
        assets: List of asset tickers.
        strategy_name: Strategy name from STRATEGY_REGISTRY.
        params: Strategy parameters.
        allocation_weights: Optional per-asset weights (default: equal).
        eval_start: Evaluation start timestamp (warmup bars used before this).

    Returns:
        Dict with 'equity_curve', 'metrics', 'weights', 'per_asset'.

    Raises:
        StrategyNotFoundError: If strategy_name is not in registry.
        BacktestFailedError: If no assets produce valid results.
    """
    from src.strategies.strategy_registry import STRATEGY_REGISTRY

    # Normalize input
    if isinstance(ohlcv_data, pd.DataFrame):
        if len(assets) != 1:
            raise BacktestFailedError(
                f"Single DataFrame provided but {len(assets)} assets requested."
            )
        ohlcv_dict = {assets[0]: ohlcv_data}
    else:
        ohlcv_dict = ohlcv_data

    # Strategy lookup — raises StrategyNotFoundError with clear message
    if strategy_name not in STRATEGY_REGISTRY:
        raise StrategyNotFoundError(strategy_name, list(STRATEGY_REGISTRY.keys()))
    strategy = STRATEGY_REGISTRY[strategy_name]

    # Validate assets
    valid_assets = [a for a in assets if a in ohlcv_dict and not ohlcv_dict[a].empty]
    if not valid_assets:
        logger.warning("No valid assets found for backtest.")
        return None

    # Build weights
    if allocation_weights is None:
        weights = {a: 1.0 / len(valid_assets) for a in valid_assets}
    else:
        total = sum(allocation_weights.get(a, 0) for a in valid_assets) or 1.0
        weights = {a: allocation_weights.get(a, 0) / total for a in valid_assets}

    enforcer = WarmupEnforcer(min_warmup_periods=config.backtest.min_warmup_periods)

    use_peek = config.backtest.peek_preflight if peek_preflight is None else peek_preflight
    if eval_start is not None and use_peek:
        from src.backtest.peek import peek_preflight

        peek_preflight(
            ohlcv_dict, valid_assets, strategy_name, params, pd.Timestamp(eval_start),
            peek_preflight=False,
        )

    # Parallel execution — one thread per asset (I/O + pandas, GIL-friendly)
    asset_results: List[Dict] = []
    max_workers = min(len(valid_assets), 4)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(
                _backtest_single_asset,
                asset,
                ohlcv_dict[asset].copy(),
                strategy,
                params,
                weights.get(asset, 1.0 / len(valid_assets)),
                eval_start,
                enforcer,
            ): asset
            for asset in valid_assets
        }
        for future in as_completed(futures):
            asset = futures[future]
            try:
                result = future.result()
                asset_results.append(result)
            except (SignalGenerationError, Exception) as e:
                logger.error("Backtest failed for %s: %s", asset, e)

    if not asset_results:
        raise BacktestFailedError(
            f"All asset backtests failed for strategy '{strategy_name}'."
        )

    # Combine equity curves across assets
    equities = [r["equity"] for r in asset_results]
    combined = equities[0].copy()
    for eq in equities[1:]:
        idx = combined.index.intersection(eq.index)
        combined = combined.loc[idx] + eq.loc[idx]

    combined_metrics = PerformanceMetrics.from_equity(combined, bootstrap=True)
    combined_metrics["sharpe_ratio"] = combined_metrics.pop("sharpe", 0.0)
    combined_metrics["num_trades"] = sum(r["metrics"]["num_trades"] for r in asset_results)

    return {
        "equity_curve": combined,
        "weights": weights,
        "metrics": combined_metrics,
        "per_asset": {r["asset"]: r["metrics"] for r in asset_results},
    }


def assert_equity_invariant_to_future_truncation(
    ohlcv_data,
    assets: List[str],
    strategy_name: str,
    params: Dict[str, Any],
    eval_start: pd.Timestamp,
    *,
    n_cuts: int = 5,
    rtol: float = 1e-9,
    atol: float = 1e-6,
    peek_preflight: bool = False,
) -> None:
    """Five cut-date perturbation check (#48 M4 starter).

  Runs a full backtest, then re-runs on prefixes ending at ``n_cuts`` dates
  inside the scored window. Past equity paths must match; mismatches imply the
  strategy used information after the cut when generating earlier signals.
    """
    if n_cuts < 1:
        raise ValueError("n_cuts must be at least 1")
    eval_start = pd.Timestamp(eval_start)
    full = run_backtest(
        ohlcv_data, assets, strategy_name, params, eval_start=eval_start, peek_preflight=False
    )
    if full is None:
        raise BacktestFailedError("reference backtest produced no result")
    reference = full["equity_curve"]
    scored = reference.loc[reference.index >= eval_start]
    if len(scored) < n_cuts + 3:
        raise ValueError("insufficient scored bars for cut-date perturbation test")
    cut_positions = np.linspace(2, len(scored) - 2, n_cuts, dtype=int)
    if isinstance(ohlcv_data, pd.DataFrame):
        ohlcv_dict = {assets[0]: ohlcv_data}
    else:
        ohlcv_dict = ohlcv_data
    for pos in cut_positions:
        cut_date = scored.index[int(pos)]
        trimmed = {asset: ohlcv_dict[asset].loc[:cut_date].copy() for asset in assets if asset in ohlcv_dict}
        partial = run_backtest(
            trimmed, assets, strategy_name, params, eval_start=eval_start, peek_preflight=False
        )
        if partial is None:
            raise FutureDataLeakageError(f"truncated run failed at cut {cut_date.date()}")
        ref_slice = reference.loc[reference.index <= cut_date]
        part = partial["equity_curve"].loc[partial["equity_curve"].index <= cut_date]
        common = ref_slice.index.intersection(part.index)
        if len(common) < 2:
            raise FutureDataLeakageError(f"no overlapping equity at cut {cut_date.date()}")
        if not np.allclose(ref_slice.loc[common].values, part.loc[common].values, rtol=rtol, atol=atol):
            raise FutureDataLeakageError(
                f"equity changed when future data removed after {cut_date.date()}; possible lookahead"
            )


def run_backtests_parallel(
    proposals: List[Dict[str, Any]],
    ohlcv_data: Dict[str, pd.DataFrame],
    assets: List[str],
    strategy_name: str,
    max_workers: int = 4,
) -> List[Dict[str, Any]]:
    """
    Run multiple proposals in parallel. Used by the agent tournament.

    Returns:
        List of dicts with 'params', 'metrics', 'equity_curve', 'error'.
        Sorted descending by sharpe_ratio.
    """
    results = []

    def _run_one(proposal: Dict) -> Dict:
        try:
            bt = run_backtest(ohlcv_data, assets, strategy_name, proposal["params"])
            return {
                "params": proposal["params"],
                "metrics": bt["metrics"] if bt else {},
                "equity_curve": bt["equity_curve"] if bt else None,
                "generation_method": proposal.get("generation_method", "unknown"),
                "error": None,
            }
        except Exception as e:
            return {"params": proposal["params"], "metrics": {}, "equity_curve": None,
                    "generation_method": proposal.get("generation_method", "unknown"),
                    "error": str(e)}

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(_run_one, p): p for p in proposals}
        for future in as_completed(futures):
            results.append(future.result())

    results.sort(key=lambda x: x["metrics"].get("sharpe_ratio", -999), reverse=True)
    return results
