"""
Search Arms — P1 fair search benchmark policies.

Each arm is a strategy-selection policy that, given an episode's dev-window
data, proposes and evaluates candidate params, picks a winner on dev data,
and is then graded once on the episode's sealed holdout window. All arms
share: the same episode splits (src.agent.episode_splits), the same
transaction-cost model, and a candidate log recording every attempted
hypothesis (not just the winner) for later selection-bias analysis.

Arms implemented:
  - fixed:          buy-and-hold baseline (no search).
  - random_search:  samples strategy params randomly, picks best on dev data.
  - grid_search:    exhaustively evaluates the canonical parameter grid.
  - frozen_agent:   runs the LLM agent loop once per episode, no memory
                    carried across episodes (fresh memory snapshot each time).
  - frozen_agent_memory: same agent loop, but reads memory written by
                    strictly earlier episodes (never future episodes).
  - mutation arms (see run_mutation_agent_arm): the agent loop run under a
    policy that is mutated once per episode by src.agent.policy_mutation,
    conditioned on a structured failure derived from the *previous*
    episode's own graded outcome. Three variants share this function:
      - evidence_conditioned_mutation: real failure -> propose_mutation.
      - random_mutation:               propose_random_mutation (control;
                                        ignores the failure entirely).
      - shuffled_evidence_mutation:    propose_mutation, but fed a failure
                                        tag drawn from a *different* episode
                                        than the one it's supposedly
                                        diagnosing (control for whether any
                                        gain comes from the evidence being
                                        *correct*, not just present).
"""

from __future__ import annotations

import logging
import random
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.agent.episode_splits import Episode, apply_transaction_costs, slice_dev, slice_holdout
from src.agent.parameter_grid import ParameterGrid
from src.backtest.core import evaluate_window
from src.backtest.metrics import PerformanceMetrics

logger = logging.getLogger(__name__)

MISSING = object()  # sentinel for a failed/unavailable outcome -- never coerced to 0.0


@dataclass
class Candidate:
    """One attempted hypothesis within an episode, win or lose."""

    params: Dict[str, Any]
    dev_sharpe: Optional[float]
    status: str  # "ok" | "failed"
    generation_method: str
    error: Optional[str] = None


@dataclass
class EpisodeResult:
    arm: str
    episode_id: str
    seed: int
    candidates: List[Candidate]
    winner_params: Optional[Dict[str, Any]]
    holdout_net_return: Any  # float, or MISSING sentinel string "missing" if grading failed
    holdout_max_drawdown: Any
    holdout_turnover: Any
    tool_calls: int
    wall_time_s: float
    status: str  # "ok" | "missing": whether the sealed holdout was graded

    @property
    def dev_status(self) -> str:
        """Dev-window evaluation health, separate from the holdout ``status``.

        "ok" when every candidate evaluated, "partial" when some failed (for
        example insufficient warmup bars), "failed" when none evaluated.
        """
        failed = sum(1 for c in self.candidates if c.status == "failed")
        if failed == 0:
            return "ok"
        return "failed" if failed == len(self.candidates) else "partial"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "arm": self.arm,
            "episode_id": self.episode_id,
            "seed": self.seed,
            "n_candidates": len(self.candidates),
            "n_failed": sum(1 for c in self.candidates if c.status == "failed"),
            "candidates": [
                {"params": c.params, "dev_sharpe": c.dev_sharpe, "status": c.status,
                 "generation_method": c.generation_method, "error": c.error}
                for c in self.candidates
            ],
            "winner_params": self.winner_params,
            "holdout_net_return": self.holdout_net_return if self.status == "ok" else "missing",
            "holdout_max_drawdown": self.holdout_max_drawdown if self.status == "ok" else "missing",
            "holdout_turnover": self.holdout_turnover if self.status == "ok" else "missing",
            "tool_calls": self.tool_calls,
            "wall_time_s": self.wall_time_s,
            "status": self.status,
            "dev_status": self.dev_status,
        }


def _history_upto(ohlcv: Dict[str, pd.DataFrame], episode: Episode, end: Any) -> pd.DataFrame:
    """Everything known up to and including ``end`` for the episode's asset.

    Strategies such as moving-average crossovers need history before the window
    they are scored on. Scoring a 60-bar holdout slice on its own gave the 50/200
    average no history at all, so the number reported was for a different
    strategy than the one selected. Callers pass this frame plus ``eval_start``.
    """
    df = ohlcv[episode.asset]
    return df.loc[df.index <= pd.Timestamp(end)]


def _evaluate_params(
    df: pd.DataFrame,
    params: Dict[str, Any],
    cost_bps: float,
    eval_start: Optional[Any] = None,
) -> Optional[Dict[str, float]]:
    """Score a momentum config with the shared evaluator (src.backtest.core).

    ``df`` should contain the history before ``eval_start`` and nothing after the
    decision point. With ``eval_start=None`` the whole frame is scored.
    """
    if df.empty or len(df) < 5:
        return None
    return evaluate_window(df, "momentum", params, cost_bps / 10000.0, eval_start=eval_start)


def _grade_on_holdout(
    arm: str,
    episode: Episode,
    seed: int,
    candidates: List[Candidate],
    winner_params: Optional[Dict[str, Any]],
    holdout_df: pd.DataFrame,
    cost_bps: float,
    tool_calls: int,
    started: float,
    history_df: Optional[pd.DataFrame] = None,
) -> EpisodeResult:
    """Grade the winner once on the sealed holdout.

    When ``history_df`` (everything up to the holdout end) is given, the signal is
    computed on it and only the holdout bars are scored. Without it the holdout
    slice is scored alone, which is only right for strategies with no lookback.
    """
    if winner_params is None:
        return EpisodeResult(
            arm=arm, episode_id=episode.episode_id, seed=seed, candidates=candidates,
            winner_params=None, holdout_net_return=MISSING, holdout_max_drawdown=MISSING,
            holdout_turnover=MISSING, tool_calls=tool_calls, wall_time_s=time.time() - started,
            status="missing",
        )
    if history_df is not None:
        metrics = _evaluate_params(history_df, winner_params, cost_bps, eval_start=episode.holdout_start)
    else:
        metrics = _evaluate_params(holdout_df, winner_params, cost_bps)
    if metrics is None:
        return EpisodeResult(
            arm=arm, episode_id=episode.episode_id, seed=seed, candidates=candidates,
            winner_params=winner_params, holdout_net_return=MISSING, holdout_max_drawdown=MISSING,
            holdout_turnover=MISSING, tool_calls=tool_calls, wall_time_s=time.time() - started,
            status="missing",
        )
    return EpisodeResult(
        arm=arm, episode_id=episode.episode_id, seed=seed, candidates=candidates,
        winner_params=winner_params, holdout_net_return=metrics["net_return"],
        holdout_max_drawdown=metrics["max_drawdown"], holdout_turnover=metrics["turnover"],
        tool_calls=tool_calls, wall_time_s=time.time() - started, status="ok",
    )


def filter_visible_memory(
    entries: List[Dict[str, Any]], current_episode_id: str, episode_order: List[str],
) -> List[Dict[str, Any]]:
    """Given a list of memory entries each tagged with an 'episode_id', return
    only the entries whose episode is strictly earlier (in `episode_order`)
    than `current_episode_id`. This is the guard that makes "no future-dated
    memory" an enforced, testable property rather than an implicit ordering
    assumption: `run_frozen_agent_memory_arm` achieves the same guarantee
    procedurally by only ever being invoked in chronological episode order
    against one growing memory db, but any caller building a memory-context
    string directly from a list of past-episode rows should filter through
    this function first."""
    if current_episode_id not in episode_order:
        raise ValueError(f"{current_episode_id!r} not in episode_order")
    idx = episode_order.index(current_episode_id)
    allowed = set(episode_order[:idx])
    return [e for e in entries if e.get("episode_id") in allowed]


def _buy_and_hold_metrics(df: pd.DataFrame, cost_bps: float) -> Optional[Dict[str, float]]:
    """Always-in-market baseline: one entry trade, then held for the window
    (so turnover/cost is a single entry, not per-bar)."""
    if df.empty or len(df) < 2:
        return None
    close = df["Close"].astype(float)
    daily_returns = close.pct_change().fillna(0.0)
    signal = pd.Series(1.0, index=close.index)
    costed = apply_transaction_costs(daily_returns, signal, cost_bps=cost_bps)
    net_returns = costed["net_returns"]
    equity = (1 + net_returns.fillna(0)).cumprod()
    return {
        "sharpe": PerformanceMetrics.sharpe(net_returns),
        "net_return": PerformanceMetrics.total_return(equity),
        "max_drawdown": PerformanceMetrics.max_drawdown(equity),
        "turnover": costed["turnover"],
    }


def run_fixed_arm(ohlcv: Dict[str, pd.DataFrame], episode: Episode, seed: int, cost_bps: float) -> EpisodeResult:
    """Buy-and-hold baseline: no search, a single fixed hypothesis (always
    in the market)."""
    started = time.time()
    params = {"strategy": "buy_and_hold"}
    dev_df = slice_dev(ohlcv, episode)[episode.asset]
    metrics = _buy_and_hold_metrics(dev_df, cost_bps)
    candidates = [Candidate(params=params, dev_sharpe=metrics["sharpe"] if metrics else None,
                             status="ok" if metrics else "failed", generation_method="fixed")]
    holdout_df = slice_holdout(ohlcv, episode)[episode.asset]

    if metrics is None:
        return _grade_on_holdout("fixed", episode, seed, candidates, None, holdout_df, cost_bps, 0, started, history_df=_history_upto(ohlcv, episode, episode.holdout_end))

    holdout_metrics = _buy_and_hold_metrics(holdout_df, cost_bps)
    if holdout_metrics is None:
        return EpisodeResult(
            arm="fixed", episode_id=episode.episode_id, seed=seed, candidates=candidates,
            winner_params=params, holdout_net_return=MISSING, holdout_max_drawdown=MISSING,
            holdout_turnover=MISSING, tool_calls=0, wall_time_s=time.time() - started, status="missing",
        )
    return EpisodeResult(
        arm="fixed", episode_id=episode.episode_id, seed=seed, candidates=candidates,
        winner_params=params, holdout_net_return=holdout_metrics["net_return"],
        holdout_max_drawdown=holdout_metrics["max_drawdown"], holdout_turnover=holdout_metrics["turnover"],
        tool_calls=0, wall_time_s=time.time() - started, status="ok",
    )


def run_random_search_arm(
    ohlcv: Dict[str, pd.DataFrame], episode: Episode, seed: int, cost_bps: float, k: int = 8,
) -> EpisodeResult:
    """Random search over the canonical grid (the same space as every other arm)."""
    started = time.time()
    rng = random.Random(seed)
    grid = ParameterGrid().get_grid("momentum")
    dev_hist = _history_upto(ohlcv, episode, episode.dev_end)
    candidates: List[Candidate] = []
    best_params, best_sharpe = None, float("-inf")
    for params in rng.sample(grid, min(k, len(grid))):
        params = dict(params)
        metrics = _evaluate_params(dev_hist, params, cost_bps, eval_start=episode.dev_start)
        if metrics is None:
            candidates.append(Candidate(params=params, dev_sharpe=None, status="failed",
                                         generation_method="random_search"))
            continue
        candidates.append(Candidate(params=params, dev_sharpe=metrics["sharpe"], status="ok",
                                     generation_method="random_search"))
        if metrics["sharpe"] > best_sharpe:
            best_sharpe, best_params = metrics["sharpe"], params
    holdout_df = slice_holdout(ohlcv, episode)[episode.asset]
    return _grade_on_holdout("random_search", episode, seed, candidates, best_params, holdout_df,
                              cost_bps, 0, started, history_df=_history_upto(ohlcv, episode, episode.holdout_end))


def run_grid_search_arm(
    ohlcv: Dict[str, pd.DataFrame], episode: Episode, seed: int, cost_bps: float,
) -> EpisodeResult:
    """Exhaustive grid search over the canonical momentum grid (reuses the
    existing ParameterGrid fixture already in the repo)."""
    started = time.time()
    grid = ParameterGrid().get_grid("momentum")
    dev_hist = _history_upto(ohlcv, episode, episode.dev_end)
    candidates: List[Candidate] = []
    best_params, best_sharpe = None, float("-inf")
    for params in grid:
        metrics = _evaluate_params(dev_hist, params, cost_bps, eval_start=episode.dev_start)
        if metrics is None:
            candidates.append(Candidate(params=params, dev_sharpe=None, status="failed",
                                         generation_method="grid_search"))
            continue
        candidates.append(Candidate(params=params, dev_sharpe=metrics["sharpe"], status="ok",
                                     generation_method="grid_search"))
        if metrics["sharpe"] > best_sharpe:
            best_sharpe, best_params = metrics["sharpe"], params
    holdout_df = slice_holdout(ohlcv, episode)[episode.asset]
    return _grade_on_holdout("grid_search", episode, seed, candidates, best_params, holdout_df,
                              cost_bps, 0, started, history_df=_history_upto(ohlcv, episode, episode.holdout_end))


# Env vars that, if any is set, let the agent's real LLM backend execute
# instead of the offline FallbackPlanner. Kept in one place so the offline
# path (which strips them) and the live path (which requires one) can't
# silently drift apart.
_LLM_KEY_VARS = ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GOOGLE_API_KEY")


def _run_agent_offline(dev_ohlcv: Dict[str, pd.DataFrame], asset: str, seed: int,
                        memory_db_path: str, max_iterations: int = 2,
                        harness_config: Optional[Any] = None,
                        cost_bps: Optional[float] = None,
                        live: bool = False,
                        attempt_history_policy: str = "recent") -> Dict[str, Any]:
    """Run the inner agent loop; see `_run_agent_offline_impl` for the details.

    Offline mode strips API keys and sets AGENTQUANT_OFFLINE for the duration of
    the call. The caller's environment is snapshotted first and restored in a
    `finally`, so nothing leaks even if setup raises. Previously one offline
    benchmark call permanently deleted the process's API keys.
    """
    import os

    env_names = (*_LLM_KEY_VARS, "TAVILY_API_KEY", "AGENTQUANT_OFFLINE")
    saved_env = {name: os.environ.get(name) for name in env_names}
    try:
        return _run_agent_offline_impl(
            dev_ohlcv, asset, seed, memory_db_path, max_iterations=max_iterations,
            harness_config=harness_config, cost_bps=cost_bps, live=live,
            attempt_history_policy=attempt_history_policy,
        )
    finally:
        for name, value in saved_env.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _run_agent_offline_impl(dev_ohlcv: Dict[str, pd.DataFrame], asset: str, seed: int,
                        memory_db_path: str, max_iterations: int = 2,
                        harness_config: Optional[Any] = None,
                        cost_bps: Optional[float] = None,
                        live: bool = False,
                        attempt_history_policy: str = "recent") -> Dict[str, Any]:
    """Invoke the existing propose->backtest->reflect inner loop
    (src.agent.agent_graph.run_agent) once, pointed at an explicit memory
    db path. Does not change agent_graph's core semantics -- just calls it
    per-episode with a controlled memory snapshot.

    By default (`live=False`) this strips every LLM/API key from the
    environment and forces AGENTQUANT_OFFLINE=1, so mutated
    prompt_template/prompt_context settings are evaluated through the
    offline FallbackPlanner (see issue #31's `mutation_arms_caveat`: in this
    mode, mutation arms necessarily collapse to `frozen_agent`, since
    `_prompt_prefix_for` is only read on the LLM-orchestration path).

    `live=True` opts into actually calling the real LLM backend instead --
    it does NOT strip keys or force offline mode, and it fails loudly if no
    known key is present, rather than silently falling back to offline and
    letting that read as a "live" comparison that never actually ran live.

    `harness_config` (a HarnessConfig or EffectiveHarnessConfig) is forwarded
    straight into run_agent so the policy actually being evaluated (e.g. its
    prompt_template/prompt_context) can change agent behavior during
    evaluation -- passing None here silently reverts every candidate to
    default behavior, which defeats policy comparison.

    `cost_bps`, if given, temporarily overrides the global backtest
    market-impact cost (src.utils.config.config.backtest.market_impact_bps)
    for the duration of this call, so a caller comparing transaction-cost
    sensitivity actually changes the cost applied inside the agent's
    backtests (the global config is otherwise the only source of cost for
    this inner loop)."""
    import os

    from src.agent.agent_graph import run_agent
    from src.utils.config import config as app_config

    if live:
        if not any(os.environ.get(var) for var in _LLM_KEY_VARS):
            raise RuntimeError(
                "live=True requires at least one of "
                f"{_LLM_KEY_VARS} to be set in the environment; refusing to silently "
                "fall back to the offline FallbackPlanner and have that masquerade as "
                "a live LLM run."
            )
        os.environ.pop("AGENTQUANT_OFFLINE", None)
    else:
        for var in ("ANTHROPIC_API_KEY", "TAVILY_API_KEY", "OPENAI_API_KEY", "GOOGLE_API_KEY"):
            os.environ.pop(var, None)
        os.environ["AGENTQUANT_OFFLINE"] = "1"

    original_db_path = app_config.results_db_path
    original_costs = (app_config.backtest.commission, app_config.backtest.slippage,
                      app_config.backtest.market_impact_bps)
    app_config.results_db_path = memory_db_path
    if cost_bps is not None:
        # One total cost per unit of turnover, identical to what the grid, random and
        # sidecar arms charge. Previously this only overrode market impact and left
        # commission and slippage on top (16 bps for a 5 bps benchmark).
        app_config.backtest.commission = 0.0
        app_config.backtest.slippage = 0.0
        app_config.backtest.market_impact_bps = cost_bps
    np.random.seed(seed)
    random.seed(seed)
    try:
        state = run_agent(
            dev_ohlcv, strategy_type="momentum", asset=asset,
            max_iterations=max_iterations, harness_config=harness_config,
            attempt_history_policy=attempt_history_policy,
        )
    finally:
        app_config.results_db_path = original_db_path
        (app_config.backtest.commission, app_config.backtest.slippage,
         app_config.backtest.market_impact_bps) = original_costs
    return state


def run_frozen_agent_arm(
    ohlcv: Dict[str, pd.DataFrame], episode: Episode, seed: int, cost_bps: float,
    max_iterations: int = 2, live: bool = False,
) -> EpisodeResult:
    """LLM agent loop run once per episode, no memory carried across
    episodes: a fresh, empty memory snapshot each time.

    `live`: see `_run_agent_offline` -- default False runs offline against
    the FallbackPlanner; True requires an LLM key and calls the real
    backend."""
    started = time.time()
    dev_ohlcv = slice_dev(ohlcv, episode)
    with tempfile.TemporaryDirectory() as tmp:
        state = _run_agent_offline(dev_ohlcv, episode.asset, seed, str(Path(tmp) / "memory.db"),
                                    max_iterations=max_iterations, cost_bps=cost_bps, live=live)
    candidates = [
        Candidate(params=r.get("params"), dev_sharpe=r.get("sharpe"), status="ok",
                  generation_method=r.get("generation_method", "agent"))
        for r in state.get("all_results", [])
    ]
    best = state.get("best_result")
    winner_params = best.get("params") if best else None
    tool_calls = int(sum(1 for e in (getattr(state.get("trace"), "events", []) or [])
                          if getattr(e, "stage", "") == "tool_call"))
    holdout_df = slice_holdout(ohlcv, episode)[episode.asset]
    return _grade_on_holdout("frozen_agent", episode, seed, candidates, winner_params, holdout_df,
                              cost_bps, tool_calls, started, history_df=_history_upto(ohlcv, episode, episode.holdout_end))


def run_frozen_agent_folding_arm(
    ohlcv: Dict[str, pd.DataFrame], episode: Episode, seed: int, cost_bps: float,
    max_iterations: int = 2, live: bool = False,
) -> EpisodeResult:
    """Run the frozen agent with a folded, bounded within-run attempt history."""
    started = time.time()
    dev_ohlcv = slice_dev(ohlcv, episode)
    with tempfile.TemporaryDirectory() as tmp:
        state = _run_agent_offline(
            dev_ohlcv, episode.asset, seed, str(Path(tmp) / "memory.db"),
            max_iterations=max_iterations, cost_bps=cost_bps, live=live,
            attempt_history_policy="folding",
        )
    candidates = [
        Candidate(params=r.get("params"), dev_sharpe=r.get("sharpe"), status="ok",
                  generation_method=r.get("generation_method", "agent"))
        for r in state.get("all_results", [])
    ]
    best = state.get("best_result")
    winner_params = best.get("params") if best else None
    tool_calls = int(sum(1 for e in (getattr(state.get("trace"), "events", []) or [])
                         if getattr(e, "stage", "") == "tool_call"))
    holdout_df = slice_holdout(ohlcv, episode)[episode.asset]
    return _grade_on_holdout("frozen_agent_folding", episode, seed, candidates, winner_params,
                              holdout_df, cost_bps, tool_calls, started, history_df=_history_upto(ohlcv, episode, episode.holdout_end))


def run_frozen_agent_memory_arm(
    ohlcv: Dict[str, pd.DataFrame], episode: Episode, seed: int, cost_bps: float,
    memory_db_path: str, max_iterations: int = 2, live: bool = False,
) -> EpisodeResult:
    """Same agent loop as `frozen_agent`, but reusing one persistent memory
    db path across the *chronologically earlier* episodes only. The caller
    is responsible for invoking this arm in chronological episode order and
    passing the same `memory_db_path` throughout a run, so episode N can
    only ever read memory rows written while grading episodes < N.

    `live`: see `_run_agent_offline`."""
    started = time.time()
    dev_ohlcv = slice_dev(ohlcv, episode)
    state = _run_agent_offline(dev_ohlcv, episode.asset, seed, memory_db_path,
                                max_iterations=max_iterations, cost_bps=cost_bps, live=live)
    candidates = [
        Candidate(params=r.get("params"), dev_sharpe=r.get("sharpe"), status="ok",
                  generation_method=r.get("generation_method", "agent"))
        for r in state.get("all_results", [])
    ]
    best = state.get("best_result")
    winner_params = best.get("params") if best else None
    tool_calls = int(sum(1 for e in (getattr(state.get("trace"), "events", []) or [])
                          if getattr(e, "stage", "") == "tool_call"))
    holdout_df = slice_holdout(ohlcv, episode)[episode.asset]
    return _grade_on_holdout("frozen_agent_memory", episode, seed, candidates, winner_params,
                              holdout_df, cost_bps, tool_calls, started, history_df=_history_upto(ohlcv, episode, episode.holdout_end))


# Fixed thresholds reused from HarnessConfig's own defaults, so the failure
# taxonomy applied here isn't an independent set of numbers to argue with.
_DRAWDOWN_FAILURE_THRESHOLD = 0.20  # HarnessConfig.max_acceptable_drawdown default


def derive_structured_failure(prior_result: Optional[EpisodeResult]) -> "list":
    """Turn a graded EpisodeResult into the StructuredFailure(s) that a
    mutation mechanism would condition on -- a machine-checkable read of the
    prior episode's own numbers, not free text. Returns [] when there is no
    prior episode (first episode of a run) or its grading is missing, which
    propose_mutation treats as the fixed "unspecified" fallback."""
    from src.agent.policy_mutation import StructuredFailure

    if prior_result is None or prior_result.status != "ok":
        return []
    dd = prior_result.holdout_max_drawdown
    ret = prior_result.holdout_net_return
    if dd is not None and dd > _DRAWDOWN_FAILURE_THRESHOLD:
        return [StructuredFailure("high_drawdown", f"holdout_max_drawdown={dd:.3f} > {_DRAWDOWN_FAILURE_THRESHOLD}")]
    if ret is not None and ret < 0:
        return [StructuredFailure("low_return_no_tools", f"holdout_net_return={ret:.4f} < 0")]
    return [StructuredFailure("unspecified", "prior episode within acceptable bounds")]


def run_mutation_agent_arm(
    ohlcv: Dict[str, pd.DataFrame], episode: Episode, seed: int, cost_bps: float,
    incumbent: Any, prior_result: Optional[EpisodeResult],
    mode: str,  # "evidence_conditioned" | "random" | "shuffled_evidence"
    shuffle_source_result: Optional[EpisodeResult] = None,
    max_iterations: int = 2, live: bool = False,
) -> "tuple[EpisodeResult, Dict[str, Any], Any]":
    """Mutate `incumbent` once (per `mode`), run the agent loop under the
    mutated policy for this episode, grade on holdout. Returns
    (episode_result, mutation_record_dict, child_policy) so the caller can
    carry the child forward as next episode's incumbent and log the full
    mutation trail for audit.

    `shuffle_source_result` supplies the (wrong-episode) prior result the
    "shuffled_evidence" control derives its failure tag from -- the caller
    is responsible for choosing a result from a *different* episode than
    the one being mutated for.

    `live`: see `_run_agent_offline`. Offline (default) is where the three
    mutation arms necessarily collapse to identical numbers (see
    `mutation_arms_caveat` in fair_search_benchmark.py) since the offline
    FallbackPlanner never reads prompt_template; `live=True` is required to
    get a real evidence-conditioned-vs-random comparison."""
    import random as _random

    from src.agent.policy_mutation import propose_mutation, propose_random_mutation

    started = time.time()
    rng = _random.Random(seed)

    if mode == "random":
        record, child = propose_random_mutation(incumbent, rng)
    elif mode == "evidence_conditioned":
        failures = derive_structured_failure(prior_result)
        record, child = propose_mutation(incumbent, rng, failures=failures)
    elif mode == "shuffled_evidence":
        failures = derive_structured_failure(shuffle_source_result)
        record, child = propose_mutation(incumbent, rng, failures=failures)
    else:
        raise ValueError(f"unknown mutation mode {mode!r}")

    dev_ohlcv = slice_dev(ohlcv, episode)
    with tempfile.TemporaryDirectory() as tmp:
        state = _run_agent_offline(dev_ohlcv, episode.asset, seed, str(Path(tmp) / "memory.db"),
                                    max_iterations=max_iterations, harness_config=child,
                                    cost_bps=cost_bps, live=live)
    candidates = [
        Candidate(params=r.get("params"), dev_sharpe=r.get("sharpe"), status="ok",
                  generation_method=r.get("generation_method", "agent"))
        for r in state.get("all_results", [])
    ]
    best = state.get("best_result")
    winner_params = best.get("params") if best else None
    tool_calls = int(sum(1 for e in (getattr(state.get("trace"), "events", []) or [])
                          if getattr(e, "stage", "") == "tool_call"))
    holdout_df = slice_holdout(ohlcv, episode)[episode.asset]
    arm_name = {
        "evidence_conditioned": "evidence_conditioned_mutation",
        "random": "random_mutation",
        "shuffled_evidence": "shuffled_evidence_mutation",
    }[mode]
    result = _grade_on_holdout(arm_name, episode, seed, candidates, winner_params, holdout_df,
                                cost_bps, tool_calls, started, history_df=_history_upto(ohlcv, episode, episode.holdout_end))
    return result, record.to_dict(), child
