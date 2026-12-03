"""Co-evolve the harness (how we hunt) and the strategies (what we hunt).

Reproduces bench/BENCH_COEVOLUTION_GLM53_2025_2026.md.

Discipline enforced here:
  * fitness, selection, crossover and mutation all run inside the search window
    2025-01-02..2025-12-31;
  * the test window 2026-01-02..2026-12-01 is never used by selection; it is only
    scored at the end (the winner, the exhaustive winner, the GLM proposals, plus a
    clearly labelled hindsight oracle that does scan it);
  * indicators for the test window are warmed up on 2025 prices, so scoring starts
    from live-like state instead of a cold start;
  * web search is pinned off (no retrieval in this loop).

Usage:
    python -m bench.coevolve_dual_ma --fetch            # download prices once
    python -m bench.coevolve_dual_ma --out report.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import random
import statistics
from pathlib import Path

import pandas as pd

from src.backtest.simple_backtest import calculate_sharpe
from src.utils.backtest_utils import max_drawdown_from_equity

UNIVERSE = ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "AVGO", "COST", "NFLX"]
SEARCH = ("2025-01-02", "2025-12-31")
TEST = ("2026-01-02", "2026-12-01")
WEB_SEARCH = False

FAST = [5, 10, 15, 20, 25, 30, 40, 50]
SLOW = [20, 30, 50, 80, 100]
GRID = [(f, s) for f in FAST for s in SLOW if f < s]

# Proposals from zai-glm-5-3, text-only, no retrieval, via a pinned session.
GLM_SEEDS = [
    {"fast_window": 20, "slow_window": 50, "confidence": 0.80},
    {"fast_window": 15, "slow_window": 30, "confidence": 0.70},
    {"fast_window": 30, "slow_window": 80, "confidence": 0.65},
    {"fast_window": 10, "slow_window": 20, "confidence": 0.50},
    {"fast_window": 40, "slow_window": 100, "confidence": 0.40},
]


def fetch_all(data_dir: Path) -> None:
    import yfinance as yf

    data_dir.mkdir(parents=True, exist_ok=True)
    for t in UNIVERSE:
        df = yf.download(t, start="2025-01-01", end="2026-12-02", progress=False, auto_adjust=True)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df.index.name = "Date"
        df.to_parquet(data_dir / f"{t}.parquet")


def load(ticker: str, window, data_dir: Path, warmup: bool = False) -> pd.DataFrame:
    """Prices for ``window``. With ``warmup`` the frame also carries earlier history
    so indicators are warm; scoring is restricted to the window via ``score_from``."""
    df = pd.read_parquet(data_dir / f"{ticker}.parquet")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    lo = None if warmup else pd.Timestamp(window[0])
    out = df.loc[lo:pd.Timestamp(window[1])].copy()
    if warmup:
        out.attrs["score_from"] = pd.Timestamp(window[0])
        first_day = out.loc[pd.Timestamp(window[0]):].index
        if len(first_day) == 0:
            raise ValueError(f"{ticker}: no rows in test window {window}")
    return out


def run_one(df, fast, slow, horizon, trend_filter):
    close = df["Close"].astype(float).dropna()
    if len(close) < slow + 5:
        return None
    sig = (close.rolling(fast, min_periods=1).mean()
           > close.rolling(slow, min_periods=1).mean()).astype(int)
    if trend_filter:
        sig = sig & (close > close.rolling(200, min_periods=1).mean()).astype(int)
    if horizon > 1:
        sig = sig.iloc[::horizon].reindex(sig.index, method="ffill")
    strat = close.pct_change().fillna(0) * sig.shift(1).fillna(0)
    start = df.attrs.get("score_from")
    if start is not None:
        strat = strat.loc[start:]  # score only the window; indicators were warm
    return float(calculate_sharpe(strat)), float(max_drawdown_from_equity((1 + strat).cumprod()))


class Harness:
    GENES = {
        "horizon": [1, 3, 5],
        "trend_filter": [False, True],
        "dd_gate": [0.15, 0.20, 0.25],
        "selection_rule": ["mean_sharpe", "worst_name", "sharpe_over_dd"],
    }

    def __init__(self, horizon, trend_filter, dd_gate, selection_rule):
        self.horizon, self.trend_filter = horizon, trend_filter
        self.dd_gate, self.selection_rule = dd_gate, selection_rule

    def key(self):
        return (self.horizon, self.trend_filter, self.dd_gate, self.selection_rule)

    def to_dict(self):
        return {"horizon": self.horizon, "trend_filter": self.trend_filter,
                "dd_gate": self.dd_gate, "selection_rule": self.selection_rule,
                "use_web_search": WEB_SEARCH}

    def pick_rank(self, per_name):
        """Rule-specific ranking used to CHOOSE a strategy, never to score a harness."""
        sh = [s for s, _ in per_name]
        dd = [d for _, d in per_name]
        if self.selection_rule == "mean_sharpe":
            return statistics.mean(sh)
        if self.selection_rule == "worst_name":
            return min(sh)
        return statistics.mean(sh) / (1.0 + statistics.mean(dd))

    def feasible(self, per_name):
        return all(d <= self.dd_gate for _, d in per_name)

    @staticmethod
    def random_genome(rng):
        return Harness(*[rng.choice(v) for v in Harness.GENES.values()])

    def mutate(self, rng):
        d = self.to_dict()
        name = rng.choice(list(self.GENES))
        d[name] = rng.choice([c for c in self.GENES[name] if c != d[name]])
        return Harness(d["horizon"], d["trend_filter"], d["dd_gate"], d["selection_rule"])


def per_name(strat, harness, data):
    out = []
    for t in UNIVERSE:
        r = run_one(data[t], strat[0], strat[1], harness.horizon, harness.trend_filter)
        if r is None:
            return None
        out.append(r)
    return out


def coevolve(seeds, data_search, generations=15, harness_pop=10, strat_pop=26, seed=7):
    rng = random.Random(seed)
    cache = {}

    def perf(h, strat):
        k = (h.key(), strat)
        if k not in cache:
            cache[k] = per_name(strat, h, data_search)
        return cache[k]

    harnesses = [Harness.random_genome(rng) for _ in range(harness_pop)]
    seeds = list(dict.fromkeys(seeds))
    rest = [s for s in GRID if s not in seeds]
    rng.shuffle(rest)
    strategies = (seeds + rest)[:max(strat_pop, len(seeds))]  # proposals always enter gen 0

    history = []
    for gen in range(generations):
        ranked = []
        for h in harnesses:
            feas = [(h.pick_rank(p), s) for s in strategies if (p := perf(h, s)) and h.feasible(p)]
            if not feas:
                ranked.append((float("-inf"), h, None))
                continue
            pick = max(feas, key=lambda x: x[0])[1]
            ranked.append((statistics.mean(s for s, _ in perf(h, pick)), h, pick))
        ranked.sort(key=lambda x: x[0], reverse=True)
        history.append({"generation": gen,
                        "best_common_fitness": round(ranked[0][0], 4) if ranked[0][2] else None,
                        "best_harness": ranked[0][1].to_dict(),
                        "best_strategy": list(ranked[0][2]) if ranked[0][2] else None})

        elite = [h for _, h, _ in ranked[: max(2, harness_pop // 2)]]
        harnesses = elite + [rng.choice(elite).mutate(rng) for _ in range(harness_pop - len(elite))]

        def strat_fitness(st):
            fits = [statistics.mean(x for x, _ in p) for h in harnesses
                    if (p := perf(h, st)) and h.feasible(p)]
            return max(fits) if fits else float("-inf")

        picks = [s for _, _, s in ranked[: max(2, harness_pop // 2)] if s]
        pool = list(dict.fromkeys(picks + sorted(strategies, key=strat_fitness, reverse=True)))
        strategies = pool[: strat_pop // 2]
        while len(strategies) < strat_pop:
            f, s = rng.choice(pool)
            if rng.random() < 0.5:
                f = rng.choice([x for x in FAST if x < s])
            else:
                s = rng.choice([x for x in SLOW if x > f])
            if (f, s) not in strategies:
                strategies.append((f, s))

    final = []
    for h in harnesses:
        feas = [(h.pick_rank(p), s) for s in strategies if (p := perf(h, s)) and h.feasible(p)]
        if feas:
            pick = max(feas, key=lambda x: x[0])[1]
            final.append((statistics.mean(s for s, _ in perf(h, pick)), h, pick))
    if not final:
        raise RuntimeError("no feasible (harness, strategy) pair in the final population; "
                           "relax dd_gate or widen the grid")
    final.sort(key=lambda x: x[0], reverse=True)
    return final[0], history


def exhaustive(data_search):
    best = None
    for g in itertools.product([1, 3, 5], [False, True], [0.15, 0.20, 0.25],
                              ["mean_sharpe", "worst_name", "sharpe_over_dd"]):
        h = Harness(*g)
        for strat in GRID:
            p = per_name(strat, h, data_search)
            if p is None or not h.feasible(p):
                continue
            m = statistics.mean(s for s, _ in p)
            if best is None or m > best[0]:
                best = (m, h, strat)
    return best


def score(strat, harness, data):
    rows = []
    for t in UNIVERSE:
        res = run_one(data[t], strat[0], strat[1], harness.horizon, harness.trend_filter)
        if res is None:
            raise ValueError(f"{t}: window too short for slow={strat[1]}")
        sh, dd = res
        rows.append({"ticker": t, "sharpe": round(sh, 4), "max_drawdown": round(dd, 4)})
    shs = [r["sharpe"] for r in rows]
    return {"mean_sharpe": round(statistics.mean(shs), 4),
            "mean_max_drawdown": round(statistics.mean(r["max_drawdown"] for r in rows), 4),
            "names_clearing_0_3": sum(1 for s in shs if s >= 0.3),
            "names": rows}


def buy_and_hold(data):
    sh, dd = [], []
    for t in UNIVERSE:
        c = data[t]["Close"].astype(float).dropna()
        r = c.pct_change().fillna(0)
        start = data[t].attrs.get("score_from")
        if start is not None:
            r = r.loc[start:]
        # same Sharpe function and positive-drawdown convention as the strategies
        sh.append(float(calculate_sharpe(r)))
        dd.append(float(max_drawdown_from_equity((1 + r).cumprod())))
    return {"mean_sharpe": round(statistics.mean(sh), 4),
            "mean_max_drawdown": round(statistics.mean(dd), 4)}


def oracle_2026(data_test):
    """Diagnostic: which config would have won 2026 with hindsight. In-sample by construction."""
    rows = []
    for f, s in GRID:
        for h, tf in itertools.product((1, 3, 5), (False, True)):
            per = [run_one(data_test[t], f, s, h, tf) for t in UNIVERSE]
            rows.append((statistics.mean(p[0] for p in per), f, s, h, tf))
    rows.sort(reverse=True)
    return {"best": {"fast": rows[0][1], "slow": rows[0][2], "horizon": rows[0][3],
                     "trend_filter": rows[0][4], "mean_sharpe": round(rows[0][0], 4)},
            "positive_configs": sum(1 for r in rows if r[0] > 0),
            "total_configs": len(rows)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=".agentquant/coevolve_data")
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--seed-sweep", type=int, default=0,
                    help="also run this many extra seeds and report how often the "
                         "co-evolution reaches the exhaustive search fitness")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    if args.fetch or not (data_dir / f"{UNIVERSE[0]}.parquet").exists():
        fetch_all(data_dir)

    data_search = {t: load(t, SEARCH, data_dir) for t in UNIVERSE}
    data_test = {t: load(t, TEST, data_dir, warmup=True) for t in UNIVERSE}
    for t in UNIVERSE:
        last = data_test[t].index[-1]
        if last < pd.Timestamp(TEST[1]) - pd.Timedelta(days=4):
            raise SystemExit(f"{t}: test data ends {last.date()}, before {TEST[1]}; "
                             "re-run with --fetch once the window is complete")

    seeds = [(p["fast_window"], p["slow_window"]) for p in GLM_SEEDS]
    (fit, h_best, s_best), history = coevolve(seeds, data_search, seed=args.seed)
    ex_fit, ex_h, ex_s = exhaustive(data_search)
    base = Harness(1, False, 0.25, "mean_sharpe")
    # controls: same fixed harness, strategy chosen by exhaustive 2025 search only
    fixed = [(base.pick_rank(p), st) for st in GRID
             if (p := per_name(st, base, data_search)) and base.feasible(p)]
    fixed_pick = max(fixed)[1] if fixed else None
    sweep = []
    for sd in range(args.seed + 1, args.seed + 1 + args.seed_sweep):
        (f2, _, _), _ = coevolve(seeds, data_search, seed=sd)
        sweep.append({"seed": sd, "search_fitness": round(f2, 4),
                      "reached_exhaustive_optimum": abs(f2 - ex_fit) < 1e-9})

    report = {
        "web_search": WEB_SEARCH,
        "search_window": SEARCH,
        "test_window": TEST,
        "universe": UNIVERSE,
        "glm_5_3_proposals": GLM_SEEDS,
        "coevolution": {
            "generations": len(history),
            "history": history,
            "seed": args.seed,
            # exhaustive maximises mean Sharpe over all feasible pairs, an upper
            # bound on the co-evolution fitness; equality means it hit the optimum
            "reached_exhaustive_optimum": abs(fit - ex_fit) < 1e-9,
            "seed_sweep": sweep,
            "winner": {"harness": h_best.to_dict(), "fast": s_best[0], "slow": s_best[1],
                       "search_fitness": round(fit, 4)},
            "test_2026": score(s_best, h_best, data_test),
        },
        "exhaustive_search_2025": {
            "winner": {"harness": ex_h.to_dict(), "fast": ex_s[0], "slow": ex_s[1],
                       "search_fitness": round(ex_fit, 4)},
            "test_2026": score(ex_s, ex_h, data_test),
        },
        "glm_top_pick": {
            "harness_baseline": base.to_dict(), "fast": seeds[0][0], "slow": seeds[0][1],
            "test_2026": score(seeds[0], base, data_test),
        },
        "glm_proposals_test_2026": [
            {"fast": f, "slow": sl, "harness": base.to_dict(), "test_2026": score((f, sl), base, data_test)}
            for f, sl in seeds
        ],
        "fixed_harness_strategy_only_control": (
            {"harness": base.to_dict(), "fast": fixed_pick[0], "slow": fixed_pick[1],
             "test_2026": score(fixed_pick, base, data_test)} if fixed_pick else None),
        "buy_and_hold_2026": buy_and_hold(data_test),
        "oracle_2026_diagnostic": oracle_2026(data_test),
    }
    text = json.dumps(report, indent=1)
    if args.out:
        Path(args.out).write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
