"""Universe benchmark: same dual-SMA proposer loop, scored over 10 tickers.

A proposal's score is the mean search Sharpe across the universe (equal weight).
Holdout is the mean holdout Sharpe across the universe, graded once on the pick.
"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
import run_bench as rb  # reuse call(), parse(), GRID, COST, ROUNDS, sma logic

HERE = Path(__file__).resolve().parent
RAW = pd.read_csv(HERE / "universe_daily.csv", index_col=["ticker", "Date"], parse_dates=["Date"])
TICKERS = sorted(RAW.index.get_level_values("ticker").unique())
SEARCH_END = pd.Timestamp(rb.SEARCH_END)

def frame(t):
    return RAW.xs(t, level="ticker")

def sharpe(d, fast, slow):
    return rb.sma_sharpe(d, fast, slow)

def uni_search(f, s):
    return float(np.mean([sharpe(frame(t).loc[:SEARCH_END], f, s) for t in TICKERS]))

def uni_holdout(f, s):
    return float(np.mean([sharpe(frame(t).loc[SEARCH_END + pd.Timedelta(days=1):], f, s) for t in TICKERS]))

def summary():
    parts = []
    for t in TICKERS:
        c = frame(t).loc[:SEARCH_END, "Close"].resample("W").last()
        parts.append(f"{t}: " + ", ".join(f"{v:.0f}" for v in c.values))
    return "\n".join(parts)

def prompt(history):
    hist = "\n".join(f"fast={f} slow={s} -> mean search Sharpe {sh:.3f}" for f, s, sh in history) or "(none yet)"
    return (
        "You are choosing ONE pair of parameters for a long/flat dual moving-average crossover, "
        f"applied to each of these 10 stocks: {', '.join(TICKERS)}. Long when SMA(fast) > SMA(slow), otherwise flat. "
        "Allowed fast in {5,10,15,20,25,30,40,50}, slow in {20,30,50,80,100}, fast < slow. "
        "The same pair is used for all tickers; score is the mean search Sharpe across them.\n\n"
        "Weekly closes per ticker in the search period (2025-12-12 to 2026-06-11):\n"
        f"{summary()}\n\n"
        f"Your previous proposals and their mean search Sharpe:\n{hist}\n\n"
        'Propose ONE new pair not yet tried. Reply with only a JSON object on one line, e.g. {"fast": 20, "slow": 50}'
    )

def run_model(model):
    history, invalid, tried, bad = [], 0, set(), []
    for _ in range(rb.ROUNDS):
        for _attempt in range(3):
            raw = rb.call(model, prompt(history)); pair = rb.parse(raw)
            if pair is not None and pair not in tried:
                break
        if pair is None or pair in tried:
            invalid += 1
            bad.append(raw[-300:])
            continue
        tried.add(pair)
        history.append((pair[0], pair[1], uni_search(*pair)))
    if not history:
        return {"model": model, "error": "no valid proposal", "invalid": invalid, "raw_tail": bad}
    f, s, best = max(history, key=lambda x: x[2])
    return {"model": model, "history": history, "pick": [f, s], "search_sharpe": best,
            "holdout_sharpe": uni_holdout(f, s), "invalid": invalid}

def baselines():
    grid = sorted(((uni_search(f, s), f, s) for f, s in rb.GRID), reverse=True)
    gsh, gf, gs = grid[0]
    bh = []
    for t in TICKERS:
        r = frame(t).loc[SEARCH_END + pd.Timedelta(days=1):, "Close"].pct_change().dropna()
        bh.append(float(r.mean() / r.std(ddof=1) * np.sqrt(252)))
    return {"buy_hold_holdout_sharpe_mean": float(np.mean(bh)),
            "grid_oracle_search_pick": [gf, gs], "grid_search_sharpe": gsh,
            "grid_holdout_sharpe": uni_holdout(gf, gs)}

if __name__ == "__main__":
    out = {"tickers": TICKERS, "baselines": baselines(), "runs": []}
    print(json.dumps(out["baselines"], indent=1), flush=True)
    for m in sys.argv[1:]:
        t0 = time.time()
        res = run_model(m)
        res["seconds"] = round(time.time() - t0, 1)
        out["runs"].append(res)
        print(json.dumps(res, indent=1, default=str), flush=True)
    (HERE / "universe_results.json").write_text(json.dumps(out, indent=1, default=str))
