"""Local LLM-proposer benchmark: dual SMA crossover on SPY daily.

Search = first 6 months of the 1-year window, holdout = last 6 months (graded once).
Each model proposes (fast, slow) windows for ROUNDS rounds, seeing only search-slice
results. Best search Sharpe is then graded once on the holdout.
"""
import json, re, subprocess, sys, time
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
ROUNDS = 3
SEARCH_END = "2026-06-11"
START = "2025-12-12"
COST = 0.0005  # 5 bps per position change

df = pd.read_csv(HERE / "spy_daily.csv", index_col=0, parse_dates=True)
df = df.loc[START:]
search = df.loc[:SEARCH_END]
holdout = df.loc[pd.Timestamp(SEARCH_END) + pd.Timedelta(days=1):]

def sma_sharpe(d, fast, slow):
    c = d["Close"]
    pos = (c.rolling(fast).mean() > c.rolling(slow).mean()).astype(float).shift(1).fillna(0.0)
    ret = c.pct_change().fillna(0.0)
    strat = pos * ret - COST * pos.diff().abs().fillna(0.0)
    sd = strat.std(ddof=1)
    return float(strat.mean() / sd * np.sqrt(252)) if sd > 0 else 0.0

GRID = [(f, s) for f in [5,10,15,20,25,30,40,50] for s in [20,30,50,80,100] if f < s]

def summary(d):
    c = d["Close"]
    w = c.resample("W").last()
    return ", ".join(f"{i.date()}:{v:.1f}" for i, v in w.items())

def prompt(history):
    hist = "\n".join(f"fast={f} slow={s} -> search Sharpe {sh:.3f}" for f, s, sh in history) or "(none yet)"
    return (
        "You are proposing parameters for a long/flat dual moving-average crossover on SPY daily closes. "
        "Long when SMA(fast) > SMA(slow), otherwise flat. Allowed fast in {5,10,15,20,25,30,40,50}, "
        "slow in {20,30,50,80,100}, fast < slow. You only see the search period below.\n\n"
        f"Weekly closes in the search period (2025-12-12 to 2026-06-11): {summary(search)}\n\n"
        f"Your previous proposals and their search Sharpe:\n{hist}\n\n"
        "Propose ONE new pair not yet tried. Reply with only a JSON object on one line, e.g. "
        '{"fast": 20, "slow": 50}'
    )

def call(model, text):
    cwd = str(HERE / 'empty_workdir')  # empty dir: models must not explore data files
    Path(cwd).mkdir(exist_ok=True)
    if model.startswith("vibe:"):
        cmd = ["vibe", "--workdir", cwd, "--model", model[5:], "--smart-approve", "--enabled-tools", "none", "-p", text,
               "--output", "text", "--max-turns", "4", "--max-price", "0.50"]
    elif model.startswith("cursor:"):
        cmd = ["cursor-agent", "-p", "--model", model[7:], "--permission-mode", "plan",
               "--output-format", "plain", text]
    elif model.startswith("agy:"):
        cmd = ["agy", "-p", text, "--model", model[4:], "--effort", "high"]
    elif model.startswith("codex:"):
        cmd = ["codex", "exec", "-m", model[6:], "--sandbox", "read-only", "--skip-git-repo-check", text]
    else:
        raise ValueError(model)
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=600, cwd=cwd, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        return ''  # counts as one invalid round
    return out.stdout + out.stderr

def parse(text):
    for m in re.finditer(r"\{[^{}]*\}", text):
        try:
            obj = json.loads(m.group(0))
            f, s = int(obj["fast"]), int(obj["slow"])
            if (f, s) in GRID:
                return f, s
        except Exception:
            pass
    return None

def run_model(model):
    history, invalid, calls = [], 0, []
    tried = set()
    for r in range(ROUNDS):
        for _attempt in range(3):
            raw = call(model, prompt(history))
            if parse(raw) is not None and parse(raw) not in tried:
                break
        calls.append(raw[:300])
        pair = parse(raw)
        if pair is None:
            calls.append('INVALID:' + raw[-300:])
        if pair is None or pair in tried:
            invalid += 1
            continue
        tried.add(pair)
        history.append((pair[0], pair[1], sma_sharpe(search, *pair)))
    if not history:
        return {"model": model, "error": "no valid proposal", "invalid": invalid, "raw": calls}
    f, s, best_sh = max(history, key=lambda x: x[2])
    return {"model": model, "history": history, "pick": [f, s], "search_sharpe": best_sh,
            "holdout_sharpe": sma_sharpe(holdout, f, s), "invalid": invalid}

def baselines():
    grid = sorted(((sma_sharpe(search, f, s), f, s) for f, s in GRID), reverse=True)
    gsh, gf, gs = grid[0]
    bh = holdout["Close"].pct_change().fillna(0.0)
    bh_sh = float(bh.mean() / bh.std(ddof=1) * np.sqrt(252))
    return {"buy_hold_holdout_sharpe": bh_sh,
            "grid_oracle_search_pick": [gf, gs], "grid_search_sharpe": gsh,
            "grid_holdout_sharpe": sma_sharpe(holdout, gf, gs)}

if __name__ == "__main__":
    models = sys.argv[1:]
    out = {"baselines": baselines(), "runs": []}
    print(json.dumps(out["baselines"], indent=1))
    for m in models:
        t0 = time.time()
        res = run_model(m)
        res["seconds"] = round(time.time() - t0, 1)
        out["runs"].append(res)
        print(json.dumps({k: v for k, v in res.items() if k != "raw"}, indent=1), flush=True)
    (HERE / "results.json").write_text(json.dumps(out, indent=1, default=str))
