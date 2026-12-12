# Bench: LLM proposers on a dual-SMA crossover

Five LLMs each propose (fast, slow) SMA windows for a long/flat crossover over three rounds.
Each round sees only search-slice weekly closes and the mean search Sharpe of earlier proposals.
The best search pick is graded once on the holdout. Cursor (grok-4.7) is left out: its account
hit a weekly usage limit before the universe run finished.

**Hardware:** local macOS laptop, CPU only, no GPU. Models were called through their local CLIs
(Mistral Vibe, Codex, agy). Backtests are pandas on daily bars.

**Window:** 1 year of daily bars (2025-12-12 to 2026-12-11). Search = first 6 months (to 2026-06-11).
Holdout = last 6 months (2026-06-12 onward), graded once per pick. Cost: 5 bps per position change.

## SPY (single asset)

Buy-and-hold holdout Sharpe -0.45. Search-slice grid oracle (fast=5, slow=80) holdout Sharpe -1.47.

| Model | Pick (fast/slow) | Search Sharpe | Holdout Sharpe |
|---|---|---|---|
| mistral-large-4-0 (Vibe) | 5/80 | 1.69 | -1.47 |
| deepseek-v4-1-flash-1017 (Vibe) | 10/30 | 0.95 | -0.68 |
| zai-glm-5-3 (Vibe) | 10/50 | 1.48 | -0.24 |
| claude-sonnet-5-5-high (agy) | 10/30 | 0.95 | -0.68 |
| gpt-5.6-luna (Codex) | 15/80 | 1.37 | -1.50 |

## 10-ticker universe

AAPL, AMZN, AVGO, COST, GOOGL, META, MSFT, NFLX, NVDA, TSLA. A pair is scored by mean search Sharpe
across the ten names. Buy-and-hold holdout Sharpe (mean) 0.07. Search-slice grid oracle (fast=5,
slow=30) holdout Sharpe -0.46.

| Model | Pick (fast/slow) | Search Sharpe | Holdout Sharpe |
|---|---|---|---|
| mistral-large-4-0 (Vibe) | 5/20 | 0.03 | -0.82 |
| deepseek-v4-1-flash-1017 (Vibe) | 15/50 | -0.27 | -0.38 |
| zai-glm-5-3 (Vibe) | 20/50 | -0.36 | -0.45 |
| claude-sonnet-5-5-high (agy) | 5/20 | 0.03 | -0.82 |
| gpt-5.6-luna (Codex) | 10/20 | -0.24 | -0.46 |

## Reading the numbers

- Every pick lost to buy-and-hold on the holdout in the universe run, and most lost on SPY too. The
  six months after the search slice were a regime the search could not see.
- Search Sharpe did not predict holdout Sharpe. The best search pick on SPY (mistral-large, 1.69) had the
  worst holdout Sharpe in the table (-1.47). That is the overfitting story this bench is meant to show.
- Only one model per run, one seed, and a single three-round loop. Treat the ranking as noise until
  the loop is repeated with more rounds and asset windows.

## Files

- `run_bench.py`: single-asset (SPY) run. Usage: `python run_bench.py vibe:mistral-large-4-0 codex:gpt-5.6-luna ...`
- `run_universe.py`: ten-ticker run, same CLI.
- `spy_daily.csv`, `universe_daily.csv`: daily OHLCV from yfinance (auto-adjusted), 2025-12-12 to 2026-12-11.
- `spy_results.json`, `universe_results.json`: per-round history, picks, search and holdout Sharpe.

Model calls use `--enabled-tools none` in Vibe and read-only sandboxing in Codex. Working directory is an
empty folder so models cannot explore data files.

## Linkup Rewind news as context (universe)

`linkup_exp.py` runs the same universe loop with Linkup Rewind search results as of 2026-06-11
(the search cutoff) in every prompt. Context is the same for all models, saved in the run output.
Set `LINKUP_REWIND_API_KEY` first.

| Model | With news (pick / holdout Sharpe) | Without news (pick / holdout Sharpe) |
|---|---|---|
| mistral-large-4-0 | 5/20 / -0.82 | 5/20 / -0.82 |
| deepseek-v4-1-flash-1017 | 5/20 / -0.82 | 15/50 / -0.38 |
| zai-glm-5-3 | 5/20 / -0.82 | 20/50 / -0.45 |
| claude-sonnet-5-5-high (agy) | 20/80 / -0.70 | 5/20 / -0.82 |
| gpt-5.6-luna (Codex) | 5/20 / -0.82 | 10/20 / -0.46 |

One seed, one run per model. Rewind snippets were mixed in date and relevance, and the news did not
improve any holdout result. Results are in `linkup_results.json`.
