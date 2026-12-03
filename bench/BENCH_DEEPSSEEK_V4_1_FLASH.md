# Bench: AgentQuant harness driven by DeepSeek V4.1 Flash (`deepseek-v4-1-flash-1017`)

Unmodified harness (cloned HEAD). The in-process LLM planners have no API key in this
environment, so `deepseek-v4-1-flash-1017` (Mistral-hosted) acted as the proposer/reflector
via a Vibe session pinned to that model; all backtests ran through the harness's own
`src.backtest.simple_backtest.basic_momentum_backtest` on SPY daily, search slice =
first 80% of dates (2021-12-03 → 2025-12-02), sealed trailing 20% holdout
(2025-12-03 → 2026-12-02) graded exactly once per run. Gates: min Sharpe 0.3, max DD 0.20.

## Results

| Run | Chosen params | In-sample Sharpe | Holdout Sharpe | IS/holdout gap | Max DD (holdout) | Verdict |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| DeepSeek v4.1 Flash — run 1 (session ff5b72e2) | 30/150 | 0.947 | **-0.194** | 1.14 | 11.5% | watch |
| DeepSeek v4.1 Flash — run 2 (session eafc68a8) | 10/50 | 0.829 | **+0.169** | 0.66 | 5.7% | watch |
| Baseline: harness grid search (10 configs) | 63/252 | 1.039 | **-0.349** | 1.39 | 12.3% | watch |

Run 1 proposals (in-sample Sharpe): 20/100 → 0.548, 10/50 → 0.829, 50/200 → 0.815,
20/50 → 0.171, 30/150 → 0.947.
Run 2 proposals: 50/200 → 0.815, 20/60 → 0.257, 15/80 → 0.571, 25/100 → 0.504, 10/50 → 0.829.

## Takeaways

- Both the model-driven runs and the grid search overfit the search slice: every pick has
  a large in-sample/holdout gap and none clears the 0.3 Sharpe gate on the holdout.
- The model's picks degraded less out-of-sample than grid search (gap 0.66–1.14 vs 1.39;
  run 2 even stayed positive on holdout), consistent with the harness's thesis that the
  sealed-holdout gate, not in-sample Sharpe, is the honest score.
- Regime context given to the model: bull trend (+10.9% vs SMA200, SMA50>SMA200 +9.2%),
  mild 21d pullback (-0.08%), VIX 16.6 (37.7th pctile of 1y).

Full machine-readable report: `bench/bench_deepseek_report.json`.
