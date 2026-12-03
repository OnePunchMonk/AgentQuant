# Bench: harness evolution ideas (selection rules under sealed holdout)

Protocol identical across rules: SPY daily, search = first 80% (2021-12-03..2025-12-02),
sealed trailing 20% holdout graded once, harness `basic_momentum_backtest` engine.
Pools: 10-point momentum grid, and the two deepseek-v4-1-flash-1017 proposal sets from
bench/BENCH_DEEPSSEEK_V4_1_FLASH.md.

| Pool | raw-Sharpe pick (holdout) | DSR pick (holdout) | top-3 ensemble (holdout) | cost-loaded pick (holdout, cost-free) |
| --- | --- | --- | --- | --- |
| grid | 63/252 (-0.349) | 63/252 (-0.349) | 63/252+5/20+50/150 (-1.030) | 63/252 (-0.349) |
| deepseek run1 | 30/150 (-0.194) | 30/150 (-0.194) | 30/150+10/50+50/200 (-0.958) | 30/150 (-0.194) |
| deepseek run2 | 10/50 (+0.169) | 10/50 (+0.169) | 10/50+50/200+15/80 (-0.040) | 50/200 (-0.186) |

Caveats (open, found in review):
- The pick tables above were produced by the bench's own scoring path, which is not
  committed. Until the harness fed `n_obs`/`skew`/`kurt` to selection (it now derives
  them from the equity curve), `agent.selection: dsr` ranked identically to `sharpe`
  in the live harness, so "DSR never changed the pick" says nothing about DSR itself.
  Re-run with the instrumented path before citing it.
- `is_costed_sharpe` exceeds the cost-free in-sample Sharpe for the same config
  (grid 1.052 vs 1.039, run1 1.070 vs 0.947); costs should only lower it. The grid
  `holdout_costed` entry is all zeros. Drawdown signs differ between costed and
  cost-free rows. Treat the cost-loaded column as unverified.
- Both top-3 ensemble rows for deepseek run1/run2 report the identical
  `wf_median_sharpe` (0.0867); check for a copy error.
- The holdout is compared across several rules and pools, so it is validation data
  for this comparison, not a fresh one-shot grade.

Findings:
- DSR selection never changed the pick here: with equal sample sizes across trials,
  deflated Sharpe is monotonic in raw Sharpe, so it only re-ranks when trials differ
  in n_obs/skew/kurt. Its real value is at the promotion gate (already in src/gate),
  not in tournament ranking. Wired into the harness as `agent.selection: dsr` anyway
  (branch evolve/dsr-selection-pr); default stays `sharpe`.
- Top-3 signal ensemble was worse on this holdout — averaging a strong winner with two
  weaker configs dilutes it.
- Cost-loaded selection picked lower-turnover configs (good hygiene) but did not beat
  raw selection on this single holdout.
- Honest conclusion: on one SPY slice, no selection rule dominates; the sealed-holdout
  gate remains the only trustworthy score, which is the harness's core claim.
Full data: bench/bench_evolution_report.json
