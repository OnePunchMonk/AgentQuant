# Bench: co-evolving harness and strategy on GLM 5.3's proposals (2025 search → 2026 test)

One question: if you let the harness and the strategy hunt co-evolve at the same time, does
it find something that survives a regime change? Setup is deliberately clean — GLM 5.3
proposes with retrieval off, everything is fitted inside 2025, and 2026 is scored once.

Reproduce with:

```bash
python -m bench.coevolve_dual_ma --fetch --out bench/bench_coevolution_report.json
```

## Data and split

Ten NASDAQ large caps — AAPL, MSFT, NVDA, AMZN, GOOGL, META, TSLA, AVGO, COST, NFLX —
daily adjusted OHLC from `yf.download(..., auto_adjust=True)`.

| | Window | Bars |
| --- | --- | ---: |
| Search (pattern finding) | 2025-01-02 → 2025-12-31 | 250 |
| Test (scored once) | 2026-01-02 → 2026-12-01 | 231 |

Search-window regime: mean return +21.5%, mean annualized vol 38.4%, median buy-and-hold
Sharpe 0.55, mean max drawdown −32.2%, 7 of 10 names above their 200-day SMA. High-vol names
with violent drawdowns — a fair trend-following test.

## Proposer: GLM 5.3, no retrieval

The harness cannot call a model in-process (`create_planner()` → `FallbackPlanner`, no
credentials, no GLM provider), so `zai-glm-5-3` acted as the proposer through a pinned
text-only session with web search disabled. It was given only the 2025 statistics and a fixed
grid, and replied:

| Params | Confidence |
| --- | ---: |
| 20/50 | 0.80 |
| 15/30 | 0.70 |
| 30/80 | 0.65 |
| 10/20 | 0.50 |
| 40/100 | 0.40 |

## Co-evolution

Two coupled populations, both selected on 2025 only:

- **Harness genome** (how we hunt): holding horizon ∈ {1,3,5}, SMA200 trend filter ∈ {off,on},
  drawdown gate ∈ {0.15,0.20,0.25}, selection rule ∈ {mean Sharpe, worst name, Sharpe-over-DD}.
- **Strategy genome** (what we hunt): the 31 fast/slow pairs from the grid, seeded with GLM's five.

Harness fitness uses one common yardstick — the mean 2025 Sharpe of the strategy that harness
would actually pick — so selection rules are comparable; the rule decides *which* strategy a
harness picks, not how the harness is scored. 15 generations, 10 harnesses, 26 strategies.

Result: converged to **50/80, 5-bar hold, DD gate 0.25, mean-Sharpe rule, search fitness
1.1164** — and that is *exactly* the brute-force optimum over the whole space, verified by
exhaustive enumeration. The co-evolution is a correct search; it is not an approximation.

## The 2026 test, scored once

| Candidate | 2026 mean Sharpe | Mean max DD | Names ≥ 0.3 gate |
| --- | ---: | ---: | ---: |
| Co-evolved winner (50/80, H=5, gate 0.25) | **−0.371** | 25.6% | 2/10 |
| GLM 5.3 top pick (20/50, H=1) | −0.470 | 23.1% | 1/10 |
| Buy and hold | **+0.310** | 30.8% | — |

Both candidates lose money in risk-adjusted terms while buy-and-hold earns +0.31. The
co-evolved winner did control risk (25.6% vs 30.8% drawdown) but gave up the return to do it.

## Why: the strategy family failed, not the proposer

An oracle over the same 93 configurations, scored *on 2026 itself* (in-sample by construction,
diagnostic only), finds only **4 of 93** with a positive mean Sharpe, and the best is
**+0.159** (15/20, 3-bar hold). So even with hindsight no dual-MA configuration on this
universe comes close to buy-and-hold in 2026. No choice of proposer or harness genes could have
rescued this: 2026 chopped — NVDA −47.5% peak-to-trough, NFLX −32.9% return, GOOGL −4.6% —
with drawdowns but no sustained direction for a crossover system to ride.

## Takeaways

- **Co-evolution worked and still failed.** It found the global optimum of its search space and
  a verified-identical brute force found the same thing, so the search is not the bottleneck —
  the hypothesis is.
- **The evolved harness drifted toward looseness.** Its winning genes are the permissive ones:
  the widest drawdown gate (0.25) and a slow 5-bar hold. That is the signature of fitting a
  risk gate to in-sample drawdowns that 2026 did not respect.
- **GLM 5.3's confidence pointed the wrong way.** Out of sample its most confident pick,
  20/50 at 0.80, was the *worst* of the five (−0.470); the best was the mid-confidence 15/30 at
  0.70 (−0.119), and the least confident 40/100 landed at −0.410. All five lose to
  buy-and-hold, and confidence did not track transfer.
- **Buy-and-hold is the honest benchmark here.** On a 2025→2026 regime break, a long/cash
  crossover on high-vol NASDAQ names is a return-destruction machine in the test year.

## Smoke test of the harness itself

`agentquant run --ticker AAPL --start 2025-01-02 --end 2026-12-01` runs end to end:
`run_status: passed_quality_gate`, `costs.tool_calls: 0.0`, top pick 50/200 at Sharpe 1.042.
It spans both windows, so it leaks the test year and is a plumbing check only, not a result.

## Caveats

- GLM 5.3 is not callable over HTTP here; it proposed via a pinned session, and the harness ran
  its own grid search through `FallbackPlanner`. This benches proposals plus this co-evolution
  loop, not the model's agency inside the harness.
- Web search was off (`HarnessConfig.use_web_search` false; run manifest records
  `tool_calls: 0.0`). Disabling retrieval does **not** remove memorised market knowledge, and
  `zai-glm-5-3` is absent from `src/agent/knowledge_cutoffs.py`, so the harness's own
  contamination check flags any 2026 evaluation window.
- The oracle table is in-sample and diagnostic — it is there to show the strategy family failed,
  not as a candidate.
- The search space (31 pairs × 3 horizons × 2 filters × 3 gates × 3 rules) is small enough that
  co-evolution is not needed; it reproduced brute force exactly, which is the correctness check.
- One split, one seed, one test year, no multiplicity correction across 93 configurations and
  two candidates. Nothing here is a validated score.
- Every one of the five proposals breached the 0.20 drawdown gate during the 2025 search
  (21.5%–31.1% on the worst name), so none was admissible under the stricter gate; they only
  became candidates once the evolved harness loosened it to 0.25. So the table above compares
  proposals under a gate none of them satisfies.

Full machine-readable report: `bench/bench_coevolution_report.json`.
