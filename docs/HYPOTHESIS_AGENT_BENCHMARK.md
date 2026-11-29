# Hypothesis agent technique benchmark

Offline fixture over the dated literature corpus and synthetic OHLCV. This measures **candidate ranking on train/holdout splits**, not trading claims.

Evidence tier: `fixture_demo`. Reproduce: `python scripts/benchmark_hypothesis_techniques.py`.

## Summary by method

| Method | Avg holdout Sharpe | Avg gen. gap | Avg discovery rate | Avg wall time (s) |
| --- | ---: | ---: | ---: | ---: |
| literature | -0.21511018311081892 | -0.32014999439927455 | 1.0 | 0.0097 |
| hyde | -0.7827118604240401 | 0.1134636995349132 | 1.0 | 0.0044 |
| analytical | -0.19824501881366993 | -0.01518248669388228 | 0.0 | 0.0046 |
| ensemble | -0.3178345151127853 | 0.3028082079675099 | 0.33333333333333337 | 0.0046 |

## Winner per regime (holdout Sharpe)

- **LowVol-Bull**: `analytical`
