# Out-of-sample headline benchmark (fixture)

Synthetic chronological episodes with sealed holdout grading. Arms share proposal/backtest budgets via the existing `search_arms` implementations (offline `FallbackPlanner`, zero API cost).

Reproduce: `python scripts/oos_headline_benchmark.py`. Evidence tier: `fixture_demo`.

| Arm | Graded cells | Mean holdout net return | Stdev | Mean wall time (s) |
| --- | ---: | ---: | ---: | ---: |
| fixed | 20 | -0.09939146287941267 | 0.04462125483930503 | 0.000831437110900879 |
| frozen_agent | 20 | 0.0477972511258718 | 0.06362821633955609 | 0.0614682674407959 |
| grid_search | 20 | 0.03364693292659124 | 0.07574579461865893 | 0.007779145240783691 |
| mutation_evidence | 20 | 0.0477972511258718 | 0.06362821633955609 | 0.039679455757141116 |
| mutation_random | 20 | 0.0477972511258718 | 0.06362821633955609 | 0.04115978479385376 |
| random_search | 20 | 0.038017176347586 | 0.07354375685371957 | 0.006046998500823975 |

Interpretation: this table is a **wiring and fairness check**, not evidence that adaptive search beats frozen controls on real markets. A credible tie here is expected offline because the `FallbackPlanner` ignores prompt mutations (#42 / #28 notes).
