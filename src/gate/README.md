# agentquant-gate

Search-aware promotion gate used by policy mutation, fair-search benchmarks, and prospective grading utilities in `src/gate/`.

## Core pieces

| Module | Role |
| --- | --- |
| `ledger.py` | Append-only trial ledger with integrity verification |
| `gate.py` | Paired max-T bootstrap with optional deflated Sharpe hurdle |
| `dsr.py` | Deflated Sharpe helpers (Bailey & López de Prado style) |
| `prospective.py` | Commitment validation and forecast grading utilities |

## Reproduce the power table (#48)

The Monte Carlo study is intentionally lightweight (synthetic Sharpe panels, not market data):

```bash
# From a clone of agentquant-artifacts with AgentQuant installed (pip install -e):
python scripts/gate_power_study.py --bootstrap 1999 --repeats 40
```

Results land in `results/gate_power_study.json`. Interpreting the JSON:

- Rows are candidate improvements measured in **standard errors** above the incumbent (0.5, 1.0, 2.0).
- Columns are independent **seeds** (3, 5, 10) fed into the simulator.
- Cell values are the fraction of simulations where `Gate.evaluate(...)` returned `promote`.

Raising `n_bootstrap` toward the production default (9999) tightens p-values but increases runtime.

The study script models **`validation_net_return`** pairs (the metric `policy_mutation` promotes on) so bootstrap power is not confounded by the Sharpe-only DSR path in the same module. For Sharpe-specific deflation and false-promotion Monte Carlo, extend the script or run the null simulations in #48.

Illustrative snapshot (`validation_net_return`, `--repeats 40 --bootstrap 1999`):

| Edge (SE) | 3 seeds | 5 seeds | 10 seeds |
| --- | ---: | ---: | ---: |
| 0.5 | 0.00 | 0.00 | 0.70 |
| 1.0 | 0.00 | 0.35 | 1.00 |
| 2.0 | 0.00 | 0.60 | 1.00 |

Regenerate after code changes; cell values drift with `repeats` and the RNG seed inside `Gate`.

## False-promotion guardrails

- Sharpe metrics require `n_obs` on each trial or the gate fails closed (`insufficient_evidence`).
- The deflated Sharpe hurdle rises with the number of trials in the family (`tests/test_gate.py`).
- Ledger bytes are checked on `verify()`; tampering with trial IDs raises `LedgerIntegrityError`.

## Synthetic null calibration (#48 M1)

Preregistered CPU simulation (paired max-T, Wilson intervals on null promotion rate):

- [experiment README](https://github.com/OnePunchMonk/agentquant-artifacts/blob/main/experiments/48-gate-calibration/README.md)
- Reproduce: `PYTHONPATH=/path/to/AgentQuant python experiments/48-gate-calibration/run.py` from **agentquant-artifacts**
- Fast null sweep toward the issue’s **1,000-family** spec:  
  `python scripts/gate_power_study.py --null-families 1000` (also in agentquant-artifacts; slower)

## Prospective stub (#48 M3)

[prospective/PROTOCOL.md](../../prospective/PROTOCOL.md) and `python prospective/dry_run.py` (no yfinance).  
Workflow: `.github/workflows/prospective.yml` (`workflow_dispatch` only).

## Leakage starter (#48 M4)

`assert_equity_invariant_to_future_truncation()` in `src/backtest/runner.py` — five cut-date perturbation on equity paths (`tests/test_backtest.py`).

## Tracking (#48)

Full tick-list (done / partial / blocked): [ISSUE_48_STATUS.md](https://github.com/OnePunchMonk/agentquant-artifacts/blob/main/docs/ISSUE_48_STATUS.md) and [GATE_EVIDENCE_REPORT.md](https://github.com/OnePunchMonk/agentquant-artifacts/blob/main/docs/GATE_EVIDENCE_REPORT.md).

GPU autoresearch audit, live prospective nightly fetch, full leakage suite (`PointInTimeView`, mandatory Peek), and sandboxed code search remain open in [#48](https://github.com/OnePunchMonk/AgentQuant/issues/48).