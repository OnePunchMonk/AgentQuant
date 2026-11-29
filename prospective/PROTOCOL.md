# Prospective evaluation protocol (#48 M3)

**Status:** stub — dry-run only. No yfinance fetch or live market data until the owner sets a cost and data policy.

## Purpose

Public, timestamped forecasts of harness performance **before** the measurement window closes. Grades use `src.gate.prospective` (interval score, Brier on excess sign). README performance claims for adaptive search should eventually cite only this ledger.

## Ledger

- Path: `prospective/ledger.jsonl` (hash-chained JSONL via `src.gate.Ledger`).
- Entry types: `commit` (immutable forecast before first trading day of window), `reveal` (realized net Sharpe and SPY excess after horizon).
- Each `commit` must include `git_commit` (public SHA), `harness_config_hash`, `code_hash`, `start_date`, `horizon` (20 or 60 sessions), `sharpe_interval`, `excess_sign_prob`, `universe`, `claim`.
- `validate_commitment()` enforces `start_date` strictly after the public commit UTC calendar day.

## Workflow (target)

| Step | Production | Stub today |
| --- | --- | --- |
| Weekday 22:40 UTC job | `.github/workflows/prospective.yml` | `workflow_dispatch` dry-run only |
| Price fetch | yfinance + parquet cache, no imputation | skipped |
| Commit append | before next session open | synthetic in `dry_run.py` |
| Reveal append | after horizon | synthetic realized metrics |
| Leaderboard | `prospective/LEADERBOARD.md` | regenerated in dry-run |

## Harnesses (target)

At least three weekly commitments each for: frozen agent, grid search, incumbent policy. **Not started.**

## Acceptance (issue #48)

- 10 consecutive trading-day workflow executions — **open**
- Tamper / backdating tests — partial via `validate_commitment` unit tests + ledger integrity tests
- ≥60 graded commitments — **open** (requires calendar time)
- README claims from ledger only — **open**

Run locally (no network):

```bash
python prospective/dry_run.py
```