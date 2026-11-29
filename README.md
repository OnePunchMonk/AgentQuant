# AgentQuant

[![CI](https://github.com/OnePunchMonk/AgentQuant/actions/workflows/ci.yml/badge.svg)](https://github.com/OnePunchMonk/AgentQuant/actions/workflows/ci.yml)

**A research harness for testing whether an LLM agent gets better at choosing experiments, or just runs more of them.**

An agent proposes trading strategies, the harness backtests them, and every result, including failures, goes into a point-in-time memory that the next round reads. The evaluator, memory, and promotion gate are plain deterministic code. The model only proposes. Quantitative strategies are the first testbed.

> **Status:** the loop, memory, replay artifacts, and gate are implemented. A matched live-model comparison has **not** yet shown that evidence-conditioned search beats random search ([#31](https://github.com/OnePunchMonk/AgentQuant/issues/31)). Offline fixture runs tie because the fallback planner ignores prompt changes, so they test the wiring, not the effect of a model.

## Design guarantees

- **One evaluator.** Signals are lagged one bar, and costs are charged on turnover (defaults: 1 bp commission, 5 bp slippage, 5 bp market impact). Metrics include Sharpe, Sortino, Calmar, max drawdown, and a moving-block-bootstrap 5th-percentile Sharpe. The agent runner and the benchmark arms share this code.
- **Point-in-time memory.** Every trial carries a `data_end` date, and `recall(as_of)` returns only evidence visible at that date. Beliefs are computed at query time, not stored: each is weighted by regime similarity and recency (730-day half-life), penalized for in-sample selection, and shrunk by effective sample size. Every recall is logged for audit.
- **Failures are evidence.** Each proposal is stored with its outcome (`accepted`, `watch`, `rejected`) and failure mode. Failed configs reach the next round's prompt as "avoid" evidence in a token-budgeted memory pack.
- **Sealed holdout.** The trailing 20% of history is hidden from the search loop, scored once per run, and attached to the trial as out-of-sample evidence. Reading the final holdout is guarded by an atomic one-shot receipt, optionally claimed in the ledger first.
- **Search-aware promotion gate.** A paired max-T bootstrap runs over the whole trial family. Sharpe metrics also need a deflated-Sharpe hurdle. Every trial is counted in a hash-chained JSONL ledger.
- **Advisory tools cannot decide.** Retrieval, HyDE, idea-candidate, and RL-shadow tools return evidence or options only. They have no API to evaluate or promote a strategy or to read the holdout.
- **Replayable runs.** Run manifests hash the input data and config. Episode bundles carry hashes and metadata, never raw prices, so they are safe to share.

## What you can do with it

- **Run bounded research loops.** Analyze the regime (VIX percentile and 63-day momentum, e.g. `LowVol-Bull`), propose, backtest, reflect, retry up to a configured limit, then run the holdout once.
- **Compare search policies under equal budgets.** Six arms: `fixed`, `random_search`, `grid_search`, `frozen_agent`, `mutation_evidence`, and `mutation_random`, scored on chronological episode splits.
- **Swap the proposer.** Gemini, OpenAI, Claude, or LangChain planners, or an offline fallback planner that needs no API key.
- **Consolidate memory offline.** The dreamer backfills legacy tables, replays old trials on later data to attach out-of-sample evidence, and writes a note when a config's verdict flips.
- **Export and inspect.** `agentquant` provides `run`, `memory`, `dream`, `regime-card`, and `export-memo` commands for run logs, traces, episode bundles, and research memos.

## Architecture

### High-level design

The AI proposes. Trusted code tests, remembers, and decides. Helper tools can advise, and the rules that guard the final test sit outside the agent.

![High-level design: market data, bounded research loop, memory layer, advisory sidecars, governance](https://raw.githubusercontent.com/OnePunchMonk/agentquant-artifacts/main/docs/images/high_level_design.png)

### The whole system on one page

Every component, how they connect, and the known bugs and open questions, marked with colored dots.

![The whole system on one page](https://raw.githubusercontent.com/OnePunchMonk/agentquant-artifacts/main/docs/images/system_on_one_page.png)

### Helper tools (sidecars) and the tool-call path

Helper tools return evidence or options. They never score a strategy, promote one, or touch the sealed holdout.

![Sidecar hierarchy and the tool-call path](https://raw.githubusercontent.com/OnePunchMonk/agentquant-artifacts/main/docs/images/sidecars_and_tool_calls.png)

### Memory from model internals, and the promotion gate

How natural-language narratives of model activations can be stored as memory, and the bounded outer loop that may change the agent's prompts.

![NLA memory and the promotion gate for self-improvement](https://raw.githubusercontent.com/OnePunchMonk/agentquant-artifacts/main/docs/images/nla_memory_and_gate.png)
