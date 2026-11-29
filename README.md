# AgentQuant

[![CI](https://github.com/OnePunchMonk/AgentQuant/actions/workflows/ci.yml/badge.svg)](https://github.com/OnePunchMonk/AgentQuant/actions/workflows/ci.yml)

**An AI research assistant that remembers what failed.**

AgentQuant lets an AI agent propose trading-strategy ideas, test them on past data, and learn from the results. It keeps the failures too, so you can see what was tried and compare different search methods.

> **Honest status:** The system runs end to end. We have not yet shown that the AI picks better ideas than random guessing. See [Limitations](#limitations).

## Why it's different

- **Failures are kept.** Most tools save only winners. Here every attempt is stored, so the agent learns from mistakes.
- **No peeking at the future.** Memory only shows what was known at the time. This avoids fake results from future data.
- **Fair comparisons.** Built-in baselines (random, grid, frozen, and more) run under the same budget, so you can tell if the AI actually helps.
- **Every run can be replayed.** Traces, manifests, and memos can be exported and inspected.
- **Free to try.** The demo runs offline on synthetic data. No API key needed.

## What it does

- Runs short research loops: propose, test, learn, repeat.
- Stores trials and notes with their sources.
- Compares search methods side by side.
- Exports run logs and research memos.
- Uses a separate gate to check candidates on held-back data (optional).

## How it works

![One research round: look at past results, suggest ideas, test them, learn from the results, repeat](docs/images/research_loop.svg)

- Each round reads past results and suggests new ideas.
- Each idea is tested on past market data.
- Everything is saved to memory, failures included.
- The next round starts from that memory.

## Quick start

Requires Python 3.10+.

```bash
git clone https://github.com/OnePunchMonk/AgentQuant.git
cd AgentQuant
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m src.demo
```

The demo runs up to three rounds and saves the results to `results/demo_run.json`. You can read a [sample report](https://github.com/OnePunchMonk/agentquant-artifacts/tree/main/onboarding). The data is synthetic, so it is not a real trading benchmark.

Useful commands:

- `agentquant --help`: see all commands.
- `python -m pip install -e ".[dev]"`: install developer tools.

Optional add-ons (`llm`, `data`, `backtest`, `regime`) are listed in [pyproject.toml](pyproject.toml). For features that call AI services, copy `.env.example` to `.env` and add your keys.

## Where things live

| Folder | What's inside |
| --- | --- |
| `src/agent/` | The research loop and search methods |
| `src/memory/` | Stored trials, notes, and retrieval |
| `src/gate/` | Checks for promoting a candidate |
| `src/backtest/`, `src/strategies/` | Testing engine and trading strategies |
| `src/features/`, `src/data/`, `src/research/` | Market features and data loading |

Design docs, notebooks, dashboard, and experiment scripts live in [agentquant-artifacts](https://github.com/OnePunchMonk/agentquant-artifacts).

## Results so far

- **Demo results (synthetic data, free to run):** the AI-driven methods and the random and grid baselines finished close together. The fixed baseline did worst. The fixture is a fairness check, not a market claim. Full table and raw data are in [agentquant-artifacts](https://github.com/OnePunchMonk/agentquant-artifacts/blob/main/docs/OUT_OF_SAMPLE_HEADLINE.md).
- **Faster memory lookup:** on 400 synthetic trials, lookup dropped from 206 ms to 2.5 ms (local CPU only, excludes AI calls). Details in [agentquant-artifacts](https://github.com/OnePunchMonk/agentquant-artifacts/blob/main/optimizations/sidecar_graph_retrieval/README.md).

## Limitations

- Not yet shown that AI-guided search beats random search on real data. Tracked in [#31](https://github.com/OnePunchMonk/AgentQuant/issues/31).
- The real-market test (2015–2025) is planned but needs paid AI access and a budget cap first.
- Synthetic results test the wiring, not market performance.

## Next steps

Active work is tracked in issues [#51](https://github.com/OnePunchMonk/AgentQuant/issues/51), [#52](https://github.com/OnePunchMonk/AgentQuant/issues/52), [#53](https://github.com/OnePunchMonk/AgentQuant/issues/53), and [#54](https://github.com/OnePunchMonk/AgentQuant/issues/54).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

[MIT](LICENSE)
