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
