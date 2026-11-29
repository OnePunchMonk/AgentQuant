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

The short version:

- Each round looks at past results, suggests new ideas, and tests them on past market data.
- Everything is saved to memory, failures included.
- The next round starts from that memory.
- A separate sealed test, run once, checks the winner on data the loop never saw.

### High-level design

The AI proposes. Trusted code tests, remembers, and decides. Helper tools can advise, and the rules that guard the final test sit outside the agent.

![High-level design: market data, bounded research loop, memory layer, advisory sidecars, governance](docs/images/high_level_design.png)

### The whole system on one page

Every component, how they connect, and the known bugs and open questions, marked with colored dots.

![The whole system on one page](docs/images/system_on_one_page.png)

### Helper tools (sidecars) and the tool-call path

Helper tools return evidence or options. They never score a strategy, promote one, or touch the sealed holdout.

![Sidecar hierarchy and the tool-call path](docs/images/sidecars_and_tool_calls.png)

### Memory from model internals, and the promotion gate

How natural-language narratives of model activations can be stored as memory, and the bounded outer loop that may change the agent's prompts.

![NLA memory and the promotion gate for self-improvement](docs/images/nla_memory_and_gate.png)
