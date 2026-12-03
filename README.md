# AgentQuant

**A trustworthy way to find out whether an AI research agent is actually improving, or just trying more things.**

## Where things live

This repo holds the code, tests, CI and the result files that CI checks. Everything else lives in a companion repo, **[agentquant-artifacts](https://github.com/OnePunchMonk/agentquant-artifacts)**:

| Looking for | Go to |
|---|---|
| Design docs, experiment write-ups, diagrams (including the images below) | [`agentquant-artifacts/docs`](https://github.com/OnePunchMonk/agentquant-artifacts/tree/main/docs) |
| Roadmap, design notes, changelog | [`agentquant-artifacts/notes`](https://github.com/OnePunchMonk/agentquant-artifacts/tree/main/notes) |
| Benchmark runners and their outputs | [`agentquant-artifacts/benchmarks`](https://github.com/OnePunchMonk/agentquant-artifacts/tree/main/benchmarks) and [`results`](https://github.com/OnePunchMonk/agentquant-artifacts/tree/main/results) |
| Streamlit dashboard, notebooks, screenshots | [`agentquant-artifacts/app`](https://github.com/OnePunchMonk/agentquant-artifacts/tree/main/app), `notebooks/`, `screenshots/` |

Benchmark write-ups added to this repo live in [`bench/`](bench/). Library code (`src/...`) stays here; the runners in agentquant-artifacts call the installed package.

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
