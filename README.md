# AgentQuant

**A research harness for testing whether an LLM agent gets better at choosing experiments, or just runs more of them.**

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
