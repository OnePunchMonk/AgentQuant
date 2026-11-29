# P3 research workspace (issue #28)

One command runs a **bounded self-improvement episode** on synthetic data and writes inspectable artifacts:

| Output | Location |
| --- | --- |
| Episode bundle (replay without re-run) | `.agentquant/episode_bundles/<run_id>.json` |
| Markdown memo | `.agentquant/research_memos/<run_id>.md` |
| Self-contained HTML | `.agentquant/research_memos/<run_id>.html` |
| Structured JSON | `.agentquant/research_memos/<run_id>_memo.json` |

## Run a full episode

```bash
python scripts/export_research_memo.py --episodes 4
```

Faster smoke:

```bash
python scripts/export_research_memo.py --episodes 4 --n-mutations 1 --seeds 1
```

Live planner (Haiku / your keys — billed to your pool):

```bash
AGENTQUANT_OFFLINE=0 python scripts/export_research_memo.py --episodes 4 --live
```

## Replay without re-executing the agent

```bash
python scripts/export_research_memo.py --replay .agentquant/episode_bundles/<run_id>.json
```

## What you can inspect

The memo has seven sections (hypothesis → evidence → experiment → promotion → policy change → holdout result → rejected candidates). Rejected mutations include one-line reasons via `src/agent/episode_report.py`.

Evidence tier defaults to `fixture_demo` — suitable for README links, not performance claims.