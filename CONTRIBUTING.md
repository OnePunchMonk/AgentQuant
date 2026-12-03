# Contributing

Thanks for helping improve AgentQuant. For large changes, open an issue first to discuss the approach.

## Setup

Follow the [offline Quick start in the README](README.md#quick-start) to create an environment and install the base package. For development checks, install the development extra:

```bash
python -m pip install -e ".[dev]"
```

## Repo split

- **This repo (`AgentQuant`)** — `src/`, `tests/`, CI, and installable package only. No top-level `scripts/`; benchmark and export runners live in [agentquant-artifacts](https://github.com/OnePunchMonk/agentquant-artifacts) under `scripts/` and `benchmarks/`.
- **Artifacts** — docs, dashboards, experiment outputs, and scripts that call the installed package.
- **Package CLI** — `agentquant export-memo` (and `agentquant-export-memo`) for P3 bundles/memos; list/compare are JSON-first helpers. `agentquant config get|set|show` reads and edits configuration (e.g. `agentquant config set llm.base_url http://localhost:11434/v1`).

The offline demo and tests do not require API keys. Install the optional `llm` extra only when working on provider-backed features; credentials are still optional for the offline workflow. Never commit keys or `.env` files.

For a compact example of the complete offline research decision, see the [versioned sample report and raw run artifacts](https://github.com/OnePunchMonk/agentquant-artifacts/tree/main/onboarding).

## Before opening a pull request

- Keep changes focused and explain the problem and approach.
- Add or update tests for changed behavior.
- Update the relevant documentation and changelog ([agentquant-artifacts](https://github.com/OnePunchMonk/agentquant-artifacts/blob/main/notes/CHANGELOG.md)) for user-facing changes.
- Run the checks used by CI:

```bash
ruff check src/ tests/
pytest tests/ -v --tb=short --cov=src
```

CI also runs a base install and offline demo, package checks, and harness validation. Mypy runs as a non-blocking check. See [the workflow](.github/workflows/ci.yml) for the full list.

Use type hints and concise docstrings where they help explain the code. Be respectful, help others learn, and assume good intent.
