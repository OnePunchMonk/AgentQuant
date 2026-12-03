"""Command line interface for AgentQuant."""

import argparse
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import yaml
from pydantic import BaseModel

from src.agent.agent_graph import run_agent
from src.agent.memory_layer import AgenticMemoryLayer
from src.agent.reporting import render_comparison_table, render_regime_card
from src.agent.swarm import run_swarm
from src.agent.trace import TraceRecorder
from src.data.ingest import fetch_ohlcv_data
from src.utils.config import config
from src.utils.logging import setup_logging


def _print_table(rows: List[Dict[str, Any]]) -> None:
    if not rows:
        print("No records found.")
        return
    df = pd.DataFrame(rows)
    try:
        print(df.to_markdown(index=False, floatfmt=".3f"))
    except Exception:
        print(df.to_string(index=False))


def _resolve_config_path(path: str) -> Any:
    """Walk a dotted config path (e.g. llm.base_url) on the live config object."""
    obj: Any = config
    for part in path.split("."):
        if isinstance(obj, BaseModel):
            if part not in type(obj).model_fields:
                raise SystemExit(f"Unknown config key: {path}")
            obj = getattr(obj, part)
        else:
            raise SystemExit(f"Config key is a table leaf, not a section: {path}")
    return obj


def _format_scalar(value: Any) -> str:
    """Render a python scalar as a YAML value for config.yaml."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    escaped = str(value).replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _config_set_value(path: str, raw_value: str, config_file: Optional[str] = None) -> None:
    """Update one dotted key (one or two segments) in config.yaml.

    Performs a targeted, comment-preserving line edit instead of a full YAML
    rewrite, so the explanatory comments in config.yaml survive.
    """
    if config_file is None:
        config_file = str(Path(__file__).resolve().parent.parent / "config.yaml")
    parts = path.split(".")
    if len(parts) == 0 or len(parts) > 2 or not all(parts):
        raise SystemExit("config set supports one or two path segments, e.g. llm.base_url")

    value = yaml.safe_load(raw_value)
    section, child = parts[0], (parts[1] if len(parts) == 2 else None)
    section_re = re.compile(rf"^{re.escape(section)}\s*:")
    child_re = re.compile(rf"^(\s+){re.escape(child)}\s*:") if child else None

    lines = Path(config_file).read_text().splitlines()
    section_idx = next((i for i, line in enumerate(lines) if section_re.match(line)), None)

    if child is None:
        if section_idx is None:
            lines.append(f"{section}: {_format_scalar(value)}")
        else:
            lines[section_idx] = f"{section}: {_format_scalar(value)}"
    else:
        if section_idx is None:
            # Section does not exist yet: append it at the end of the file.
            lines.append("")
            lines.append(f"{section}:")
            lines.append(f"  {child}: {_format_scalar(value)}")
        else:
            # Scan the section block (ends at the next top-level key or EOF).
            indent = "  "
            insert_at = len(lines)
            found = False
            for i in range(section_idx + 1, len(lines)):
                line = lines[i]
                if line and not line[0].isspace():
                    insert_at = i
                    break
                match = child_re.match(line) if child_re else None
                if match:
                    lines[i] = f"{match.group(1)}{child}: {_format_scalar(value)}"
                    found = True
                    break
                if line.strip() and not line.lstrip().startswith("#"):
                    indent = re.match(r"^(\s+)", line).group(1)  # type: ignore[union-attr]
            if not found:
                lines.insert(insert_at, f"{indent}{child}: {_format_scalar(value)}")

    Path(config_file).write_text("\n".join(lines) + "\n")


def _config_command(args: argparse.Namespace) -> int:
    if args.action == "show":
        base_url = os.getenv("AGENTQUANT_LLM_BASE_URL") or config.llm.base_url or "(provider default)"
        print(f"provider={config.llm.provider}")
        print(f"model={config.llm.model}")
        print(f"base_url={base_url}")
        print(f"api_key_env={config.llm.api_key_env}")
        print(f"holdout_fraction={config.agent.holdout_fraction}")
        print(f"selection={config.agent.selection}")
        print(f"memory.mode={config.memory.mode}")
        return 0

    if not args.key:
        raise SystemExit(f"agentquant config {args.action} requires a key, e.g. llm.provider")
    if args.action == "get":
        value = _resolve_config_path(args.key)
        if isinstance(value, BaseModel):
            print(yaml.safe_dump(value.model_dump(mode="json"), sort_keys=True).strip())
        else:
            print(value)
        return 0

    # set
    if args.value is None:
        raise SystemExit("agentquant config set requires a value, e.g. agentquant config set llm.provider openai")
    _config_set_value(args.key, args.value, args.file)
    print(f"Set {args.key} = {args.value} in config.yaml (applies to new runs).")
    return 0


def _unified_memory_command(args: argparse.Namespace) -> int:
    from src.memory import MemoryQuery, MemoryService

    service = MemoryService(mode="read")
    if args.stats:
        _print_table([service.stats()])
        return 0
    if args.trials:
        rows = []
        for t in service.list_trials(strategy_type=args.strategy, asset=args.asset, limit=args.limit):
            rows.append({
                "Trial": t.trial_id[:8], "Run": t.run_id, "Asset": t.asset, "Strategy": t.strategy_type,
                "Params": t.params, "Regime": t.regime_label, "Data End": t.data_end,
                "IS Sharpe": t.is_sharpe, "OOS Sharpe": t.oos_sharpe, "OOS Src": t.oos_source,
                "Outcome": t.outcome, "Failure": t.failure_mode, "Source": t.source,
            })
        _print_table(rows)
        return 0
    strategies = [args.strategy] if args.strategy else [s.name for s in config.strategies] or ["momentum"]
    query = MemoryQuery(
        as_of=args.as_of,
        strategy_types=tuple(strategies),
        asset=args.asset or None,
        regime_label=args.regime,
        k_beliefs=args.limit,
        min_acceptable_sharpe=config.agent.min_acceptable_sharpe,
    )
    if args.prompt:
        print(service.recall(query).to_prompt())
        return 0
    rows = []
    for b in service.beliefs(query)[: args.limit]:
        rows.append({
            "Belief": b.short_id, "Verdict": b.verdict, "Strategy": b.strategy_type, "Asset": b.asset,
            "Params": b.params, "n": b.n_trials, "n OOS": b.n_oos, "IS": b.is_mean, "OOS": b.oos_mean,
            "Evidence": b.evidence, "Shrunk": b.shrunk, "Last Data": b.last_data_end,
        })
    _print_table(rows)
    return 0


def _dream_command(args: argparse.Namespace) -> int:
    import json

    from src.memory import MemoryService
    from src.memory.dream import Dreamer

    setup_logging(config.log_level)
    dreamer = Dreamer(
        MemoryService(mode="read_write"),
        max_replays=args.max_replays,
    )
    if args.watch:
        interval = args.interval or config.memory.dream.interval_seconds
        dreamer.watch(interval_seconds=interval, max_cycles=args.max_cycles)
        return 0
    report = dreamer.run_once()
    print(json.dumps(report.to_dict(), indent=2))
    return 1 if report.errors else 0


def _memory_command(args: argparse.Namespace) -> int:
    if args.beliefs or args.trials or args.stats or args.prompt:
        return _unified_memory_command(args)
    layer = AgenticMemoryLayer()
    if args.patterns:
        patterns = layer.extract_patterns(
            regime=args.regime or "",
            strategy_types=[args.strategy] if args.strategy else None,
            limit=args.limit,
        )
        if not patterns:
            print("No memory patterns found.")
            return 0
        for pattern in patterns:
            print(f"- {pattern.to_sentence()}")
        return 0

    if args.export == "markdown":
        print(
            layer.render_markdown(
                regime=args.regime or "",
                strategy_type=args.strategy or "",
                limit=args.limit,
            )
        )
        return 0

    rows = []
    for row in layer.summary_rows(args.regime or "", args.strategy or "", limit=args.limit):
        rows.append({
            "Regime": row["regime"],
            "Strategy": row["strategy_type"],
            "Runs": row["runs"],
            "Avg Sharpe": row["avg_sharpe"],
            "Best Sharpe": row["best_sharpe"],
            "Avg Return": row["avg_return"],
            "Avg DD": row["avg_drawdown"],
            "Last Seen": str(row["last_seen"])[:10],
        })
    _print_table(rows)
    return 0


def _run_command(args: argparse.Namespace) -> int:
    setup_logging(config.log_level)
    ohlcv_data = fetch_ohlcv_data(
        ticker=args.ticker if args.ticker else None,
        start_date=args.start,
        end_date=args.end,
    )
    if args.ticker and config.vix_ticker not in ohlcv_data:
        ohlcv_data.update(fetch_ohlcv_data(ticker=config.vix_ticker, start_date=args.start, end_date=args.end))

    assets = [args.ticker or config.reference_asset]
    trace = TraceRecorder(live=args.trace)

    if args.swarm:
        result = run_swarm(
            ohlcv_data=ohlcv_data,
            assets=assets,
            strategy_types=args.strategies or None,
        )
        print(result.summary())
        if result.full_ranking:
            normalized = [
                {
                    **row,
                    "sharpe": row.get("mean_sharpe", 0.0),
                    "total_return": row.get("mean_return", 0.0),
                    "max_drawdown": row.get("worst_drawdown", 0.0),
                    "generation_method": "swarm",
                }
                for row in result.full_ranking
            ]
            print()
            print(render_comparison_table(normalized))
        return 0

    strategy_type = args.strategy or (config.strategies[0].name if config.strategies else "momentum")
    state = run_agent(
        ohlcv_data=ohlcv_data,
        strategy_type=strategy_type,
        asset=assets[0],
        max_iterations=args.max_iterations,
        trace=trace if args.trace else None,
    )
    print(render_regime_card(state))
    print()
    print(render_comparison_table(state.get("results", [])))
    return 0


def _regime_card_command(args: argparse.Namespace) -> int:
    layer = AgenticMemoryLayer()
    runs = layer.recent_runs(limit=1)
    if not runs:
        print("No completed run found in strategy memory.")
        return 0
    latest = runs[0]
    card_state = {
        "regime_label": latest.regime,
        "regime_confidence": latest.confidence,
        "strategy_type": latest.strategy_type,
        "best_result": {
            "strategy_type": latest.strategy_type,
            "params": latest.params,
            "sharpe": latest.sharpe,
            "total_return": latest.total_return,
            "max_drawdown": latest.max_drawdown,
            "reasoning": latest.reasoning,
        },
    }
    print(render_regime_card(card_state))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="agentquant", description="AgentQuant research CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Run the research agent")
    run_parser.add_argument("--ticker", default="", help="Single ticker to research, default SPY")
    run_parser.add_argument("--start", default=None, help="Start date, YYYY-MM-DD")
    run_parser.add_argument("--end", default=None, help="End date, YYYY-MM-DD")
    run_parser.add_argument("--strategy", default="", help="Single-agent strategy type")
    run_parser.add_argument("--strategies", nargs="*", help="Swarm strategy specialists")
    run_parser.add_argument("--max-iterations", type=int, default=None)
    run_parser.add_argument("--trace", action="store_true", help="Show live hypothesis/backtest/reflection trace")
    run_parser.add_argument("--swarm", action="store_true", help="Run the multi-agent swarm")
    run_parser.set_defaults(func=_run_command)

    memory_parser = subparsers.add_parser("memory", help="Browse agentic strategy memory")
    memory_parser.add_argument("--regime", default="")
    memory_parser.add_argument("--strategy", default="")
    memory_parser.add_argument("--limit", type=int, default=25)
    memory_parser.add_argument("--patterns", action="store_true", help="Show learned strategy patterns")
    memory_parser.add_argument("--export", choices=["table", "markdown"], default="table")
    memory_parser.add_argument("--beliefs", action="store_true",
                               help="Show evidence-weighted beliefs from the unified memory layer")
    memory_parser.add_argument("--trials", action="store_true", help="Show raw trials (episodic memory)")
    memory_parser.add_argument("--stats", action="store_true", help="Show unified memory row counts")
    memory_parser.add_argument("--prompt", action="store_true",
                               help="Print the memory block an agent would receive")
    memory_parser.add_argument("--asset", default="")
    memory_parser.add_argument("--as-of", default=None,
                               help="Only use evidence available on this market date (YYYY-MM-DD)")
    memory_parser.set_defaults(func=_memory_command)

    dream_parser = subparsers.add_parser(
        "dream", help="Offline memory consolidation (replay, consolidate, prune); run as a sidecar with --watch")
    dream_parser.add_argument("--watch", action="store_true", help="Run forever, one cycle per interval")
    dream_parser.add_argument("--interval", type=float, default=None,
                              help="Seconds between cycles (default: memory.dream.interval_seconds)")
    dream_parser.add_argument("--max-cycles", type=int, default=None, help="Stop after N cycles (with --watch)")
    dream_parser.add_argument("--max-replays", type=int, default=None,
                              help="Trials replayed out-of-sample per cycle (default: memory.dream.max_replays)")
    dream_parser.set_defaults(func=_dream_command)

    card_parser = subparsers.add_parser("regime-card", help="Render the latest stored regime card")
    card_parser.set_defaults(func=_regime_card_command)

    config_parser = subparsers.add_parser(
        "config", help="View or change configuration (config.yaml); e.g. llm.provider, llm.base_url, llm.model")
    config_parser.add_argument("action", choices=["get", "set", "show"],
                               help="show: print effective settings; get KEY; set KEY VALUE")
    config_parser.add_argument("key", nargs="?", default=None,
                               help="Dotted config key, e.g. llm.provider or log_level")
    config_parser.add_argument("value", nargs="?", default=None, help="New value (for set)")
    config_parser.add_argument("--file", default=None,
                               help="Config file to edit (default: the repo's config.yaml)")
    config_parser.set_defaults(func=_config_command)

    export_parser = subparsers.add_parser(
        "export-memo",
        help="Run/replay P2 episodes and export research memos + bundles",
    )
    export_parser.set_defaults(func=_export_memo_command)

    return parser


def _export_memo_command(_args: argparse.Namespace) -> int:
    """Delegate to export_memo CLI (re-parse argv so subcommand flags work)."""
    import sys

    from src.agent.export_memo import main as export_main

    # argv is like: agentquant export-memo --episodes 4
    tail = sys.argv[2:] if len(sys.argv) > 2 and sys.argv[1] == "export-memo" else []
    return export_main(tail)


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
