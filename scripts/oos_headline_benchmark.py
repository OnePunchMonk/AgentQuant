#!/usr/bin/env python3
"""Matched-arm sealed-holdout benchmark for README headline evidence (#42).

Uses synthetic episode splits (no network, no API keys). Publishes mean
holdout net return per arm across chronological episodes and seeds.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_SEEDS = (1, 2, 3, 4, 5)


def _episodes(ohlcv_seed: int, n_episodes: int = 4):
    from src.agent.episode_splits import DEFAULT_COST_BPS, build_episodes, synthetic_ohlcv

    ohlcv = synthetic_ohlcv(ohlcv_seed)
    return ohlcv, build_episodes(ohlcv, "SIM", n_episodes=n_episodes), DEFAULT_COST_BPS


def _run_arms(ohlcv, episodes, cost_bps: float, seeds: tuple[int, ...]) -> list[dict]:
    from src.agent.harness_config import harness_v1_base
    from src.agent.search_arms import (
        derive_structured_failure,
        run_fixed_arm,
        run_frozen_agent_arm,
        run_grid_search_arm,
        run_mutation_agent_arm,
        run_random_search_arm,
    )

    rows: list[dict] = []
    runners: dict[str, Callable] = {
        "fixed": lambda ep, seed: run_fixed_arm(ohlcv, ep, seed, cost_bps),
        "random_search": lambda ep, seed: run_random_search_arm(ohlcv, ep, seed, cost_bps),
        "grid_search": lambda ep, seed: run_grid_search_arm(ohlcv, ep, seed, cost_bps),
        "frozen_agent": lambda ep, seed: run_frozen_agent_arm(ohlcv, ep, seed, cost_bps, max_iterations=2),
    }

    for arm in runners:
        for seed in seeds:
            for ep in episodes:
                result = runners[arm](ep, seed)
                rows.append({
                    "arm": arm,
                    "seed": seed,
                    "episode_id": ep.episode_id,
                    "holdout_net_return": result.holdout_net_return,
                    "status": result.status,
                    "n_candidates": len(result.candidates),
                    "tool_calls": result.tool_calls,
                    "wall_time_s": result.wall_time_s,
                })

    for seed in seeds:
        incumbent = harness_v1_base()
        prior = None
        for ep in episodes:
            result, _, child = run_mutation_agent_arm(
                ohlcv, ep, seed, cost_bps, incumbent, prior, "evidence_conditioned",
                max_iterations=2,
            )
            rows.append({
                "arm": "mutation_evidence",
                "seed": seed,
                "episode_id": ep.episode_id,
                "holdout_net_return": result.holdout_net_return,
                "status": result.status,
                "n_candidates": len(result.candidates),
                "tool_calls": result.tool_calls,
                "wall_time_s": result.wall_time_s,
            })
            prior, incumbent = result, child

    for seed in seeds:
        incumbent = harness_v1_base()
        prior = None
        for ep in episodes:
            _ = derive_structured_failure(prior)
            result, _, child = run_mutation_agent_arm(
                ohlcv, ep, seed, cost_bps, incumbent, prior, "random",
                max_iterations=2,
            )
            rows.append({
                "arm": "mutation_random",
                "seed": seed,
                "episode_id": ep.episode_id,
                "holdout_net_return": result.holdout_net_return,
                "status": result.status,
                "n_candidates": len(result.candidates),
                "tool_calls": result.tool_calls,
                "wall_time_s": result.wall_time_s,
            })
            prior, incumbent = result, child

    return rows


def _summarize(rows: list[dict]) -> dict:
    by_arm: dict[str, list[float]] = defaultdict(list)
    costs: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        if row["status"] != "ok":
            continue
        try:
            by_arm[row["arm"]].append(float(row["holdout_net_return"]))
        except (TypeError, ValueError):
            continue
        costs[row["arm"]].append(float(row["wall_time_s"]))
    summary = {}
    for arm, values in by_arm.items():
        summary[arm] = {
            "n_graded": len(values),
            "mean_holdout_net_return": statistics.fmean(values) if values else None,
            "stdev_holdout_net_return": statistics.pstdev(values) if len(values) > 1 else 0.0,
            "mean_wall_time_s": statistics.fmean(costs[arm]) if costs.get(arm) else None,
        }
    return summary


def _render_md(report: dict) -> str:
    lines = [
        "# Out-of-sample headline benchmark (fixture)",
        "",
        "Synthetic chronological episodes with sealed holdout grading. "
        "Arms share proposal/backtest budgets via the existing `search_arms` implementations "
        "(offline `FallbackPlanner`, zero API cost).",
        "",
        f"Reproduce: `{report['command']}`. Evidence tier: `{report['evidence_tier']}`.",
        "",
        "| Arm | Graded cells | Mean holdout net return | Stdev | Mean wall time (s) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for arm in sorted(report["summary"].keys()):
        s = report["summary"][arm]
        lines.append(
            f"| {arm} | {s['n_graded']} | {s['mean_holdout_net_return']} "
            f"| {s['stdev_holdout_net_return']} | {s['mean_wall_time_s']} |"
        )
    lines += [
        "",
        "Interpretation: this table is a **wiring and fairness check**, not evidence that "
        "adaptive search beats frozen controls on real markets. A credible tie here is expected "
        "offline because the `FallbackPlanner` ignores prompt mutations (#42 / #28 notes).",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ohlcv-seed", type=int, default=7)
    parser.add_argument("--seeds", type=int, nargs="*", default=list(DEFAULT_SEEDS))
    parser.add_argument("--episodes", type=int, default=4)
    parser.add_argument("--json-out", type=Path, default=ROOT / "results" / "oos_headline_benchmark.json")
    parser.add_argument("--md-out", type=Path, default=ROOT / "docs" / "OUT_OF_SAMPLE_HEADLINE.md")
    args = parser.parse_args()

    ohlcv, episodes, cost_bps = _episodes(args.ohlcv_seed, n_episodes=args.episodes)
    rows = _run_arms(ohlcv, episodes, cost_bps, tuple(args.seeds))
    report = {
        "evidence_tier": "fixture_demo",
        "ohlcv_seed": args.ohlcv_seed,
        "seeds": list(args.seeds),
        "n_episodes": len(episodes),
        "cost_bps": cost_bps,
        "rows": rows,
        "summary": _summarize(rows),
        "command": "python scripts/oos_headline_benchmark.py",
    }
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.md_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    args.md_out.write_text(_render_md(report), encoding="utf-8")
    def _label(path: Path) -> str:
        try:
            return str(path.relative_to(ROOT))
        except ValueError:
            return str(path)

    print(f"Wrote {_label(args.json_out)}")
    print(f"Wrote {_label(args.md_out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
