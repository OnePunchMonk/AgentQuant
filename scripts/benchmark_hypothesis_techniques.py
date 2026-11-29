#!/usr/bin/env python3
"""Benchmark literature, HyDE, analytical, and ensemble hypothesis generators (#24).

Offline fixture: synthetic prices and the dated literature corpus in
src/agent/generators/corpus.py. Writes JSON to results/hypothesis_benchmark.json
and a Markdown summary to docs/HYPOTHESIS_AGENT_BENCHMARK.md.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_REGIMES = (
    "housing_credit_crisis",
    "LowVol-Bull",
    "inflation_rate_shock",
    "dotcom_bear",
    "volmageddon_2018",
    "range_bound_chop",
    "post_covid_recovery",
    "rate_hike_shock_2022",
    "midcycle_slowdown",
    "flash_crash_tail",
)
METHODS = ("literature", "hyde", "analytical", "ensemble")
STRATEGIES = ("momentum", "mean_reversion", "volatility")


def _prices(seed: int = 4, n: int = 1500) -> pd.DataFrame:
    idx = pd.bdate_range("2015-01-01", periods=n)
    close = 100 * np.exp(np.cumsum(np.random.default_rng(seed).normal(0.0003, 0.01, n)))
    return pd.DataFrame({"Close": close}, index=idx)


def _agent():
    from src.agent.generators import (
        AnalyticalGenerator,
        EnsembleGenerator,
        HydeGenerator,
        LiteratureGenerator,
        literature_corpus,
    )
    from src.agent.hyde_retrieval import HypothesisRequest
    from src.agent.hypothesis_agent import HypothesisAgent

    evidence = list(literature_corpus())
    literature = LiteratureGenerator(evidence)
    hyde = HydeGenerator()
    analytical = AnalyticalGenerator()
    ensemble = EnsembleGenerator((literature, hyde, analytical))
    return HypothesisAgent(
        {"literature": literature, "hyde": hyde, "analytical": analytical, "ensemble": ensemble},
        evidence,
    ), HypothesisRequest


def _signature(run) -> frozenset:
    return frozenset((c.strategy_type, tuple(sorted(c.params.items()))) for c in run.candidates)


def _score_run(run) -> dict[str, Any]:
    trains, holds = [], []
    for c in run.candidates:
        if c.evaluation_status != "evaluated" or not c.evaluation:
            continue
        trains.append(c.evaluation["train"]["sharpe"])
        hold = c.evaluation.get("holdout")
        if hold is not None:
            holds.append(hold["sharpe"])
    row: dict[str, Any] = {
        "n_candidates": len(run.candidates),
        "n_evaluated": sum(1 for c in run.candidates if c.evaluation_status == "evaluated"),
        "cost_units": run.cost_units,
    }
    if trains:
        row["train_mean_sharpe"] = statistics.fmean(trains)
    if holds:
        row["holdout_mean_sharpe"] = statistics.fmean(holds)
        row["generalization_gap"] = row.get("train_mean_sharpe", 0.0) - row["holdout_mean_sharpe"]
    return row


def run_benchmark(regimes: tuple[str, ...], seed: int) -> dict[str, Any]:
    agent, Request = _agent()
    prices = _prices(seed)
    train_start, train_end, holdout_end = prices.index[300], prices.index[800], prices.index[1000]
    as_of = str(train_end.date())

    rows: list[dict[str, Any]] = []
    baseline_signatures: dict[str, frozenset] = {}

    for regime in regimes:
        for method in METHODS:
            started = time.perf_counter()
            run = agent.run(method, Request(regime, STRATEGIES, as_of, max_hypotheses=4, max_evidence=8))
            evaluated = agent.evaluate(
                run, prices, train_start=train_start, train_end=train_end, holdout_end=holdout_end,
            )
            metrics = _score_run(evaluated)
            sig = _signature(evaluated)
            if method == "analytical" and regime not in baseline_signatures:
                baseline_signatures[regime] = sig
            baseline = baseline_signatures.get(regime, frozenset())
            novelty = 1.0 - (len(sig & baseline) / len(sig)) if sig else 0.0
            metrics.update({
                "regime": regime,
                "method": method,
                "discovery_rate": novelty,
                "wall_time_s": round(time.perf_counter() - started, 4),
            })
            rows.append(metrics)

    by_method: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_method[row["method"]].append(row)

    summary = {}
    for method, group in by_method.items():
        sharpe = [g["holdout_mean_sharpe"] for g in group if "holdout_mean_sharpe" in g]
        gaps = [g["generalization_gap"] for g in group if "generalization_gap" in g]
        discovery = [g["discovery_rate"] for g in group]
        summary[method] = {
            "regimes": len(group),
            "avg_holdout_sharpe": statistics.fmean(sharpe) if sharpe else None,
            "avg_generalization_gap": statistics.fmean(gaps) if gaps else None,
            "avg_discovery_rate": statistics.fmean(discovery) if discovery else None,
            "avg_wall_time_s": statistics.fmean(g["wall_time_s"] for g in group),
        }

    winners: dict[str, str] = {}
    for regime in regimes:
        subset = [r for r in rows if r["regime"] == regime and "holdout_mean_sharpe" in r]
        if subset:
            winners[regime] = max(subset, key=lambda r: r["holdout_mean_sharpe"])["method"]

    return {
        "evidence_tier": "fixture_demo",
        "price_seed": seed,
        "regimes": list(regimes),
        "methods": list(METHODS),
        "rows": rows,
        "summary_by_method": summary,
        "winner_by_regime": winners,
        "command": "python scripts/benchmark_hypothesis_techniques.py",
    }


def _render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Hypothesis agent technique benchmark",
        "",
        "Offline fixture over the dated literature corpus and synthetic OHLCV. "
        "This measures **candidate ranking on train/holdout splits**, not trading claims.",
        "",
        f"Evidence tier: `{report['evidence_tier']}`. Reproduce: `{report['command']}`.",
        "",
        "## Summary by method",
        "",
        "| Method | Avg holdout Sharpe | Avg gen. gap | Avg discovery rate | Avg wall time (s) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for method in METHODS:
        s = report["summary_by_method"].get(method, {})
        lines.append(
            f"| {method} | {s.get('avg_holdout_sharpe')} | {s.get('avg_generalization_gap')} "
            f"| {s.get('avg_discovery_rate')} | {s.get('avg_wall_time_s')} |"
        )
    lines += ["", "## Winner per regime (holdout Sharpe)", ""]
    for regime, winner in report["winner_by_regime"].items():
        lines.append(f"- **{regime}**: `{winner}`")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=4)
    parser.add_argument("--regimes", nargs="*", default=list(DEFAULT_REGIMES))
    parser.add_argument("--json-out", type=Path, default=ROOT / "results" / "hypothesis_benchmark.json")
    parser.add_argument("--md-out", type=Path, default=ROOT / "docs" / "HYPOTHESIS_AGENT_BENCHMARK.md")
    args = parser.parse_args()

    report = run_benchmark(tuple(args.regimes), args.seed)
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.md_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    args.md_out.write_text(_render_markdown(report), encoding="utf-8")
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
