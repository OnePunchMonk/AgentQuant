#!/usr/bin/env python3
"""Estimate gate power for Sharpe improvements (#48 milestone 1 table)."""

from __future__ import annotations

import argparse
import json
import random
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _simulate_trial(seed: int, edge_se: float, n_paired_seeds: int, n_obs: int, n_bootstrap: int):
    rng = random.Random(seed)
    baseline = 0.10
    edge = edge_se * 0.03  # Sharpe points above incumbent (synthetic, not market calibrated)
    candidate = baseline + edge
    incumbent_scores = [baseline + rng.gauss(0, 0.01) for _ in range(n_paired_seeds)]
    candidate_scores = [candidate + rng.gauss(0, 0.01) for _ in range(n_paired_seeds)]
    noise_trials = 6
    family = [incumbent_scores, candidate_scores]
    for _ in range(noise_trials):
        family.append([baseline + rng.gauss(0, 0.02) for _ in range(n_paired_seeds)])

    from src.gate import Gate, Ledger

    with tempfile.TemporaryDirectory() as tmp:
        ledger = Ledger(Path(tmp) / "ledger.jsonl")
        names = ["incumbent", "candidate"] + [f"noise{i}" for i in range(noise_trials)]
        for name, scores in zip(names, family):
            with ledger.trial(config={"name": name}, family="sim", metric="validation_net_return", trial_id=name) as t:
                t.record(scores=scores)
        decision = Gate(ledger, family="sim", metric="validation_net_return", n_bootstrap=n_bootstrap).evaluate(
            "candidate",
            "incumbent",
            protected_candidate=candidate,
            protected_incumbent=baseline,
        )
        return decision.outcome == "promote"


def run_study(edges: tuple[float, ...], seed_counts: tuple[int, ...], *, n_bootstrap: int, repeats: int) -> dict:
    table: dict[str, dict[str, float]] = {}
    n_obs = 120
    for edge in edges:
        row: dict[str, float] = {}
        for n_seeds in seed_counts:
            hits = sum(
                _simulate_trial(
                    seed=10_000 * int(edge * 10) + n_seeds + rep,
                    edge_se=edge,
                    n_paired_seeds=n_seeds,
                    n_obs=n_obs,
                    n_bootstrap=n_bootstrap,
                )
                for rep in range(repeats)
            )
            row[str(n_seeds)] = hits / repeats
        table[str(edge)] = row
    return {
        "edges_standard_errors": list(edges),
        "seed_replicates_per_cell": list(seed_counts),
        "n_bootstrap": n_bootstrap,
        "simulation_repeats": repeats,
        "power": table,
        "command": "python scripts/gate_power_study.py",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap", type=int, default=1999, help="Bootstrap draws (min 999 for Gate).")
    parser.add_argument("--repeats", type=int, default=40)
    parser.add_argument("--json-out", type=Path, default=ROOT / "results" / "gate_power_study.json")
    args = parser.parse_args()

    report = run_study((0.5, 1.0, 2.0), (3, 5, 10), n_bootstrap=max(999, args.bootstrap), repeats=args.repeats)
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Wrote {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
