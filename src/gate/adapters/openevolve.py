"""OpenEvolve trial → ledger row normalizer (numpy-only import path)."""
from __future__ import annotations

from typing import Any


def import_openevolve_trial(row: dict[str, Any], *, family: str = "openevolve") -> dict[str, Any]:
    scores = row.get("fitness") or row.get("scores")
    if scores is None:
        raise ValueError("openevolve row needs fitness or scores")
    if not isinstance(scores, list):
        scores = [float(scores)]
    return {
        "config": row.get("program_hash") or row.get("config") or {},
        "family": family,
        "metric": row.get("metric", "score"),
        "trial_id": str(row.get("id", row.get("trial_id", "unknown"))),
        "scores": [float(x) for x in scores],
        "generation_method": "openevolve",
    }
