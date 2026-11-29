"""Autoresearch trial → ledger row normalizer (numpy-only import path)."""
from __future__ import annotations

import hashlib
import json
from typing import Any


def import_autoresearch_trial(row: dict[str, Any], *, family: str = "autoresearch") -> dict[str, Any]:
    """Map one autoresearch result row to ledger trial fields (no network)."""
    scores = row.get("scores") or row.get("metrics") or []
    if not scores:
        raise ValueError("autoresearch row needs numeric scores")
    payload = {
        "commit": row.get("commit"),
        "config": row.get("config") or {},
        "parent": row.get("parent"),
    }
    return {
        "config": payload,
        "family": family,
        "metric": row.get("metric", "validation_net_return"),
        "trial_id": row.get("trial_id") or hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16],
        "scores": [float(x) for x in scores],
        "generation_method": "autoresearch",
    }
