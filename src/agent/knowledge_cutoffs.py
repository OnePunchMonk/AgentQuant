"""LLM knowledge cutoffs for excluding contaminated evaluation windows (#48 M4)."""
from __future__ import annotations

from datetime import date, timedelta
from typing import Mapping

# Public training cutoffs (UTC calendar). Extend when models change.
MODEL_KNOWLEDGE_CUTOFFS: Mapping[str, date] = {
    "claude-sonnet-5-5": date(2025, 4, 1),
    "claude-opus-5-5": date(2025, 4, 1),
    "gemini-2.5-flash": date(2025, 1, 1),
    "gpt-4o-mini": date(2024, 10, 1),
}

CONTAMINATION_BUFFER_DAYS = 30


def evaluation_end_before_cutoff(*, window_end: date, model_id: str) -> bool:
    """True when ``window_end`` is safely before model cutoff minus buffer."""
    cutoff = MODEL_KNOWLEDGE_CUTOFFS.get(model_id)
    if cutoff is None:
        return False
    safe_through = cutoff - timedelta(days=CONTAMINATION_BUFFER_DAYS)
    return window_end <= safe_through


def is_contaminated_window(*, window_end: date, model_id: str) -> bool:
    return not evaluation_end_before_cutoff(window_end=window_end, model_id=model_id)
