"""Linkup web search client — till-date, sourced web search for AI agents.

Linkup (https://linkup.so) returns sourced, cited answers with full-text
snippets from across the web, which makes it the right provider for
"search the web as of today" tool calls (market news, regime context,
recent research) where stale or unsourced results are worse than none.

Configuration:
  - API key: env var LINKUP_API_KEY (never logged).
  - Endpoint: env var LINKUP_BASE_URL overrides the default
    https://api.linkup.so/v1 (useful for tests/proxies).

The module depends only on `requests` (already a core dependency) and fails
soft: callers get a structured error dict instead of an exception when the
key is missing or the API errors, matching the Tavily tools in registry.py.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional

import requests

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://api.linkup.so/v1"
DEFAULT_TIMEOUT = 30.0
API_KEY_ENV = "LINKUP_API_KEY"
BASE_URL_ENV = "LINKUP_BASE_URL"


class LinkupNotConfigured(RuntimeError):
    """Raised when LINKUP_API_KEY is not set."""


def linkup_api_key() -> Optional[str]:
    return os.environ.get(API_KEY_ENV)


def linkup_available() -> bool:
    return linkup_api_key() is not None


def _normalize_results(payload: Dict[str, Any], max_results: int) -> List[Dict[str, Any]]:
    """Normalize Linkup response shapes (search results / sourced answer)."""
    raw = payload.get("results") or payload.get("sources") or []
    if isinstance(raw, dict):
        raw = [raw]
    out: List[Dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        out.append({
            "title": item.get("name") or item.get("title") or "",
            "url": item.get("url") or "",
            "content": item.get("content") or item.get("snippet") or item.get("text") or "",
            "source": item.get("source") or "linkup",
        })
        if len(out) >= max_results:
            break
    # Sourced-answer outputType may return a top-level "answer" with sources.
    answer = payload.get("answer")
    if answer and not out:
        out.append({"title": "linkup answer", "url": "", "content": str(answer), "source": "linkup"})
    return out


def linkup_search(
    query: str,
    max_results: int = 5,
    depth: str = "standard",
    output_type: str = "sourced",
    timeout: float = DEFAULT_TIMEOUT,
) -> Dict[str, Any]:
    """Run one Linkup web search and return a registry-style result dict.

    depth: "standard" (fast, cheap) or "deep" (multi-step retrieval).
    output_type: "sourced" (structured, cited) or "searchResults" (raw).
    """
    api_key = linkup_api_key()
    if not api_key:
        raise LinkupNotConfigured(
            f"{API_KEY_ENV} is not set; cannot run Linkup web search"
        )
    base_url = os.environ.get(BASE_URL_ENV, DEFAULT_BASE_URL).rstrip("/")
    try:
        resp = requests.post(
            f"{base_url}/search",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={"q": query, "depth": depth, "outputType": output_type,
                  "maxResults": max_results},
            timeout=timeout,
        )
        resp.raise_for_status()
        payload = resp.json()
    except requests.RequestException as e:
        logger.error("Linkup search failed: %s", e)
        return {"query": query, "results": [], "source": "linkup", "error": str(e)}
    return {
        "query": query,
        "depth": depth,
        "results": _normalize_results(payload, max_results),
        "source": "linkup",
    }
