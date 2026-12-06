"""Tests: Linkup web search client and registry provider routing."""
from __future__ import annotations

import pytest

from src.agent.tools import linkup_search, registry
from src.agent.tools.linkup_search import LinkupNotConfigured


class FakeResponse:
    def __init__(self, payload, status_ok=True):
        self._payload = payload
        self._ok = status_ok

    def raise_for_status(self):
        if not self._ok:
            import requests
            raise requests.HTTPError("500")

    def json(self):
        return self._payload


@pytest.fixture
def linkup_key(monkeypatch):
    monkeypatch.setenv("LINKUP_API_KEY", "lk-test")
    monkeypatch.delenv("LINKUP_BASE_URL", raising=False)


def test_not_configured_without_key(monkeypatch):
    monkeypatch.delenv("LINKUP_API_KEY", raising=False)
    assert not linkup_search.linkup_available()
    with pytest.raises(LinkupNotConfigured):
        linkup_search.linkup_search("query")


def test_search_normalizes_sourced_results(monkeypatch, linkup_key):
    captured = {}

    def fake_post(url, headers=None, json=None, timeout=None):
        captured.update(url=url, headers=headers, json=json)
        return FakeResponse({
            "results": [
                {"name": "News A", "url": "https://a.example", "content": "snippet A"},
                {"name": "News B", "url": "https://b.example", "content": "snippet B"},
            ]
        })

    monkeypatch.setattr(linkup_search.requests, "post", fake_post)
    out = linkup_search.linkup_search("Fed decision today", max_results=5)
    assert out["source"] == "linkup"
    assert [r["title"] for r in out["results"]] == ["News A", "News B"]
    assert out["results"][0]["url"] == "https://a.example"
    assert captured["url"] == "https://api.linkup.so/v1/search"
    assert captured["headers"]["Authorization"] == "Bearer lk-test"
    assert captured["json"]["q"] == "Fed decision today"
    assert captured["json"]["outputType"] == "sourced"


def test_search_max_results_truncates(monkeypatch, linkup_key):
    def fake_post(url, headers=None, json=None, timeout=None):
        return FakeResponse({"results": [
            {"name": f"r{i}", "url": f"https://x/{i}", "content": "c"} for i in range(10)
        ]})

    monkeypatch.setattr(linkup_search.requests, "post", fake_post)
    out = linkup_search.linkup_search("q", max_results=3)
    assert len(out["results"]) == 3


def test_search_http_error_returns_error_dict(monkeypatch, linkup_key):
    monkeypatch.setattr(
        linkup_search.requests, "post",
        lambda *a, **k: FakeResponse({}, status_ok=False),
    )
    out = linkup_search.linkup_search("q")
    assert out["results"] == [] and "error" in out and out["source"] == "linkup"


def test_provider_prefers_linkup_with_key(monkeypatch, linkup_key):
    monkeypatch.delenv("AGENTQUANT_WEB_SEARCH_PROVIDER", raising=False)
    assert registry._web_search_provider() == "linkup"


def test_provider_falls_back_to_tavily_without_key(monkeypatch):
    monkeypatch.delenv("LINKUP_API_KEY", raising=False)
    monkeypatch.delenv("AGENTQUANT_WEB_SEARCH_PROVIDER", raising=False)
    assert registry._web_search_provider() == "tavily"


def test_provider_env_override(monkeypatch, linkup_key):
    monkeypatch.setenv("AGENTQUANT_WEB_SEARCH_PROVIDER", "tavily")
    assert registry._web_search_provider() == "tavily"


def test_web_search_routes_to_linkup(monkeypatch, linkup_key):
    monkeypatch.delenv("AGENTQUANT_WEB_SEARCH_PROVIDER", raising=False)
    monkeypatch.setattr(
        linkup_search, "linkup_search",
        lambda query, max_results=5: {"query": query, "results": [{"title": "t"}], "source": "linkup"},
    )
    out = registry._web_search("momentum regime", max_results=5)
    assert out["source"] == "linkup" and out["results"][0]["title"] == "t"


def test_default_registry_has_linkup_tool():
    reg = registry.get_default_registry()
    assert "linkup_web_search" in reg.list_tools()
    assert "search_market_sentiment" in reg.list_tools()
