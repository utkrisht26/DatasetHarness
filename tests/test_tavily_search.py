"""Tests for the Tavily-backed live web-search adapter.

Fully offline: a fake client factory stands in for the ``tavily`` package.
"""

from __future__ import annotations

import logging


from adh.search.provider import SearchHit
from adh.search.tavily_provider import TavilySearchProvider


class _FakeClient:
    def __init__(self, response=None, error=None):
        self._response = response if response is not None else {"results": []}
        self._error = error
        self.calls: list[tuple[str, dict]] = []

    def search(self, query, **kwargs):
        self.calls.append((query, kwargs))
        if self._error is not None:
            raise self._error
        return self._response


_RESPONSE = {
    "results": [
        {
            "title": "Tokio tutorial",
            "url": "https://tokio.rs/tokio/tutorial",
            "content": "async runtime tutorial with spawn and select macros",
            "published_date": "2024-05-01",
        },
        {
            "url": "https://docs.rs/tokio",
            "content": "API reference",
        },
    ]
}


def test_maps_tavily_results_to_search_hits():
    client = _FakeClient(response=_RESPONSE)
    provider = TavilySearchProvider(client_factory=lambda: client)

    hits = provider.search("tokio async tutorial", limit=2)

    assert hits == [
        SearchHit(
            url="https://tokio.rs/tokio/tutorial",
            title="Tokio tutorial",
            snippet="async runtime tutorial with spawn and select macros",
            published="2024-05-01",
        ),
        SearchHit(
            url="https://docs.rs/tokio",
            title="https://docs.rs/tokio",  # title falls back to the URL
            snippet="API reference",
        ),
    ]
    assert client.calls[0][1]["max_results"] == 2


def test_search_errors_degrade_to_empty_with_warning(caplog):
    client = _FakeClient(error=RuntimeError("rate limited"))
    provider = TavilySearchProvider(client_factory=lambda: client)

    with caplog.at_level(logging.WARNING, logger="adh.search.tavily_provider"):
        hits = provider.search("anything")

    assert hits == []  # search failure must not kill discovery
    assert any("rate limited" in r.message for r in caplog.records)


def test_available_requires_key():
    provider = TavilySearchProvider(api_key="", client_factory=lambda: _FakeClient())
    assert not provider.available

    ok = TavilySearchProvider(api_key="tvly-x", client_factory=lambda: _FakeClient())
    assert ok.available


def test_default_key_comes_from_env(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-env")
    provider = TavilySearchProvider(client_factory=lambda: _FakeClient())
    assert provider.available and provider.api_key == "tvly-env"


def test_live_ports_prefers_a_configured_search_engine(monkeypatch, real_live_ports):
    """Tavily and the user's own SearXNG when configured; the keyless engines otherwise."""
    seen: dict[str, object] = {}

    class _StubProvider:
        def __init__(self, api_key=None, client_factory=None):
            seen["key"] = api_key
            self.available = bool(api_key)

        def search(self, query, *, limit=10):
            return []

    monkeypatch.setattr("adh.search.tavily_provider.TavilySearchProvider", _StubProvider)
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    search, _ = real_live_ports()
    assert [e.name for e in search.engines] == ["Wikipedia", "Hacker News"]

    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test")
    search, _ = real_live_ports()
    assert isinstance(search, _StubProvider) and seen["key"] == "tvly-test"

    monkeypatch.setenv("ADH_SEARXNG_URL", "http://localhost:8080/")
    search, _ = real_live_ports()
    assert [type(e).__name__ for e in search.engines] == ["_StubProvider", "SearxngSearch"]
    assert search.engines[1].base_url == "http://localhost:8080"
