"""Search ports — web meta-search and dataset registries."""

from __future__ import annotations

from .engines import JsonCache, WebSearch, search_for_job, site_license, url_key
from .keyless import HackerNewsSearch, SearxngSearch, WikipediaSearch
from .provider import (
    DatasetHit,
    DatasetRegistry,
    InMemoryDatasetRegistry,
    InMemorySearchProvider,
    SearchHit,
    SearchProvider,
)

__all__ = [
    "SearchProvider",
    "DatasetRegistry",
    "SearchHit",
    "DatasetHit",
    "InMemorySearchProvider",
    "InMemoryDatasetRegistry",
    "WebSearch",
    "WikipediaSearch",
    "HackerNewsSearch",
    "SearxngSearch",
    "JsonCache",
    "search_for_job",
    "site_license",
    "url_key",
]
