"""Web search that needs no account and no API key.

* :class:`WikipediaSearch` covers general knowledge. Its text is CC BY-SA, which may only
  go into a dataset that allows it, so :meth:`~WikipediaSearch.for_job` steps aside for
  every other job instead of finding pages that cannot be used.
* :class:`HackerNewsSearch` finds articles on the open web, mostly about technology, that
  people thought worth sharing. English only.
* :class:`SearxngSearch` asks a SearXNG instance the user runs. Public instances refuse
  automated use, so there is no default address.

Each raises on failure. "The search engine is down" and "nothing was found" call for
different actions, and only :class:`~adh.search.engines.WebSearch` can tell the user which.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

from adh.net import USER_AGENT, PoliteFetcher

from .provider import SearchHit

if TYPE_CHECKING:
    from adh.contract import JobSpec

_SNIPPET_CHARS = 400
WIKIPEDIA_LICENSE = "CC-BY-SA-4.0"


def _polite() -> PoliteFetcher:
    return PoliteFetcher(min_interval_s=0.5)


@dataclass(frozen=True)
class WikipediaSearch:
    """Full-text search over one language's Wikipedia; the snippet is the article's lead."""

    language: str = "en"
    fetcher: PoliteFetcher = field(default_factory=_polite)
    name: str = "Wikipedia"

    def for_job(self, spec: JobSpec) -> WikipediaSearch | None:
        from adh.contract.licenses import normalize_license

        if WIKIPEDIA_LICENSE not in {normalize_license(lic) for lic in spec.allowed_licenses}:
            return None
        return replace(self, language=_language(spec))

    def search(self, query: str, *, limit: int = 10) -> list[SearchHit]:
        answer = self.fetcher.fetch_json(
            f"https://{self.language}.wikipedia.org/w/api.php",
            {
                "action": "query",
                "format": "json",
                "formatversion": 2,
                "generator": "search",
                "gsrsearch": query,
                "gsrlimit": min(limit, 20),  # as many as the API returns leads for
                "prop": "extracts|info|pageprops",
                "exintro": 1,
                "explaintext": 1,
                "exsentences": 3,
                "exlimit": "max",
                "inprop": "url",
                "ppprop": "disambiguation",
            },
        )
        if "error" in answer:  # reported in the body of a 200 response
            raise RuntimeError(answer["error"].get("info") or "the search API reported an error")
        pages = answer.get("query", {}).get("pages", [])
        return [
            SearchHit(
                url=page["fullurl"],
                title=page["title"],
                snippet=_snippet(page.get("extract")),
                license_hint=WIKIPEDIA_LICENSE,
            )
            for page in sorted(pages, key=lambda page: page.get("index", 0))
            if "disambiguation" not in page.get("pageprops", {})
        ]


@dataclass(frozen=True)
class HackerNewsSearch:
    """Articles shared on Hacker News, through its public Algolia search API."""

    fetcher: PoliteFetcher = field(default_factory=_polite)
    name: str = "Hacker News"

    def for_job(self, spec: JobSpec) -> HackerNewsSearch | None:
        return self if _language(spec) == "en" else None

    def search(self, query: str, *, limit: int = 10) -> list[SearchHit]:
        answer = self.fetcher.fetch_json(
            "https://hn.algolia.com/api/v1/search",
            {
                "query": query,
                # Requires no single word, or most queries of over three words find nothing;
                # stories that match more of them still come first.
                "optionalWords": query,
                # Or "how to write X" finds articles about how to write.
                "removeStopWords": "true",
                "queryLanguages": '["en"]',
                "tags": "story",
                "hitsPerPage": min(2 * limit, 50),  # some stories have no link or repeat one
            },
        )
        hits: dict[str, SearchHit] = {}
        for story in answer.get("hits", []):
            url = story.get("url")
            if url:
                hits.setdefault(
                    url,
                    SearchHit(
                        url=url,
                        title=story.get("title") or url,
                        snippet=_snippet(story.get("story_text")),
                        published=(story.get("created_at") or "")[:10] or None,
                    ),
                )
        return list(hits.values())[:limit]


def _httpx_client() -> Any:
    import httpx

    return httpx.Client(timeout=20.0, headers={"User-Agent": USER_AGENT})


@dataclass(frozen=True)
class SearxngSearch:
    """A self-hosted SearXNG (``ADH_SEARXNG_URL``) with its JSON format switched on.

    The address comes from the user and is usually on this machine or network, so it is
    called directly rather than through the guards meant for addresses found on the web.
    """

    base_url: str
    language: str = "en"
    client_factory: Callable[[], Any] = _httpx_client
    name: str = "SearXNG"

    def for_job(self, spec: JobSpec) -> SearxngSearch:
        return replace(self, language=_language(spec))

    def search(self, query: str, *, limit: int = 10) -> list[SearchHit]:
        with self.client_factory() as client:
            response = client.get(
                f"{self.base_url.rstrip('/')}/search",
                params={"q": query, "format": "json", "language": self.language},
            )
        if response.status_code == 403:  # noqa: PLR2004 - how SearXNG refuses the format
            raise RuntimeError(
                f"{self.base_url} refuses JSON; add 'json' to search.formats in its settings.yml"
            )
        response.raise_for_status()
        return [
            SearchHit(
                url=result["url"],
                title=result.get("title") or result["url"],
                snippet=_snippet(result.get("content")),
                published=(result.get("publishedDate") or "")[:10] or None,
            )
            for result in response.json().get("results", [])[:limit]
            if result.get("url")
        ]


def _language(spec: JobSpec) -> str:
    """The job's first language as a bare code: ``en-US`` -> ``en``."""
    return (spec.languages[0] if spec.languages else "en").split("-")[0].lower()


def _snippet(text: str | None) -> str:
    return " ".join((text or "").split())[:_SNIPPET_CHARS]
