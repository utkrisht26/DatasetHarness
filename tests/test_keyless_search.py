"""Search without an API key: Wikipedia, Hacker News, a user's own SearXNG, and the merge.

Offline: canned API answers through the real adapters.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from adh.contract import JobSpec
from adh.search import (
    HackerNewsSearch,
    InMemorySearchProvider,
    JsonCache,
    SearchHit,
    SearxngSearch,
    WebSearch,
    WikipediaSearch,
    search_for_job,
    site_license,
    url_key,
)


class _Api:
    """Stands in for the fetcher: one canned answer, and what was asked."""

    def __init__(self, answer: dict | Exception):
        self.answer = answer
        self.calls: list[tuple[str, dict]] = []

    def fetch_json(self, url, params=None):
        self.calls.append((url, dict(params or {})))
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


class _Engine:
    def __init__(self, name: str, *urls: str, error: Exception | None = None):
        self.name, self.urls, self.error, self.asked = name, urls, error, []

    def search(self, query, *, limit=10):
        self.asked.append(query)
        if self.error:
            raise self.error
        return [SearchHit(url=u, title=u, snippet="") for u in self.urls][:limit]


def _spec(minimal_spec_dict, **over) -> JobSpec:
    return JobSpec.model_validate({**minimal_spec_dict, **over})


WIKI_ANSWER = {
    "query": {
        "pages": [
            {
                "index": 2,
                "title": "Bread",
                "fullurl": "https://en.wikipedia.org/wiki/Bread",
                "extract": "Bread is a\nbaked food.",
            },
            {
                "index": 1,
                "title": "Sourdough",
                "fullurl": "https://en.wikipedia.org/wiki/Sourdough",
                "extract": "Sourdough is a leavening agent.",
            },
            {
                "index": 3,
                "title": "Starter",
                "fullurl": "https://en.wikipedia.org/wiki/Starter",
                "pageprops": {"disambiguation": ""},
            },
        ]
    }
}


# ----------------------------------------------------------------- Wikipedia
def test_wikipedia_returns_articles_in_search_order_with_their_licence():
    hits = WikipediaSearch(fetcher=_Api(WIKI_ANSWER)).search("sourdough")

    assert [h.title for h in hits] == ["Sourdough", "Bread"]  # no disambiguation page
    assert hits[1].snippet == "Bread is a baked food."
    assert {h.license_hint for h in hits} == {"CC-BY-SA-4.0"}


def test_wikipedia_without_results_is_an_empty_answer_but_an_error_is_an_error():
    assert WikipediaSearch(fetcher=_Api({"batchcomplete": True})).search("zzz") == []
    broken = _Api({"error": {"code": "cirrussearch-too-busy-error", "info": "Search is busy"}})
    with pytest.raises(RuntimeError, match="busy"):
        WikipediaSearch(fetcher=broken).search("sourdough")


def test_wikipedia_only_serves_jobs_that_may_use_its_licence(minimal_spec_dict):
    wiki = WikipediaSearch(fetcher=_Api(WIKI_ANSWER))
    share_alike = {"allowed_licenses": ["CC-BY-SA-4.0"], "output_license": "CC-BY-SA-4.0"}

    assert wiki.for_job(_spec(minimal_spec_dict)) is None  # MIT / Apache only
    german = wiki.for_job(_spec(minimal_spec_dict, languages=["de-AT"], **share_alike))
    german.search("Sauerteig")
    assert wiki.fetcher.calls[-1][0] == "https://de.wikipedia.org/w/api.php"


# --------------------------------------------------------------- Hacker News
def test_hacker_news_returns_linked_articles_once():
    api = _Api(
        {
            "hits": [
                {"title": "Why macros", "url": "https://a.dev/x", "created_at": "2024-05-01T10:00"},
                {"title": "Ask HN: macros?", "url": None},
                {"title": "Why macros (2024)", "url": "https://a.dev/x"},
            ]
        }
    )
    hits = HackerNewsSearch(fetcher=api).search("rust macros")

    assert [(h.title, h.published) for h in hits] == [("Why macros", "2024-05-01")]
    assert hits[0].license_hint is None  # nobody knows; never guess
    assert api.calls[0][1]["optionalWords"] == "rust macros"
    # "how to write rust macros" would otherwise find articles about how to write
    assert api.calls[0][1]["removeStopWords"] == "true"


def test_hacker_news_is_skipped_for_other_languages(minimal_spec_dict):
    assert HackerNewsSearch().for_job(_spec(minimal_spec_dict, languages=["hi"])) is None


# ------------------------------------------------------------------- SearXNG
class _SearxngClient:
    def __init__(self, status: int, results=()):
        self.status, self.results, self.calls = status, results, []

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return None

    def get(self, url, params):
        self.calls.append((url, params))
        return SimpleNamespace(
            status_code=self.status,
            raise_for_status=lambda: None,
            json=lambda: {"results": list(self.results)},
        )


def test_searxng_maps_results_and_explains_a_missing_json_format(minimal_spec_dict):
    client = _SearxngClient(200, [{"url": "https://a.dev/x", "title": "X", "content": "about x"}])
    engine = SearxngSearch("http://localhost:8080/", client_factory=lambda: client)
    hits = engine.for_job(_spec(minimal_spec_dict)).search("x")

    assert hits == [SearchHit(url="https://a.dev/x", title="X", snippet="about x")]
    assert client.calls[0][0] == "http://localhost:8080/search"
    refused = SearxngSearch("http://localhost:8080", client_factory=lambda: _SearxngClient(403))
    with pytest.raises(RuntimeError, match="search.formats"):
        refused.search("x")


# ---------------------------------------------------------------- the merge
def test_engines_take_turns_and_repeats_are_dropped():
    first = _Engine("one", "https://a.dev/1", "https://a.dev/2", "https://a.dev/3")
    second = _Engine("two", "http://www.a.dev/1/#top", "https://b.dev/1")

    hits = WebSearch([first, second]).search("q", limit=4)

    assert [h.url for h in hits] == [
        "https://a.dev/1",
        "https://a.dev/2",
        "https://b.dev/1",
        "https://a.dev/3",
    ]


def test_a_failing_engine_is_reported_and_the_others_still_answer():
    search = WebSearch([_Engine("one", error=OSError("HTTP 429")), _Engine("two", "https://b.dev")])

    assert [h.url for h in search.search("q")] == ["https://b.dev"]
    assert search.problems == {"one": "HTTP 429"}


def test_answers_are_kept_on_disk_but_failures_and_empty_ones_are_not(tmp_path):
    good, empty = _Engine("good", "https://a.dev/1"), _Engine("empty")
    down = _Engine("down", error=OSError("no route"))

    for _ in range(2):  # the second round is a restarted run: new objects, same directory
        search = WebSearch([good, empty, down], cache=JsonCache(tmp_path / "cache"))
        assert [h.url for h in search.search("q")] == ["https://a.dev/1"]

    assert (len(good.asked), len(empty.asked), len(down.asked)) == (1, 2, 2)


def test_a_damaged_cache_file_is_asked_again(tmp_path):
    cache = JsonCache(tmp_path)
    cache.put([1, 2], "q")
    assert cache.get("q") == [1, 2]
    next(tmp_path.iterdir()).write_text("[1, ", encoding="utf-8")
    assert cache.get("q") is None


def test_search_for_job_wraps_a_plain_provider_and_drops_unusable_engines(minimal_spec_dict):
    spec = _spec(minimal_spec_dict)
    plain = InMemorySearchProvider(pages=[SearchHit("https://a.dev", "rust macros", "about")])
    assert [h.url for h in search_for_job(plain, spec).search("rust macros")] == ["https://a.dev"]
    keyless = WebSearch([WikipediaSearch(), HackerNewsSearch()])
    assert [e.name for e in search_for_job(keyless, spec).engines] == ["Hacker News"]


def test_url_key_and_site_license():
    assert url_key("https://www.A.dev/x/?utm_source=hn&id=3#top") == "a.dev/x?id=3"
    assert site_license("https://en.m.wikipedia.org/wiki/Bread") == "CC-BY-SA-4.0"
    assert site_license("https://notwikipedia.org/wiki/Bread") is None
