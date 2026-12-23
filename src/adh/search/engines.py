"""One search over several engines: asked at once, merged, and never asked twice.

:class:`WebSearch` is what discovery searches through. For each query it asks every engine
the job can use, takes their best results in turn, and drops repeats. Answers are kept on
disk under the run, so a restarted run or a repeated query costs no request.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from hashlib import sha256
from itertools import chain, zip_longest
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qsl, urlencode, urlsplit

from adh.junk import matches_domain

from .provider import SearchHit, SearchProvider

if TYPE_CHECKING:
    from adh.contract import JobSpec

logger = logging.getLogger(__name__)

# Sites whose text is published under one licence, whoever finds the page.
_SITE_LICENSES = {
    "wikipedia.org": "CC-BY-SA-4.0",
    "wikibooks.org": "CC-BY-SA-4.0",
    "stackoverflow.com": "CC-BY-SA-4.0",
    "stackexchange.com": "CC-BY-SA-4.0",
}


def site_license(url: str) -> str | None:
    """The licence a site publishes everything under, for the few that are certain."""
    host = (urlsplit(url).hostname or "").lower()
    return next((lic for site, lic in _SITE_LICENSES.items() if matches_domain(host, [site])), None)


def url_key(url: str) -> str:
    """Identity of a page across engines: no scheme, ``www.``, fragment or tracking tags."""
    parts = urlsplit(url.strip())
    query = urlencode([(k, v) for k, v in parse_qsl(parts.query) if not k.startswith("utm_")])
    host = (parts.netloc or "").lower().removeprefix("www.")
    return f"{host}{parts.path.rstrip('/')}" + (f"?{query}" if query else "")


@dataclass(frozen=True)
class JsonCache:
    """Answers kept on disk, one file each, named by what was asked."""

    directory: Path

    def get(self, *question: object) -> Any | None:
        try:
            return json.loads(self._path(question).read_text(encoding="utf-8"))
        except (OSError, ValueError):  # not asked yet, or a kill cut the write short
            return None

    def put(self, answer: Any, *question: object) -> None:
        path = self._path(question)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(answer, ensure_ascii=False), encoding="utf-8")

    def _path(self, question: Sequence[object]) -> Path:
        return self.directory / f"{sha256(repr(question).encode()).hexdigest()[:24]}.json"


@dataclass
class WebSearch:
    """Several engines behind the :class:`SearchProvider` port."""

    engines: Sequence[SearchProvider]
    cache: JsonCache | None = None
    # Why an engine did not answer, by name. Reported to the user: an engine that is down
    # must not look like a topic nobody wrote about.
    problems: dict[str, str] = field(default_factory=dict)

    def for_job(self, spec: JobSpec, *, cache: JsonCache | None = None) -> WebSearch:
        """The same engines, minus those whose results this job could not use."""
        engines = [e.for_job(spec) if hasattr(e, "for_job") else e for e in self.engines]
        return WebSearch([e for e in engines if e is not None], cache=cache)

    def search(self, query: str, *, limit: int = 10) -> list[SearchHit]:
        if len(self.engines) <= 1:  # nothing to run side by side
            answers = [self._ask(e, query, limit) for e in self.engines]
        else:
            with ThreadPoolExecutor(len(self.engines)) as pool:
                answers = list(pool.map(lambda e: self._ask(e, query, limit), self.engines))
        merged: dict[str, SearchHit] = {}
        for hit in chain.from_iterable(zip_longest(*answers)):
            if hit is not None:
                merged.setdefault(url_key(hit.url), hit)
        return list(merged.values())[:limit]

    def _ask(self, engine: SearchProvider, query: str, limit: int) -> list[SearchHit]:
        name = getattr(engine, "name", type(engine).__name__)
        question = (name, getattr(engine, "language", None), query, limit)
        # Only engines on the network have a name; an in-memory one costs nothing to ask.
        cache = self.cache if hasattr(engine, "name") else None
        known = cache.get(*question) if cache else None
        if known is not None:
            return [SearchHit(**hit) for hit in known]
        try:
            hits = engine.search(query, limit=limit)
        except Exception as exc:  # noqa: BLE001 - the other engines still answer
            logger.warning("%s search failed for %r: %s", name, query, exc)
            self.problems[name] = str(exc) or type(exc).__name__
            return []
        if hits and cache:  # an empty answer may be a hiccup; asking again is cheap
            cache.put([asdict(hit) for hit in hits], *question)
        return hits


def search_for_job(
    provider: SearchProvider, spec: JobSpec, *, cache: JsonCache | None = None
) -> WebSearch:
    """``provider`` as a :class:`WebSearch` narrowed to ``spec``."""
    search = provider if isinstance(provider, WebSearch) else WebSearch([provider])
    return search.for_job(spec, cache=cache)
