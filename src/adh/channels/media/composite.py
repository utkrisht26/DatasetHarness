"""Composite media port — many backends, one :class:`MediaProvider`.

The MEDIA channel takes exactly one provider object; this makes N of them
(Pexels + Openverse + direct-web + yt-dlp…) look like one:

* **Capability fan-out** — a backend is queried only when its
  ``supported_media_types`` intersect the job's wanted types (a yt-dlp SERP
  is never spent on an images-only job).
* **Merge in provider order** — earlier providers rank first.
* **URL dedupe before bytes move** — the same rendition surfaced twice keeps
  the first provider's hit; sha-dedup remains downstream in the channel.
* **Delegated downloads** — search records which backend owns each hit.
* **A source out of quota is dropped for the run** — asking again cannot help, and every
  further query would log the same failure. The last one that can serve the job is waited for
  a few minutes first.
* **Nothing found is told apart from nobody to ask** — with no hits and a source out, the
  search raises, so that the caller tries again later instead of recording an empty result.

One backend failing is loud (logged warning), never fatal while others serve.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Collection, Iterable
from dataclasses import dataclass, field
from urllib.parse import urlsplit

from adh.contract import JobSpec
from adh.llm import Outage, classify_outage
from adh.net import SourceExhaustedError

from .provider import MediaHit, MediaProvider

logger = logging.getLogger(__name__)
_PATIENCE_S = 300.0  # how long to wait for the only source left
_sleep = time.sleep  # indirection so tests can fast-forward the wait


def _url_key(url: str) -> str:
    """Canonical-ish identity for dedupe: scheme+host lowercased, fragment dropped."""
    try:
        parts = urlsplit(url.strip())
    except ValueError:
        return url.strip()
    if not parts.netloc:
        return url.strip()
    return f"{parts.scheme.lower()}://{parts.netloc.lower()}{parts.path}"


@dataclass
class CompositeMediaProvider:
    """Ordered fan-out wrapper; ``providers[0]`` wins ties and dedupe races."""

    providers: list[MediaProvider] = field(default_factory=list)
    # class of a source that is out for the run -> why; the same source narrowed to a job is
    # another object, and just as busy
    _out_of_quota: dict[type, str] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    # url-key → backend that produced the hit; repopulated on every search.
    _owner_by_url: dict[str, MediaProvider] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    @property
    def supported_media_types(self) -> frozenset[str]:
        out: frozenset[str] = frozenset()
        for provider in self.providers:
            out = out | frozenset(getattr(provider, "supported_media_types", frozenset()))
        return out

    def for_job(self, spec: JobSpec) -> CompositeMediaProvider:
        """The same backends, each narrowed to the job, without those that have nothing for it.

        A backend that never states a licence is one of them when the spec refuses unknown
        licences: everything it finds would be thrown away, after crawling page after page.
        Leaving it in would also hide that another source is the only one left.
        """
        usable = [
            p
            for p in self.providers
            if spec.discovery.allow_unknown_licenses or getattr(p, "states_licenses", True)
        ]
        narrowed = [p.for_job(spec) if hasattr(p, "for_job") else p for p in usable]
        view = CompositeMediaProvider([p for p in narrowed if p is not None])
        view._out_of_quota = self._out_of_quota
        return view

    def search(
        self, query: str, *, limit: int, media_types: Collection[str] | None = None
    ) -> list[MediaHit]:
        wanted = frozenset(media_types) if media_types else None
        self._owner_by_url.clear()

        merged: list[MediaHit] = []
        seen_urls: set[str] = set()
        unreachable: list[str] = []
        # capability fan-out: don't spend irrelevant backends
        capable = [p for p in self.providers if wanted is None or wanted & _types_of(p)]
        for provider in capable:
            if type(provider) in self._out_of_quota:
                continue
            others = [p for p in capable if p is not provider and type(p) not in self._out_of_quota]
            try:
                hits = _ask(
                    provider,
                    patience=0.0 if others else _PATIENCE_S,
                    query=query,
                    limit=limit,
                    media_types=media_types,
                )
            except SourceExhaustedError as exc:
                self._out_of_quota[type(provider)] = f"{type(provider).__name__}: {exc}"
                logger.warning(
                    "media provider %s is out for this run: %s", type(provider).__name__, exc
                )
                continue
            except Exception as exc:  # noqa: BLE001 - one dead source ≠ dead acquisition
                logger.warning(
                    "media provider %s failed for query %r (%s); continuing",
                    type(provider).__name__,
                    query,
                    exc,
                )
                if classify_outage(exc) is Outage.TRANSIENT:
                    unreachable.append(f"{type(provider).__name__}: {exc}")
                continue
            for hit in hits:
                if wanted is not None and hit.media_type not in wanted:
                    continue
                key = _url_key(hit.download_url)
                if not key or key in seen_urls:
                    continue
                seen_urls.add(key)
                self._owner_by_url[key] = provider
                merged.append(hit)
                if len(merged) >= limit:
                    return merged
        out = [self._out_of_quota[type(p)] for p in capable if type(p) in self._out_of_quota]
        if not merged and (out or unreachable):  # "nothing found" would be a guess
            raise SourceExhaustedError("; ".join(out + unreachable))
        return merged

    def download(self, hit: MediaHit) -> Iterable[bytes]:
        key = _url_key(hit.download_url)
        owner = self._owner_by_url.get(key)
        if owner is None:
            raise ValueError(
                f"no owning provider for {hit.media_id!r} ({hit.download_url!r}) — "
                "download only hits returned by this composite's search"
            )
        return owner.download(hit)


def _types_of(provider: MediaProvider) -> frozenset[str]:
    return frozenset(getattr(provider, "supported_media_types", frozenset()))


def _ask(
    provider: MediaProvider, *, patience: float, query: str, limit: int, media_types
) -> list[MediaHit]:
    """One search, after as many waits of the length asked for as ``patience`` allows."""
    while True:
        try:
            return provider.search(query, limit=limit, media_types=media_types)
        except SourceExhaustedError as exc:
            if not exc.retry_after or exc.retry_after > patience:
                raise
            patience -= exc.retry_after
            name = type(provider).__name__
            logger.info("waiting %.0f s for %s, the only source left", exc.retry_after, name)
            _sleep(exc.retry_after)


def provider_for(provider: MediaProvider, spec: JobSpec) -> MediaProvider:
    """``provider`` narrowed to what ``spec`` can use at all."""
    return provider.for_job(spec) if isinstance(provider, CompositeMediaProvider) else provider
