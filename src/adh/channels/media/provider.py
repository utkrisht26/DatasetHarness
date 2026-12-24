"""Media source port — where licensed assets come from (Engine A, MEDIA).

A :class:`MediaProvider` answers "find media matching this query" and streams
the bytes; the MEDIA channel owns everything else (type/license/shape gates,
budgeting, staging, provenance). Media-agnostic by design: hits declare their
``media_type`` ("video", "image", "gif") and providers declare which types they
can serve via ``supported_media_types``. Implementations:

* :class:`InMemoryMediaProvider` — deterministic canned hits (offline / tests).
* :class:`adh.channels.media.composite.CompositeMediaProvider` — fans out over
  many backends as one port.
* ``adh.channels.media.pexels.PexelsMediaProvider`` — the live Pexels API
  (optional extra ``adh[media]``), wired in ``adh.runtime.live_channels``.

Two optional members let a composite spare a job pointless requests: ``states_licenses = False``
marks a backend whose hits never have a licence, and ``for_job(spec)`` returns the backend
narrowed to what the job accepts, or ``None`` when it has nothing for that job.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from adh.contract import DiscoveryConstraints


@dataclass(frozen=True)
class MediaHit:
    """One searchable media result: metadata + a downloadable rendition."""

    media_id: str
    page_url: str  # canonical source page (provenance / attribution target)
    download_url: str  # direct rendition link
    title: str
    tags: tuple[str, ...] = ()
    duration_s: float = 0.0  # temporal media only; stills stay 0.0 (never guessed)
    width: int = 0
    height: int = 0
    license: str = "unknown"  # open-web sources legitimately don't know; never invent
    attribution: str = ""
    media_type: str = "video"  # "video" | "image" | "gif"
    # In-memory convenience so offline providers need no transport at all;
    # live providers leave it None and stream via :meth:`MediaProvider.download`.
    content: bytes | None = None


def is_temporal(hit: MediaHit) -> bool:
    """Duration-style bounds are meaningful only for temporal media."""
    return hit.media_type == "video" or (hit.duration_s or 0.0) > 0


def within_limits(hit: MediaHit, c: DiscoveryConstraints) -> bool:
    """Whether length and orientation are what the job asks for, as far as they are known."""
    if is_temporal(hit):
        if c.media_min_duration_s is not None and hit.duration_s < c.media_min_duration_s:
            return False
        if c.media_max_duration_s is not None and hit.duration_s > c.media_max_duration_s:
            return False
    if c.media_orientation and hit.width and hit.height:
        if _orientation(hit.width, hit.height) != c.media_orientation:
            return False
    return True


def _orientation(width: int, height: int) -> str:
    if width == height:
        return "square"
    return "landscape" if width > height else "portrait"


@runtime_checkable
class MediaProvider(Protocol):
    #: Asset types this backend can actually serve — composite fan-out reads it.
    supported_media_types: frozenset[str]

    def search(
        self, query: str, *, limit: int, media_types: Collection[str] | None = None
    ) -> list[MediaHit]:
        """Return up to ``limit`` hits for ``query``, best first.

        ``media_types`` narrows to the job's wanted asset types when given;
        backends that can't narrow may ignore it (the caller filters too).
        """
        ...

    def download(self, hit: MediaHit) -> Iterable[bytes]:
        """Yield the asset's bytes in chunks (transport lives with the provider)."""
        ...


@dataclass
class InMemoryMediaProvider:
    """Deterministic provider over a seeded hit list (offline / tests).

    ``search`` keeps hits whose title/tags share a word with the query
    (case-insensitive); an empty query returns everything. ``media_types``
    narrows the result when given.
    """

    hits: list[MediaHit] = field(default_factory=list)
    supported_media_types: frozenset[str] = frozenset({"video"})

    def search(
        self, query: str, *, limit: int, media_types: Collection[str] | None = None
    ) -> list[MediaHit]:
        words = {w.lower() for w in query.split() if w}
        wanted = frozenset(media_types) if media_types else None
        out: list[MediaHit] = []
        for hit in self.hits:
            if wanted is not None and hit.media_type not in wanted:
                continue
            if not words or self._matches(hit, words):
                out.append(hit)
                if len(out) >= limit:
                    break
        return out

    @staticmethod
    def _matches(hit: MediaHit, words: set[str]) -> bool:
        haystack = f"{hit.title} {' '.join(hit.tags)}".lower().split()
        return any(word in haystack for word in words)

    def download(self, hit: MediaHit) -> Iterable[bytes]:
        if hit.content is None:
            raise FileNotFoundError(f"no in-memory bytes for media {hit.media_id!r}")
        yield hit.content
