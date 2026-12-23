"""Internet Archive provider: short Flickr clips under Creative Commons licences, no key.

The Archive keeps 23,946 clips from Flickr as one collection. They are what a caption model
needs and other free video rarely is: short, mostly filmed by the person who shared them, and
under a licence that person chose. The rest of the Archive is not searched. Anybody can upload
there and name any licence, and music videos and cinema films turn up as public domain.

One request searches, but the length, size and format of a clip are only told by its own item,
so a search takes one more request for each clip looked at. A few run side by side, spaced,
and the answers are kept on disk: discovery and acquisition look at the same clips.
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from collections.abc import Collection, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from typing import Any
from urllib.parse import quote, urlsplit

from adh.contract import DiscoveryConstraints, JobSpec
from adh.discovery.agent import license_ok
from adh.net import PoliteFetcher, SourceExhaustedError
from adh.search import JsonCache

from ._http import get_json, new_client, user_cache_dir
from .openimages import FILLER, license_from_url, singular
from .provider import MediaHit, within_limits

logger = logging.getLogger(__name__)

_SITE = "https://archive.org"
_COLLECTION = "flickrvideo"
# Every licence in the collection; Flickr has stayed with version 2.0.
_LICENSE_URLS = tuple(
    f"https://creativecommons.org/licenses/{terms}/2.0/"
    for terms in ("by", "by-sa", "by-nc", "by-nd", "by-nc-sa", "by-nc-nd")
)
_FIELDS = ("identifier", "title", "subject", "creator", "licenseurl")
_ON_EVERY_CLIP = frozenset({"flickr", "video"})  # tags the collection adds itself
_MAX_RESULTS = 500  # "water" finds 401
_MAX_TAGS = 12
_ABREAST = 3
_INTERVAL_S = 0.25
_CHUNK = 64 * 1024
# What the media probe can read. The Archive also has AVI and WMV originals, and copies in Ogg.
_READABLE = (".mp4", ".m4v", ".mov", ".webm")
_MAX_SIDE = 1920
_WORD_RE = re.compile(r"\w+")


@dataclass
class InternetArchiveProvider:
    """Video search over the Flickr clips on archive.org."""

    client: Any = None
    cache: JsonCache = field(
        default_factory=lambda: JsonCache(user_cache_dir() / "internet_archive")
    )
    pace: PoliteFetcher = field(default_factory=lambda: PoliteFetcher(min_interval_s=_INTERVAL_S))
    license_urls: tuple[str, ...] = _LICENSE_URLS
    constraints: DiscoveryConstraints = field(default_factory=DiscoveryConstraints)
    #: The shipped video schema refuses less, after a model has spent a minute on the caption.
    #: The Archive's own copies are 640 wide, so this picks the file the author uploaded.
    min_width: int = 720
    max_bytes: int = 64 * 1024 * 1024  # 30 s of 1080p as cameras and phones record it
    supported_media_types: frozenset[str] = frozenset({"video"})

    def for_job(self, spec: JobSpec) -> InternetArchiveProvider | None:
        """Only what ``spec`` accepts, asked for as such; ``None`` when that is nothing.

        Two of three clips forbid commercial use or changes, and two of five are longer than
        30 s. Found out later, they would use up most of a search.
        """
        usable = tuple(u for u in self.license_urls if license_ok(license_from_url(u), spec))
        if not usable:
            return None
        return replace(
            self,
            client=self._http(),
            license_urls=usable,
            constraints=spec.discovery.constraints,
        )

    def search(
        self, query: str, *, limit: int, media_types: Collection[str] | None = None
    ) -> list[MediaHit]:
        """Clips about every word of ``query``, those named after it first."""
        words = [w for w in _WORD_RE.findall(query.lower()) if w not in FILLER]
        if not words or (media_types and "video" not in media_types):
            return []
        forms = [_forms(word) for word in words]
        clips = _ranked(self._matches(forms), forms)
        hits: list[MediaHit] = []
        with ThreadPoolExecutor(_ABREAST) as pool:
            for start in range(0, len(clips), _ABREAST):
                try:
                    looked_at = list(pool.map(self._hit, clips[start : start + _ABREAST]))
                except SourceExhaustedError as exc:
                    if not hits:
                        raise
                    logger.warning("Internet Archive: %s; going on with %d clips", exc, len(hits))
                    break
                hits += [h for h in looked_at if h and within_limits(h, self.constraints)]
                if len(hits) >= limit:
                    break
        return hits[:limit]

    def download(self, hit: MediaHit) -> Iterable[bytes]:
        with self._http().stream("GET", hit.download_url) as response:
            response.raise_for_status()
            yield from response.iter_bytes(chunk_size=_CHUNK)

    # ------------------------------------------------------------------ requests
    def _matches(self, forms: Sequence[Sequence[str]]) -> list[dict]:
        """All clips on the subject.

        Asked for at once, because the same search asked twice answers in another order, and a
        page of it would hold other clips each time.
        """
        about = " AND ".join(f"({' OR '.join(f)})" for f in forms)
        if len(forms) > 1:
            about = f"({about}) OR {_as_tag(forms)}"
        licenses = " OR ".join(f'"{url}"' for url in self.license_urls)
        payload = self._get(
            f"{_SITE}/advancedsearch.php",
            params={
                "q": f"({about}) AND collection:{_COLLECTION} AND licenseurl:({licenses})"
                # An item holds the original and smaller copies: far over the limit, both are.
                f" AND item_size:[1 TO {self.max_bytes * 3 // 2}]",
                "fl[]": list(_FIELDS),
                "rows": str(_MAX_RESULTS),
                "output": "json",
            },
            # A successful response says so when the search behind it is down.
            is_busy=lambda reply: "BACKEND_ERROR" in str(reply.get("error")),
        )
        if payload.get("error"):
            raise RuntimeError(f"Internet Archive search failed: {payload['error']}")
        return (payload.get("response") or {}).get("docs") or []

    def _files(self, identifier: str) -> list[dict]:
        """The readable video files of one item."""
        known = self.cache.get(identifier)
        if known is None:
            # An item that was withdrawn answers with an empty object.
            files = self._get(f"{_SITE}/metadata/{quote(identifier)}").get("files")
            known = [f for f in map(_video_file, files or []) if f]
            if files:
                self.cache.put(known, identifier)
        return known

    def _get(self, url: str, **kwargs: Any) -> Any:
        self.pace.admit(url, respect_robots=False)  # an API; robots.txt speaks to crawlers
        return get_json(self._http(), url, **kwargs)

    def _http(self):
        if self.client is None:
            self.client = new_client()
        return self.client

    # ------------------------------------------------------------------ mapping
    def _hit(self, clip: dict) -> MediaHit | None:
        identifier = clip["identifier"]
        try:
            files = self._files(identifier)
        except SourceExhaustedError:
            raise
        except Exception as exc:  # noqa: BLE001 - one unreadable item is not a failed search
            logger.warning("Internet Archive: skipping %s (%s)", identifier, exc)
            return None
        usable = [
            f
            for f in files
            if f["width"] >= self.min_width
            and max(f["width"], f["height"]) <= _MAX_SIDE
            and 0 < f["bytes"] <= self.max_bytes
        ]
        if not usable:
            return None
        file = max(usable, key=lambda f: (f["width"] * f["height"], -f["bytes"]))
        title = _text(clip.get("title")) or "Untitled"
        license_ = license_from_url(_text(clip.get("licenseurl")))
        return MediaHit(
            media_id=f"archive:{identifier}",
            page_url=f"{_SITE}/details/{quote(identifier)}",
            download_url=f"{_SITE}/download/{quote(identifier)}/{quote(file['name'])}",
            title=title,
            tags=tuple(_tags(clip)[:_MAX_TAGS]),
            duration_s=file["seconds"],
            width=file["width"],
            height=file["height"],
            license=license_,
            attribution=f'"{title}" by {_author(clip)}, {license_}, '
            "from Flickr via the Internet Archive",
        )


def _video_file(file: dict) -> dict | None:
    """What a choice between files needs, with the numbers as numbers; the API has them as text."""
    name = str(file.get("name") or "")
    if not name.lower().endswith(_READABLE):
        return None
    try:
        return {
            "name": name,
            "seconds": float(file["length"]),
            "width": int(file["width"]),
            "height": int(file["height"]),
            "bytes": int(file["size"]),
        }
    except (KeyError, TypeError, ValueError):
        return None  # without them it cannot be known to fit the job


def _ranked(clips: list[dict], forms: Sequence[Sequence[str]]) -> list[dict]:
    """Clips titled after the subject, then those tagged with it, then those that mention it.

    Among equals every uploader has a turn before one has a second, because a person's clips
    are often of one place on one day. Then the fewest tags go first: some people put every tag
    of a journey on each clip of it, so that a tree is tagged "river" and "rapids".
    """

    def named(clip: dict) -> int:
        title, tags = _text(clip.get("title")).lower(), {tag.lower() for tag in _tags(clip)}
        if _as_tag(forms) in tags:
            tags.update(form for of_word in forms for form in of_word)
        places = (set(_WORD_RE.findall(title)), tags)
        return sum(any(form in place for form in of_word) for of_word in forms for place in places)

    turns: Counter[str] = Counter()
    order = []
    for clip in sorted(clips, key=lambda c: (-named(c), len(_tags(c)), c["identifier"])):
        author = _text(clip.get("creator"))
        turns[author] += 1
        order.append((-named(clip), turns[author], clip))
    return [clip for *_, clip in sorted(order, key=lambda entry: entry[:2])]


def _forms(word: str) -> list[str]:
    """Singular and plural: the search finds 16 clips for "waterfalls", 74 for "waterfall"."""
    one = singular(word)
    return list(dict.fromkeys((word, one, f"{one}s")))


def _as_tag(forms: Sequence[Sequence[str]]) -> str:
    """ "ocean waves" as Flickr writes it in a tag: "oceanwaves"."""
    return "".join(of_word[0] for of_word in forms)


def _tags(clip: dict) -> list[str]:
    subject = clip.get("subject") or []
    tags = subject if isinstance(subject, list) else str(subject).split(";")
    return [tag for tag in tags if tag and tag.lower() not in _ON_EVERY_CLIP]


def _author(clip: dict) -> str:
    """The uploader's name; the Archive has the address of their page for some."""
    name = _text(clip.get("creator"))
    if name.startswith("http"):
        name = urlsplit(name).path.strip("/").rsplit("/", 1)[-1]
    return name or "unknown author"


def _text(value: Any) -> str:
    """A metadata field as text; one that was given twice comes as a list."""
    return ", ".join(map(str, value)) if isinstance(value, list) else str(value or "").strip()
