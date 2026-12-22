"""Wikimedia Commons provider — keyless full-text search over free-licensed images.

Commons covers what a fixed label set cannot (named landmarks, instruments, species).
Every file states its licence, so hits carry a real one. Images are fetched as 1280 px
renditions: originals are often tens of megabytes and are not needed to train a caption
model.

The API is shared and rate limited per address; see :mod:`._http` for how that is
handled. It reports errors, "search is too busy" included, in the body of a 200 response,
so those are checked for: read as a result, they would look like "no such pictures".
"""

from __future__ import annotations

import html
import re
from collections.abc import Collection, Iterable
from dataclasses import dataclass
from typing import Any

from ._http import get_json, new_client
from .provider import MediaHit

_API_URL = "https://commons.wikimedia.org/w/api.php"
_MAX_RESULTS = 50
_RENDITION_WIDTH = 1280
_CHUNK = 64 * 1024
_BUSY_RE = re.compile(r"busy|ratelimited|maxlag")
_TAG_RE = re.compile(r"<[^>]+>")
_IMAGE_MIMES = frozenset({"image/jpeg", "image/png", "image/webp"})


@dataclass
class CommonsImageProvider:
    """Free-licensed image search on commons.wikimedia.org."""

    client: Any = None
    supported_media_types: frozenset[str] = frozenset({"image"})

    def search(
        self, query: str, *, limit: int, media_types: Collection[str] | None = None
    ) -> list[MediaHit]:
        if media_types and "image" not in media_types:
            return []
        payload = get_json(
            self._http(),
            _API_URL,
            params={
                "action": "query",
                "format": "json",
                "formatversion": "2",
                "generator": "search",
                "gsrsearch": f"filetype:bitmap {query}",
                "gsrnamespace": "6",
                "gsrlimit": str(min(max(limit, 1), _MAX_RESULTS)),
                "prop": "imageinfo",
                "iiprop": "url|size|mime|extmetadata",
                "iiurlwidth": str(_RENDITION_WIDTH),
                "iiextmetadatafilter": "LicenseShortName|Artist",
            },
            is_busy=lambda reply: bool(_BUSY_RE.search(_error(reply, "code"))),
        )
        if payload.get("error"):
            raise RuntimeError(f"Wikimedia Commons search failed: {_error(payload, 'info')}")
        pages = (payload.get("query") or {}).get("pages") or []
        ranked = sorted(pages, key=lambda page: page.get("index", 0))
        hits = (_hit(page) for page in ranked)
        return [hit for hit in hits if hit is not None][:limit]

    def download(self, hit: MediaHit) -> Iterable[bytes]:
        with self._http().stream("GET", hit.download_url) as response:
            response.raise_for_status()
            yield from response.iter_bytes(chunk_size=_CHUNK)

    def _http(self):
        if self.client is None:
            self.client = new_client()
        return self.client


def _error(payload: dict, field: str) -> str:
    return str((payload.get("error") or {}).get(field) or "")


def _hit(page: dict) -> MediaHit | None:
    info = (page.get("imageinfo") or [{}])[0]
    if info.get("mime") not in _IMAGE_MIMES or not (info.get("thumburl") or info.get("url")):
        return None
    meta = info.get("extmetadata") or {}
    title = re.sub(r"\.\w+$", "", str(page.get("title", "")).removeprefix("File:"))
    short_name = _plain(meta, "LicenseShortName")
    artist = _plain(meta, "Artist") or "unknown author"
    scaled = bool(info.get("thumburl"))
    return MediaHit(
        media_id=f"commons:{page.get('pageid', title)}",
        page_url=str(info.get("descriptionurl") or ""),
        download_url=str(info.get("thumburl") or info["url"]),
        title=title,
        width=int(info.get("thumbwidth" if scaled else "width") or 0),
        height=int(info.get("thumbheight" if scaled else "height") or 0),
        license=_license(short_name),
        attribution=f'"{title}" by {artist}, {short_name or "licence not stated"}, '
        "via Wikimedia Commons",
        media_type="image",
    )


def _plain(meta: dict, key: str) -> str:
    """A metadata field as text; Commons returns HTML."""
    value = str((meta.get(key) or {}).get("value") or "")
    return " ".join(html.unescape(_TAG_RE.sub(" ", value)).split())


def _license(short_name: str) -> str:
    """Commons' display name as a licence id ("CC BY-SA 4.0" -> "CC-BY-SA-4.0")."""
    name = short_name.strip().lower()
    if name in {"public domain", "pd", "no restrictions"}:
        return "public-domain"
    if name.startswith(("cc0", "cc-zero")):
        return "CC0-1.0"
    match = re.fullmatch(r"cc[ -](by(?:-(?:sa|nc|nd))*)[ -]([\d.]+)(?: [a-z]{2,3})?", name)
    return f"CC-{match.group(1).upper()}-{match.group(2)}" if match else "unknown"
