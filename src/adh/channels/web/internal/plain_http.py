"""Browserless page loads: a polite HTTP GET, then Crawl4AI's own text extraction.

Most pages worth reading (documentation, articles, encyclopedias) are plain HTML. On a
sample of five such pages the extracted text was the same as Chrome's, without the
gigabyte of memory a browser takes from a model running on the same machine.

The download goes through :class:`~adh.net.PoliteFetcher` rather than Crawl4AI's HTTP
strategy, which follows redirects without an SSRF check, skips robots.txt behind a proxy,
and claims to be desktop Chrome.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any

from adh.net import PageSkipped, PoliteFetcher

# Fewer words than this on a page that runs scripts: the text is probably drawn by them.
_UNRENDERED_WORDS = 40


@dataclass(frozen=True)
class PlainPage:
    """The slice of a Crawl4AI result that :class:`CrawlService` reads."""

    url: str
    success: bool = True
    error_message: str | None = None
    status_code: int | None = None
    redirected_url: str | None = None
    markdown: Any = None
    links: dict = field(default_factory=dict)
    needs_javascript: bool = False


class PlainHttpCrawler:
    """Stands in for ``AsyncWebCrawler`` without launching a browser."""

    def __init__(self, fetcher: PoliteFetcher, extractor: Any) -> None:
        self._fetcher = fetcher
        self._extractor = extractor  # an AsyncWebCrawler that is only ever given raw HTML

    async def start(self) -> None:
        await self._extractor.start()

    async def close(self) -> None:
        await self._extractor.close()

    async def arun(self, url: str, config: Any = None) -> PlainPage:
        try:
            page = await asyncio.to_thread(
                self._fetcher.fetch_page,
                url,
                respect_robots=getattr(config, "check_robots_txt", True),
            )
        except PageSkipped as exc:
            return PlainPage(url, success=False, error_message=str(exc), status_code=exc.status)
        except Exception as exc:  # noqa: BLE001 - one unreachable page, not a dead crawler
            return PlainPage(url, success=False, error_message=str(exc) or type(exc).__name__)
        result = await self._extractor.arun(
            url="raw:" + page.html, config=config.clone(base_url=page.url)
        )
        if not result.success:
            return PlainPage(url, success=False, error_message=result.error_message)
        words = len((result.markdown.raw_markdown or "").split())
        return PlainPage(
            url,
            status_code=page.status,
            redirected_url=page.url,
            markdown=result.markdown,
            links=result.links,
            needs_javascript=words < _UNRENDERED_WORDS and "<script" in page.html,
        )
