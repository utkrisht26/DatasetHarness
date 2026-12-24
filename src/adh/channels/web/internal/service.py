"""Hardened Crawl4AI service bridge (T2).

A long-lived async event loop in a background thread exposing a *synchronous*
`crawl()` to the (synchronous) `WebChannel`, backed by a singleton browser. The
design from the B1 spike, hardened per the engineering review:

* background-loop singleton + sync entry via ``run_coroutine_threadsafe``
* ``asyncio.Lock`` around init so concurrent cold-starts don't double-launch
* timeout-bounded so the sync caller never hangs
* recovery on *fatal* (browser-dead) errors only — a single slow/bad URL does not
  tear down the shared browser; the old crawler is closed before re-init (no leak)
* a configurable concurrency semaphore (OOM floor)
* fetch-time enforcement of robots.txt, domain allow/deny, and an SSRF guard that
  covers both literal private addresses *and* hostnames resolving into them
  (DNS-rebinding defense; see :meth:`CrawlService._check_resolved_host`)
* optionally plain HTTP first (``ServiceConfig.http_first``), with the browser kept for
  pages that are empty until their scripts have run
* idempotent ``close()``

Crawl4AI is an **optional extra** (``adh[web]``): it is imported lazily inside the
default factory, so this module imports and unit-tests fine offline with an injected
fake crawler.
"""

from __future__ import annotations

import asyncio
import ipaddress
import logging
import socket
import threading
import time
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeoutError
from dataclasses import dataclass, replace
from typing import Awaitable, Callable, Optional, Protocol
from urllib.parse import urlparse

from adh.net import PageSkipped, PoliteFetcher, left_to_proxy, proxy_for
from adh.net import is_blocked_ip as _is_blocked_ip

from ..browser_setup import (
    browser_missing_message,
    install_command,
    is_browser_missing_error,
    summarize_error,
)
from .contracts import CrawlRequest, CrawlResponse, Outlink
from .plain_http import PlainHttpCrawler

logger = logging.getLogger(__name__)


async def _default_host_resolver(host: str) -> list[str]:
    """Resolve ``host`` to its addresses without blocking the event loop.

    Uses ``loop.getaddrinfo`` (the thread-pooled DNS path). Scope ids on
    link-local v6 results (``fe80::1%eth0``) are stripped so every entry parses.
    """
    encoded = host.encode("idna").decode("ascii")
    loop = asyncio.get_running_loop()
    infos = await loop.getaddrinfo(encoded, None, type=socket.SOCK_STREAM, proto=socket.IPPROTO_TCP)
    return [str(info[4][0]).split("%", 1)[0] for info in infos]


HostResolver = Callable[[str], Awaitable[list[str]]]


def _echo(request: CrawlRequest) -> dict:
    """Response kwargs mirrored from the request so the router can route results."""
    return {"aspect_id": request.aspect_id, "depth": request.depth}


def _extract_links(result: object) -> tuple[Outlink, ...]:
    """Best-effort outlink extraction (href + anchor text) for the frontier.

    Crawl4AI exposes ``result.links`` as ``{"internal": [...], "external": [...]}``
    where each entry is a dict carrying ``href`` (and usually ``text``/``title``).
    Anchor text feeds the relevance scorer. Stay defensive: anything we can't parse
    yields no links rather than raising (a bad links payload must not fail an
    otherwise-good crawl).
    """
    links = getattr(result, "links", None)
    if not links:
        return ()
    groups = links.values() if isinstance(links, dict) else [links]
    out: list[Outlink] = []
    seen: set[str] = set()
    for group in groups:
        if not isinstance(group, (list, tuple)):
            continue
        for item in group:
            href: str | None = None
            text = ""
            if isinstance(item, str):
                href = item
            elif isinstance(item, dict):
                href = item.get("href") or item.get("url")
                text = item.get("text") or item.get("title") or ""
            if isinstance(href, str) and href not in seen:
                seen.add(href)
                out.append(Outlink(url=href, text=text if isinstance(text, str) else ""))
    return tuple(out)  # dedupe by href, preserve discovery order


def _result_error(result: object) -> str | None:
    """The page-level error Crawl4AI reported on ``result``, if any.

    ``success`` is absent on test doubles; treat that as success.
    """
    if getattr(result, "success", True) is not False:
        return None
    message = getattr(result, "error_message", None)
    return str(message) if message else "The page could not be loaded"


class _Crawler(Protocol):
    """The slice of Crawl4AI's AsyncWebCrawler the service depends on."""

    async def start(self) -> object: ...
    async def close(self) -> object: ...
    async def arun(self, url: str, config: object | None = None) -> object: ...


# Factories let tests inject fakes; the defaults lazy-import crawl4ai.
CrawlerFactory = Callable[[], _Crawler]
RunConfigFactory = Callable[[CrawlRequest], object | None]


class Crawl4AIUnavailableError(RuntimeError):
    """Raised when the live web channel is used without the ``adh[web]`` extra."""


def _default_crawler_factory() -> _Crawler:
    try:
        from crawl4ai import AsyncWebCrawler, BrowserConfig
    except ImportError as exc:  # pragma: no cover - exercised only without the extra
        raise Crawl4AIUnavailableError(
            "crawl4ai is required for the live web channel; install with: pip install 'adh[web]'"
        ) from exc
    return AsyncWebCrawler(config=BrowserConfig())


def _default_http_crawler(fetcher: PoliteFetcher) -> _Crawler:
    """Pages over plain HTTP through ``fetcher``, with Crawl4AI extracting the text."""
    try:
        from crawl4ai import AsyncWebCrawler
        from crawl4ai.async_crawler_strategy import AsyncHTTPCrawlerStrategy
    except ImportError as exc:  # pragma: no cover - exercised only without the extra
        raise Crawl4AIUnavailableError(
            "crawl4ai is required for the live web channel; install with: pip install 'adh[web]'"
        ) from exc
    return PlainHttpCrawler(fetcher, AsyncWebCrawler(crawler_strategy=AsyncHTTPCrawlerStrategy()))


def _default_run_config(
    request: CrawlRequest,
) -> object:  # pragma: no cover - needs crawl4ai
    # crawl4ai 0.9 moved the content filter behind the markdown generator;
    # ``CrawlerRunConfig(content_filter=...)`` (the 0.8 signature) is gone. The
    # pruning filter still produces ``result.markdown.fit_markdown``.
    from crawl4ai import CrawlerRunConfig, ProxyConfig
    from crawl4ai.markdown_generation_strategy import DefaultMarkdownGenerator

    from .pruning import SentencePruningFilter

    # Neither the browser nor Crawl4AI reads the proxy variables by itself.
    proxy = proxy_for(request.url)
    return CrawlerRunConfig(
        proxy_config=ProxyConfig(server=proxy) if proxy else None,
        check_robots_txt=request.respect_robots_txt,
        verbose=False,
        markdown_generator=DefaultMarkdownGenerator(
            content_filter=SentencePruningFilter(threshold=0.48),
            # Links are collected separately. Their addresses are a quarter to 40% of a
            # page's text, and a model reading it pays for every character.
            options={"ignore_links": True, "ignore_images": True},
        ),
    )


@dataclass
class ServiceConfig:
    """Tunables. Defaults are hardware-safe for a typical laptop."""

    max_concurrent_pages: int = 4
    request_timeout: float = 60.0
    browser_init_timeout: float = 30.0
    # Service-level safety cap on total pages, distinct from (and complementary to)
    # the orchestrator's per-job circuit breaker. A backstop, not the primary bound.
    max_pages_scraped: int = 1000
    block_private_addresses: bool = True
    # When the Playwright browser is not installed, fetch over plain HTTP instead of
    # failing every page. The browser is retried every ``browser_retry_seconds``.
    http_fallback: bool = True
    # Load every page over plain HTTP and start the browser only for the ones that come
    # back empty because scripts draw them. Same text on ordinary pages, far less memory.
    http_first: bool = False
    # Seconds between two requests to one host (robots.txt Crawl-delay may ask for more).
    host_interval_s: float = 0.0
    browser_retry_seconds: float = 120.0


class CrawlService:
    """Thread-safe synchronous bridge to a singleton async browser."""

    def __init__(
        self,
        config: ServiceConfig | None = None,
        *,
        crawler_factory: CrawlerFactory | None = None,
        run_config_factory: RunConfigFactory | None = None,
        host_resolver: HostResolver | None = None,
        http_crawler_factory: CrawlerFactory | None = None,
        fetcher: PoliteFetcher | None = None,
    ) -> None:
        self.config = config or ServiceConfig()
        # Owns robots.txt and the pace per host, for plain fetches and the browser alike.
        self._fetcher = fetcher or PoliteFetcher(min_interval_s=self.config.host_interval_s)
        self._crawler_factory = crawler_factory or _default_crawler_factory
        self._http_crawler_factory = http_crawler_factory or (
            lambda: _default_http_crawler(self._fetcher)
        )
        self._run_config_factory = run_config_factory or _default_run_config
        # Injectable for tests; the default resolves via loop.getaddrinfo.
        self._resolve_host: HostResolver = host_resolver or _default_host_resolver

        self._loop = asyncio.new_event_loop()
        self._lock = asyncio.Lock()
        self._semaphore = asyncio.Semaphore(self.config.max_concurrent_pages)
        self._crawler: Optional[_Crawler] = None
        self._http_crawler: Optional[_Crawler] = None
        # Set while the browser is missing; ``None`` once a browser launch works.
        self._browser_missing_since: float | None = None
        self._browser_retry_at = 0.0
        self._pages_scraped = 0
        self._is_closing = False
        self._closed = False

        self._thread = threading.Thread(
            target=self._run_event_loop, name="crawl-service-loop", daemon=True
        )
        self._thread.start()

    # ------------------------------------------------------------------ loop
    def _run_event_loop(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

    # ------------------------------------------------------------------ crawler lifecycle
    async def _ensure_crawler(self) -> _Crawler:
        async with self._lock:
            if self._crawler is not None:
                return self._crawler
            logger.info("Initializing crawler singleton...")
            crawler = self._crawler_factory()
            await asyncio.wait_for(crawler.start(), timeout=self.config.browser_init_timeout)
            self._crawler = crawler
            return crawler

    async def _recover(self) -> None:
        """Tear down a (presumed dead) browser so the next request re-inits it.

        Closes the old instance first to avoid leaking a browser process.
        """
        async with self._lock:
            old, self._crawler = self._crawler, None
        if old is not None:
            try:
                await old.close()
            except Exception as exc:  # noqa: BLE001 - best-effort cleanup
                logger.warning("Error closing crawler during recovery: %s", exc)

    async def _ensure_http_crawler(self) -> _Crawler:
        async with self._lock:
            if self._http_crawler is not None:
                return self._http_crawler
            logger.info("Initializing plain-HTTP crawler...")
            crawler = self._http_crawler_factory()
            await asyncio.wait_for(crawler.start(), timeout=self.config.browser_init_timeout)
            self._http_crawler = crawler
            return crawler

    @property
    def browser_missing(self) -> bool:
        """True while the Playwright browser is known to be missing."""
        return self._browser_missing_since is not None

    @property
    def fallback_reason(self) -> str | None:
        """Plain-words note for callers while pages are fetched without a browser."""
        if self._browser_missing_since is None:
            return None
        if not self.config.http_fallback:
            return browser_missing_message()
        return (
            "Browser not installed, so pages are fetched over plain HTTP "
            f"(no JavaScript). Run: {install_command()}"
        )

    def _mark_browser_missing(self, raw: str) -> None:
        if self._browser_missing_since is None:
            logger.warning(
                "Playwright browser is not installed. Install it with: %s%s",
                install_command(),
                " (falling back to plain HTTP fetches meanwhile)"
                if self.config.http_fallback
                else "",
            )
            logger.debug("Browser launch error: %s", raw)
            self._browser_missing_since = time.monotonic()
        self._browser_retry_at = time.monotonic() + self.config.browser_retry_seconds

    def _use_browser(self) -> bool:
        if self._browser_missing_since is None or not self.config.http_fallback:
            return True
        return time.monotonic() >= self._browser_retry_at  # periodic re-try

    # ------------------------------------------------------------------ guards
    def _reject_reason(self, request: CrawlRequest) -> str | None:
        """Return why a URL must not be fetched, or ``None`` if allowed.

        Enforces scheme (SSRF), host presence, domain allow/deny, and (optionally)
        blocks private / loopback / link-local addresses (cloud-metadata SSRF).
        """
        parsed = urlparse(request.url)
        if parsed.scheme not in ("http", "https"):
            return f"blocked non-http(s) scheme: {parsed.scheme or 'none'!r}"
        host = (parsed.hostname or "").lower()
        if not host:
            return "blocked: URL has no host"

        excl = request.exclude_domains or ()
        if any(host == d.lower() or host.endswith("." + d.lower()) for d in excl):
            return f"blocked by exclude_domains: {host}"
        incl = request.include_domains or ()
        if incl and not any(host == d.lower() or host.endswith("." + d.lower()) for d in incl):
            return f"not in include_domains: {host}"

        if self.config.block_private_addresses and self._is_private_host(host):
            return f"blocked private/internal address (SSRF guard): {host}"
        return None

    @staticmethod
    def _is_private_host(host: str) -> bool:
        """Block localhost names + literal addresses in non-routable ranges.

        Literal IPs (including IPv4-mapped / 6to4-wrapped privates) are vetted
        here synchronously; hostnames get the same predicate applied to their
        resolved addresses at fetch time — see :meth:`_check_resolved_host`.
        """
        if host in ("localhost", "localhost.localdomain"):
            return True
        try:
            ip = ipaddress.ip_address(host)
        except ValueError:
            return False  # hostname; resolved and checked later in acrawl
        return _is_blocked_ip(ip)

    async def _check_resolved_host(self, url: str) -> str | None:
        """Resolve ``url``'s hostname and reject any non-routable address.

        Closes the DNS half of the SSRF guard: a hostname that *resolves* into a
        private/loopback/link-local range (cloud IMDS included) is blocked before
        the browser dials. Resolution runs on this loop via ``getaddrinfo``, so it
        never blocks the event-loop thread. Residual TOCTOU: the browser resolves
        independently when it connects, so a rebinding attacker must still win a
        race inside the check→connect gap — full pinning needs transport-level
        control Crawl4AI/Playwright does not expose. Browser-internal redirect
        hops face the same window.
        """
        host = (urlparse(url).hostname or "").lower()
        try:
            ipaddress.ip_address(host)
            return None  # literal IP: already vetted synchronously
        except ValueError:
            pass
        try:
            resolved = await self._resolve_host(host)
        except (OSError, UnicodeError) as exc:
            if left_to_proxy(url):
                return None  # the proxy resolves and dials it; we never connect directly
            logger.warning("DNS resolution failed for %s (%s): %s", url, host, exc)
            return (
                f"Could not resolve {host} (DNS lookup failed; check the address or your network)"
            )
        for raw in resolved:
            try:
                ip = ipaddress.ip_address(raw)
            except ValueError:
                continue  # unparseable resolver output; the dial itself will fail
            if _is_blocked_ip(ip):
                logger.warning("SSRF guard blocked %r: hostname %r resolves to %s", url, host, ip)
                return f"blocked private/internal address (SSRF guard): {host} resolves to {ip}"
        return None

    # ------------------------------------------------------------------ crawl
    async def acrawl(self, request: CrawlRequest) -> CrawlResponse:
        """Crawl one URL on the service's event loop.

        This is the async core. The router's worker coroutines await it directly
        (they already run on this loop); the synchronous :meth:`crawl` bridges to
        it from another thread. The shared browser, semaphore, guards, timeout and
        recovery all live here so both entry points share one hardened path.
        """
        if self._is_closing:
            return CrawlResponse(url=request.url, error="service is closing", **_echo(request))
        reason = self._reject_reason(request)
        if reason is not None:
            return CrawlResponse(url=request.url, error=reason, **_echo(request))
        if self.config.block_private_addresses:
            reason = await self._check_resolved_host(request.url)
            if reason is not None:
                return CrawlResponse(url=request.url, error=reason, **_echo(request))
        if self._pages_scraped >= self.config.max_pages_scraped:
            return CrawlResponse(
                url=request.url,
                error="service max_pages_scraped reached",
                **_echo(request),
            )

        async with self._semaphore:
            try:
                loaded = await self._load(request)
            except asyncio.TimeoutError:
                # Per-request timeout: do NOT tear down the shared browser.
                logger.warning("Crawl timed out for %s", request.url)
                return CrawlResponse(url=request.url, error="Page load timed out", **_echo(request))
            except PageSkipped as exc:  # robots.txt, asked before the browser dials
                return CrawlResponse(url=request.url, error=str(exc), **_echo(request))
            except Exception as exc:  # noqa: BLE001 - the browser was already recycled
                logger.warning("Crawl failed for %s: %s", request.url, exc)
                return CrawlResponse(
                    url=request.url, error=summarize_error(str(exc)), **_echo(request)
                )
            if loaded is None:
                return CrawlResponse(
                    url=request.url, error=browser_missing_message(), **_echo(request)
                )
            result, via = loaded

            error = _result_error(result)
            if error is not None:
                # Crawl4AI reports page-level failures (HTTP errors, robots.txt,
                # navigation errors) on the result instead of raising.
                logger.info("Crawl of %s returned an error: %s", request.url, error)
                return CrawlResponse(
                    url=request.url,
                    error=summarize_error(error),
                    status=getattr(result, "status_code", None),
                    fetched_via=via,
                    **_echo(request),
                )

            self._pages_scraped += 1
            landed = getattr(result, "redirected_url", None)
            if landed and landed != request.url:
                # A redirect must not lead where the address itself would be refused.
                reason = self._reject_reason(replace(request, url=landed))
                if reason is None and self.config.block_private_addresses:
                    reason = await self._check_resolved_host(landed)
                if reason is not None:
                    return CrawlResponse(
                        url=request.url, error=f"redirected: {reason}", **_echo(request)
                    )
            markdown = getattr(getattr(result, "markdown", None), "fit_markdown", "") or ""
            return CrawlResponse(
                url=request.url,
                markdown=markdown,
                # crawl4ai keeps the requested URL on ``result.url`` and the resolved,
                # post-redirect URL on ``result.redirected_url``. Provenance must record
                # where the content actually came from (the immutable version URL), so
                # prefer the redirected one.
                final_url=getattr(result, "redirected_url", None)
                or getattr(result, "url", None)
                or request.url,
                status=getattr(result, "status_code", None),
                links=_extract_links(result),
                fetched_via=via,
                **_echo(request),
            )

    async def _load(self, request: CrawlRequest) -> tuple[object, str] | None:
        """The page and how it was loaded; ``None`` when it takes a browser we lack."""
        plain: object | None = None
        if self.config.http_first or not self._use_browser():
            plain = await self._run_with(await self._ensure_http_crawler(), request)
            empty = getattr(plain, "needs_javascript", False)
            if not (empty and self.config.http_first and self._use_browser()):
                return plain, "http"
        rendered = await self._render(request)
        if rendered is not None:
            return rendered, "browser"
        if plain is None:
            if not self.config.http_fallback:
                return None
            plain = await self._run_with(await self._ensure_http_crawler(), request)
        return plain, "http"

    async def _render(self, request: CrawlRequest) -> object | None:
        """The page as the browser draws it, or ``None`` when no browser is installed.

        Any error but a timeout means the browser died: it is recycled, then re-raised.
        """
        await asyncio.to_thread(
            self._fetcher.admit, request.url, respect_robots=request.respect_robots_txt
        )
        try:
            result = await self._run_with(await self._ensure_crawler(), request)
            browser_error = _result_error(result)
            if is_browser_missing_error(browser_error):
                raise RuntimeError(browser_error)
        except asyncio.TimeoutError:
            raise
        except Exception as exc:  # noqa: BLE001 - classified here
            await self._recover()
            if not is_browser_missing_error(str(exc)):
                raise
            self._mark_browser_missing(str(exc))
            return None
        if self._browser_missing_since is not None:
            logger.info("Playwright browser is available again; using it.")
        self._browser_missing_since = None
        return result

    async def _run_with(self, crawler: _Crawler, request: CrawlRequest) -> object:
        run_cfg = self._run_config_factory(request)
        return await asyncio.wait_for(
            crawler.arun(url=request.url, config=run_cfg),
            timeout=self.config.request_timeout,
        )

    def run_coroutine(self, coro) -> "Future":
        """Schedule ``coro`` on the service loop; return its concurrent Future.

        The bridge other components (the router) use to drive async work on the
        singleton browser's loop without owning a second loop/thread. Raises
        ``RuntimeError`` if the loop is not running (closing/closed).
        """
        return asyncio.run_coroutine_threadsafe(coro, self._loop)

    def crawl(self, request: CrawlRequest) -> CrawlResponse:
        """Synchronous entry point. Never blocks the caller indefinitely."""
        if self._closed:
            return CrawlResponse(url=request.url, error="service is closed", **_echo(request))
        # Bridge budget covers worst case: init + request, plus headroom.
        budget = self.config.browser_init_timeout + self.config.request_timeout + 5.0
        try:
            future = self.run_coroutine(self.acrawl(request))
        except RuntimeError as exc:  # loop not running (closing/closed)
            return CrawlResponse(
                url=request.url, error=f"service unavailable: {exc}", **_echo(request)
            )
        try:
            return future.result(timeout=budget)
        except FutureTimeoutError:
            future.cancel()
            return CrawlResponse(
                url=request.url,
                error="request timed out at the bridge",
                **_echo(request),
            )
        except Exception as exc:  # noqa: BLE001 - surface as an error response
            return CrawlResponse(url=request.url, error=f"bridge error: {exc}", **_echo(request))

    # ------------------------------------------------------------------ shutdown
    def close(self) -> None:
        """Graceful, idempotent shutdown of the browser and the loop."""
        if self._closed:
            return
        self._closed = True
        self._is_closing = True

        async def _shutdown() -> None:
            if self._crawler is not None:
                try:
                    await self._crawler.close()
                except Exception as exc:  # noqa: BLE001 - best-effort
                    logger.warning("Error closing crawler on shutdown: %s", exc)
                self._crawler = None
            if self._http_crawler is not None:
                try:
                    await self._http_crawler.close()
                except Exception as exc:  # noqa: BLE001 - best-effort
                    logger.warning("Error closing HTTP crawler on shutdown: %s", exc)
                self._http_crawler = None

        try:
            fut = asyncio.run_coroutine_threadsafe(_shutdown(), self._loop)
            fut.result(timeout=self.config.browser_init_timeout)
        except (RuntimeError, FutureTimeoutError) as exc:
            logger.warning("Crawler shutdown incomplete: %s", exc)
        finally:
            self._loop.call_soon_threadsafe(self._loop.stop)
            self._thread.join(timeout=10.0)
            logger.info("CrawlService shut down.")
