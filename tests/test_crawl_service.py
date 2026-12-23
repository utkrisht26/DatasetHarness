"""T2 acceptance tests for CrawlService — singleton, lock, timeout, recovery,
semaphore, SSRF/domain guards, close(). All run offline via an injected fake
crawler (no crawl4ai install required)."""

from __future__ import annotations

import asyncio
import ipaddress
import socket
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from adh.channels.web.internal.contracts import CrawlRequest
from adh.channels.web.internal.service import CrawlService, ServiceConfig, _is_blocked_ip
from adh.net import PoliteFetcher, SSRFPolicy


class _FakeMarkdown:
    def __init__(self, md: str):
        self.fit_markdown = md


class _FakeResult:
    def __init__(self, url: str, md: str):
        self.url = url
        self.markdown = _FakeMarkdown(md)
        self.status_code = 200


class FakeCrawler:
    """Async test double for AsyncWebCrawler with tunable behavior."""

    def __init__(self, *, arun_delay: float = 0.0, fail_times: int = 0, raise_exc=None):
        self.started = 0
        self.closed = 0
        self.calls = 0
        self.arun_delay = arun_delay
        self.fail_times = fail_times
        self.raise_exc = raise_exc
        self.max_in_flight = 0
        self._in_flight = 0

    async def start(self):
        self.started += 1

    async def close(self):
        self.closed += 1

    async def arun(self, url: str, config=None):
        self.calls += 1
        self._in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self._in_flight)
        try:
            if self.fail_times > 0:
                self.fail_times -= 1
                raise (self.raise_exc or ConnectionError("browser died"))
            if self.arun_delay:
                await asyncio.sleep(self.arun_delay)
            return _FakeResult(url, f"# content for {url}")
        finally:
            self._in_flight -= 1


# run_config not needed for the fake; return None to avoid importing crawl4ai
def _no_run_config(_req):
    return None


def _service(factory, **cfg) -> CrawlService:
    return CrawlService(
        ServiceConfig(**cfg),
        crawler_factory=factory,
        run_config_factory=_no_run_config,
    )


def _req(url="https://example.com/p", **kw) -> CrawlRequest:
    return CrawlRequest(url=url, **kw)


def test_module_imports_without_crawl4ai():
    # The whole point: importable offline (the import above already proves it).
    import adh.channels.web.internal.service as svc

    assert hasattr(svc, "CrawlService")


def test_singleton_reused_across_calls():
    fake = FakeCrawler()
    svc = _service(lambda: fake)
    try:
        r1 = svc.crawl(_req("https://example.com/1"))
        r2 = svc.crawl(_req("https://example.com/2"))
        assert r1.error is None and r2.error is None
        assert fake.started == 1  # initialized once
        assert fake.calls == 2
        assert r1.markdown.startswith("# content")
    finally:
        svc.close()


def test_concurrent_cold_start_initializes_once():
    created = []

    def factory():
        c = FakeCrawler(arun_delay=0.05)
        created.append(c)
        return c

    svc = _service(factory, max_concurrent_pages=8)
    try:
        with ThreadPoolExecutor(max_workers=8) as ex:
            results = list(ex.map(lambda i: svc.crawl(_req(f"https://example.com/{i}")), range(8)))
        assert all(r.error is None for r in results)
        # Exactly one crawler created and started despite concurrent cold-start.
        assert len(created) == 1
        assert created[0].started == 1
    finally:
        svc.close()


def test_timeout_returns_error_without_tearing_down_browser():
    fake = FakeCrawler(arun_delay=5.0)
    svc = _service(lambda: fake, request_timeout=0.2)
    try:
        r = svc.crawl(_req())
        assert r.error and "timed out" in r.error
        # browser preserved: a subsequent (fast) call reuses the same instance
        fake.arun_delay = 0.0
        r2 = svc.crawl(_req())
        assert r2.error is None
        assert fake.started == 1  # NOT re-initialized
    finally:
        svc.close()


def test_fatal_error_triggers_recovery_and_closes_old():
    fake = FakeCrawler(fail_times=1, raise_exc=ConnectionError("browser crashed"))
    created = [fake]

    def factory():
        if created:
            return created.pop(0)
        nxt = FakeCrawler()
        created_after.append(nxt)
        return nxt

    created_after: list[FakeCrawler] = []
    svc = _service(factory)
    try:
        r1 = svc.crawl(_req())  # fatal error -> recover
        assert r1.error and "crashed" in r1.error
        assert fake.closed == 1  # old crawler closed on recovery (no leak)
        r2 = svc.crawl(_req())  # re-init with a fresh crawler
        assert r2.error is None
        assert created_after and created_after[0].started == 1
    finally:
        svc.close()


def test_semaphore_caps_concurrency():
    fake = FakeCrawler(arun_delay=0.1)
    svc = _service(lambda: fake, max_concurrent_pages=2)
    try:
        with ThreadPoolExecutor(max_workers=6) as ex:
            list(ex.map(lambda i: svc.crawl(_req(f"https://example.com/{i}")), range(6)))
        assert fake.max_in_flight <= 2
    finally:
        svc.close()


@pytest.mark.parametrize(
    "url,kwargs,needle",
    [
        ("file:///etc/passwd", {}, "scheme"),
        ("https://reddit.com/x", {"exclude_domains": ("reddit.com",)}, "exclude_domains"),
        ("https://evil.com/x", {"include_domains": ("docs.rs",)}, "include_domains"),
        ("http://localhost/x", {}, "private/internal"),
        ("http://127.0.0.1/x", {}, "private/internal"),
        ("http://169.254.169.254/latest/meta-data", {}, "private/internal"),
    ],
)
def test_ssrf_and_domain_guards(url, kwargs, needle):
    fake = FakeCrawler()
    svc = _service(lambda: fake)
    try:
        r = svc.crawl(_req(url, **kwargs))
        assert r.error and needle in r.error
        assert fake.calls == 0  # never fetched
    finally:
        svc.close()


@pytest.mark.parametrize(
    "landed, kwargs, needle",
    [
        ("https://www.excluded.com/a", {"exclude_domains": ("excluded.com",)}, "exclude_domains"),
        ("https://elsewhere.org/a", {"include_domains": ("example.com",)}, "include_domains"),
        ("http://169.254.169.254/latest", {}, "SSRF guard"),
    ],
)
def test_a_redirect_does_not_lead_past_the_guards(landed, kwargs, needle):
    """Only the requested address was checked; the text of the other page was kept."""

    class Redirecting(FakeCrawler):
        async def arun(self, url, config=None):
            result = await super().arun(url, config)
            result.redirected_url = landed
            return result

    svc = _service(Redirecting)
    try:
        response = svc.crawl(_req(**kwargs))
        assert needle in (response.error or "")
        assert not response.markdown
    finally:
        svc.close()


def test_max_pages_safety_cap():
    fake = FakeCrawler()
    svc = _service(lambda: fake, max_pages_scraped=1)
    try:
        r1 = svc.crawl(_req("https://example.com/1"))
        r2 = svc.crawl(_req("https://example.com/2"))
        assert r1.error is None
        assert r2.error and "max_pages_scraped" in r2.error
    finally:
        svc.close()


# ------------------------------------------------------- DNS-resolution SSRF guard
class _StaticResolver:
    """Async host resolver backed by a fixed table; unmapped hosts look public."""

    def __init__(self, table: dict[str, list[str]] | None = None):
        self.table = table or {}
        self.queries: list[str] = []

    async def __call__(self, host: str) -> list[str]:
        self.queries.append(host)
        return self.table.get(host, ["93.184.216.34"])


def _resolved_service(factory, resolver, **cfg) -> CrawlService:
    return CrawlService(
        ServiceConfig(**cfg),
        crawler_factory=factory,
        run_config_factory=_no_run_config,
        host_resolver=resolver,
    )


@pytest.mark.parametrize(
    "resolved_ip,label",
    [
        ("169.254.169.254", "cloud IMDS"),
        ("10.0.0.5", "RFC1918 private"),
        ("127.0.0.1", "loopback"),
        ("::ffff:10.0.0.5", "IPv4-mapped private"),
        ("2002:a9fe:a9fe::1", "6to4-wrapped IMDS"),
        ("fd00::5", "IPv6 unique-local"),
    ],
)
def test_hostname_resolving_to_blocked_address_is_rejected(resolved_ip, label):
    """A hostname that *resolves* into a non-routable range is blocked before the
    browser dials — the DNS half of the SSRF guard (rebinding defense)."""
    fake = FakeCrawler()
    resolver = _StaticResolver({"rebind.example.com": [resolved_ip]})
    svc = _resolved_service(lambda: fake, resolver)
    try:
        r = svc.crawl(_req("http://rebind.example.com/page"))
        assert r.error and "private/internal" in r.error, f"{label}: {r.error}"
        assert fake.calls == 0  # browser never dialed
    finally:
        svc.close()


def test_publicly_resolving_hostname_is_fetched():
    fake = FakeCrawler()
    resolver = _StaticResolver({"example.com": ["93.184.216.34"]})
    svc = _resolved_service(lambda: fake, resolver)
    try:
        r = svc.crawl(_req())
        assert r.error is None
        assert fake.calls == 1
        assert resolver.queries == ["example.com"]
    finally:
        svc.close()


def test_literal_ip_urls_skip_the_resolver():
    fake = FakeCrawler()
    resolver = _StaticResolver()
    svc = _resolved_service(lambda: fake, resolver)
    try:
        r = svc.crawl(_req("https://93.184.216.34/page"))
        assert r.error is None  # public literal passes the sync guard
        assert resolver.queries == []  # nothing left to resolve
    finally:
        svc.close()


def test_unresolvable_hostname_fails_without_dialing():
    fake = FakeCrawler()
    svc = _resolved_service(lambda: fake, _no_dns)
    try:
        r = svc.crawl(_req("http://gone.example.com/x"))
        assert r.error and "resolve" in r.error
        assert fake.calls == 0
    finally:
        svc.close()


async def _no_dns(_host: str) -> list[str]:
    raise socket.gaierror(-2, "Name or service not known")


def test_unresolvable_hostname_is_left_to_a_configured_proxy(monkeypatch):
    # A network whose DNS only knows internal names: the proxy resolves public ones.
    # Refusing them here failed every page of every crawl.
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:3128")
    svc = _resolved_service(FakeCrawler, _no_dns)
    try:
        assert svc.crawl(_req()).error is None
    finally:
        svc.close()


@pytest.mark.parametrize("host", ["metadata.google.internal", "wiki", "printer.local"])
def test_an_internal_name_is_never_left_to_the_proxy(monkeypatch, host):
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:3128")
    fake = FakeCrawler()
    svc = _resolved_service(lambda: fake, _no_dns)
    try:
        assert "resolve" in svc.crawl(_req(f"https://{host}/x")).error
        assert fake.calls == 0
    finally:
        svc.close()


def test_a_private_answer_is_blocked_behind_a_proxy_too(monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:3128")
    svc = _resolved_service(FakeCrawler, _StaticResolver({"example.com": ["10.0.0.5"]}))
    try:
        assert "private/internal" in svc.crawl(_req()).error
    finally:
        svc.close()


def test_block_private_off_disables_resolution_guard():
    """block_private_addresses=False opts out end-to-end: no resolution, no block."""
    fake = FakeCrawler()
    resolver = _StaticResolver({"rebind.example.com": ["169.254.169.254"]})
    svc = _resolved_service(lambda: fake, resolver, block_private_addresses=False)
    try:
        r = svc.crawl(_req("http://rebind.example.com/page"))
        assert r.error is None
        assert resolver.queries == []
    finally:
        svc.close()


# ------------------------------------------------------------------- plain HTTP first
def _robots(text: str) -> PoliteFetcher:
    return PoliteFetcher(robots_loader=lambda _netloc: text, min_interval_s=0.0)


def test_the_browser_asks_robots_txt_first():
    # Crawl4AI's own check cannot see robots.txt through a proxy and then allows all.
    fake = FakeCrawler()
    svc = CrawlService(
        crawler_factory=lambda: fake,
        run_config_factory=_no_run_config,
        fetcher=_robots("User-agent: *\nDisallow: /private"),
    )
    try:
        assert "robots.txt" in svc.crawl(_req("https://example.com/private/x")).error
        assert fake.calls == 0
        opted_out = _req("https://example.com/private/x", respect_robots_txt=False)
        assert svc.crawl(opted_out).error is None
        assert svc.crawl(_req("https://example.com/open")).error is None
    finally:
        svc.close()


class _PlainCrawler(FakeCrawler):
    """Plain HTTP: ``shells`` are the pages that hold no text until scripts run."""

    def __init__(self, shells=()):
        super().__init__()
        self.shells = shells

    async def arun(self, url: str, config=None):
        result = await super().arun(url, config)
        result.needs_javascript = url in self.shells
        return result


def test_http_first_starts_the_browser_only_for_pages_drawn_by_scripts():
    browser, plain = FakeCrawler(), _PlainCrawler(shells=("https://example.com/app",))
    svc = CrawlService(
        ServiceConfig(http_first=True),
        crawler_factory=lambda: browser,
        http_crawler_factory=lambda: plain,
        run_config_factory=_no_run_config,
    )
    try:
        assert svc.crawl(_req("https://example.com/doc")).fetched_via == "http"
        assert browser.started == 0  # nothing to pay for yet
        assert svc.crawl(_req("https://example.com/app")).fetched_via == "browser"
        assert (browser.calls, plain.calls) == (1, 2)
    finally:
        svc.close()


HTML = """<html><head><title>Hygiene</title><script>track()</script></head><body>
<nav><a href="/">Home</a></nav><article><h1>Macro hygiene</h1><p>{text}</p>
<p>See <a href="next">the next chapter</a>.</p></article></body></html>"""


def _plain_crawl(url: str, html: str, browser: FakeCrawler | None = None):
    """Load ``url`` through the real plain-HTTP crawler over a canned response."""
    pytest.importorskip("crawl4ai")

    class _Client:
        def get(self, _url, headers=None):
            return SimpleNamespace(
                status_code=200,
                headers={"content-type": "text/html"},
                iter_bytes=lambda chunk_size=None: iter([html.encode()]),
            )

    fetcher = PoliteFetcher(
        client_factory=_Client,
        policy=SSRFPolicy(resolver=lambda _host: ["93.184.216.34"]),
        min_interval_s=0.0,
    )
    svc = CrawlService(
        ServiceConfig(http_first=True),
        crawler_factory=lambda: browser or FakeCrawler(),
        fetcher=fetcher,
    )
    try:
        return svc.crawl(_req(url))
    finally:
        svc.close()


def test_plain_http_extracts_text_and_resolves_links():
    page = _plain_crawl(
        "https://example.com/book/hygiene",
        HTML.format(text="Identifiers have syntax contexts. " * 20),
    )
    assert page.error is None and page.fetched_via == "http"
    assert "Identifiers have syntax contexts" in page.markdown
    assert "https://example.com/book/next" in [link.url for link in page.links]


def test_a_script_drawn_page_is_handed_to_the_browser():
    shell = "<html><body><div id=root></div><script src=/app.js></script></body></html>"
    browser = FakeCrawler()
    page = _plain_crawl("https://example.com/", shell, browser=browser)
    assert page.fetched_via == "browser" and browser.calls == 1


# --------------------------------------------------------------- blocked-IP predicate
@pytest.mark.parametrize(
    "addr,blocked",
    [
        ("8.8.8.8", False),
        ("2606:4700::1111", False),
        ("192.168.1.10", True),
        ("169.254.169.254", True),
        ("224.0.0.1", True),  # multicast
        ("0.0.0.0", True),  # unspecified
        ("fc00::1", True),  # IPv6 unique-local
        ("ff02::1", True),  # IPv6 multicast
        ("::ffff:192.168.1.10", True),  # IPv4-mapped private unwrap
        ("2002:7f00:0001::", True),  # 6to4 over loopback unwrap
    ],
)
def test_blocked_ip_predicate(addr, blocked):
    assert _is_blocked_ip(ipaddress.ip_address(addr)) is blocked


def test_close_is_idempotent():
    fake = FakeCrawler()
    svc = _service(lambda: fake)
    svc.crawl(_req())
    svc.close()
    svc.close()  # second close must be a no-op, not raise
    assert fake.closed == 1
    # calls after close return an error, not a hang
    r = svc.crawl(_req())
    assert r.error and "closed" in r.error
