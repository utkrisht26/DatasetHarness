"""A missing Playwright browser must never look like a successful crawl.

Covers: readable error wording (no ASCII banner), the plain-HTTP fallback, job
status when every fetch fails, one "running" event per fetch, and the startup
browser preflight. Fully offline: fake crawlers and a fake DNS resolver.
"""

from __future__ import annotations

import time

from fastapi.testclient import TestClient

from adh.channels.web import Crawl4AIContentFetcher
from adh.channels.web.app import create_app as create_crawl_app
from adh.channels.web.browser_setup import (
    BrowserPreflight,
    BrowserStatus,
    install_command,
    is_browser_missing_error,
    summarize_error,
)
from adh.channels.web.internal.contracts import CrawlRequest
from adh.channels.web.internal.service import CrawlService, ServiceConfig

# What Playwright actually raises when its Chromium build is not on disk.
_PLAYWRIGHT_MISSING = (
    "BrowserType.launch: Executable doesn't exist at "
    "C:\\Users\\me\\AppData\\Local\\ms-playwright\\chromium-1223\\chrome-win64\\chrome.exe\n"
    "╔════════════════════════════════════════════════════════════╗\n"
    "║ Looks like Playwright was just installed or updated.       ║\n"
    "║ Please run the following command to download new browsers: ║\n"
    "║                                                            ║\n"
    "║     playwright install                                     ║\n"
    "║                                                            ║\n"
    "║ <3 Playwright Team                                         ║\n"
    "╚════════════════════════════════════════════════════════════╝"
)


async def _public_resolver(_host: str) -> list[str]:
    return ["93.184.216.34"]


class _Md:
    def __init__(self, md: str):
        self.fit_markdown = md


class _Result:
    def __init__(self, url: str, md: str, links=(), success=True, error_message=None):
        self.url = url
        self.markdown = _Md(md)
        self.status_code = 200 if success else None
        self.links = {"internal": [{"href": h, "text": "next"} for h in links]}
        self.success = success
        self.error_message = error_message


class _MissingBrowser:
    """A browser crawler whose launch fails the way a missing Chromium does."""

    def __init__(self):
        self.starts = 0

    async def start(self):
        self.starts += 1
        raise RuntimeError(_PLAYWRIGHT_MISSING)

    async def close(self):
        return None

    async def arun(self, url, config=None):  # pragma: no cover - never reached
        raise AssertionError("start() failed; arun must not run")


class _HttpCrawler:
    def __init__(self, pages: dict[str, tuple[str, list[str]]]):
        self.pages = pages
        self.calls: list[str] = []

    async def start(self):
        return None

    async def close(self):
        return None

    async def arun(self, url, config=None):
        self.calls.append(url)
        md, links = self.pages.get(url, ("", []))
        return _Result(url, md, links)


def _service(browser, http=None, **cfg) -> CrawlService:
    return CrawlService(
        ServiceConfig(**cfg),
        crawler_factory=lambda: browser,
        http_crawler_factory=(lambda: http) if http is not None else None,
        run_config_factory=lambda _req: None,
        host_resolver=_public_resolver,
    )


# --------------------------------------------------------------------- wording
def test_browser_missing_error_becomes_one_readable_line():
    assert is_browser_missing_error(_PLAYWRIGHT_MISSING)
    msg = summarize_error(_PLAYWRIGHT_MISSING)
    assert msg == f"Browser not installed. Run: {install_command()}"
    assert "-m playwright install chromium" in msg
    assert "╔" not in msg and "║" not in msg and "\n" not in msg


def test_other_errors_lose_the_banner_and_are_capped():
    raw = "net::ERR_NAME_NOT_RESOLVED at https://x.test/\n╔═══╗\n║ box ║\n╚═══╝"
    assert summarize_error(raw) == "net::ERR_NAME_NOT_RESOLVED at https://x.test/"
    assert len(summarize_error("x" * 1000)) <= 240
    assert summarize_error("") == "Unknown error"


# --------------------------------------------------------------------- service
def test_missing_browser_falls_back_to_plain_http():
    browser = _MissingBrowser()
    http = _HttpCrawler({"https://ex.com/a": ("# hello", [])})
    svc = _service(browser, http)
    try:
        r = svc.crawl(CrawlRequest(url="https://ex.com/a"))
        assert r.error is None and r.markdown == "# hello"
        assert r.fetched_via == "http"
        assert svc.browser_missing
        assert "plain HTTP" in (svc.fallback_reason or "")
        # The next request skips the (known-missing) browser entirely.
        r2 = svc.crawl(CrawlRequest(url="https://ex.com/a"))
        assert r2.fetched_via == "http" and browser.starts == 1
    finally:
        svc.close()


def test_missing_browser_without_fallback_is_a_clear_error():
    svc = _service(_MissingBrowser(), http_fallback=False)
    try:
        r = svc.crawl(CrawlRequest(url="https://ex.com/a"))
        assert r.error == f"Browser not installed. Run: {install_command()}"
    finally:
        svc.close()


def test_unsuccessful_result_is_reported_as_an_error():
    class _Fails(_HttpCrawler):
        async def arun(self, url, config=None):
            return _Result(url, "", success=False, error_message="Access denied by robots.txt")

    svc = _service(_Fails({}))
    try:
        r = svc.crawl(CrawlRequest(url="https://ex.com/a"))
        assert r.error == "Access denied by robots.txt"
    finally:
        svc.close()


# --------------------------------------------------------------------- jobs
def _app(browser, http=None, **cfg):
    fetcher = Crawl4AIContentFetcher(
        crawler_factory=lambda: browser,
        run_config_factory=lambda _req: None,
    )
    service = fetcher._ensure_service()
    service._resolve_host = _public_resolver
    if http is not None:
        service._http_crawler_factory = lambda: http
    service.config.http_fallback = cfg.get("http_fallback", True)
    return create_crawl_app(fetcher)


def _await_job(client, job_id: str, timeout: float = 10.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] in ("succeeded", "failed", "cancelled"):
            return job
        time.sleep(0.02)
    raise AssertionError(f"job {job_id} did not finish")


def _submit(client, url="https://ex.com/a") -> dict:
    r = client.post(
        "/api/jobs", json={"url": url, "judge": "none", "saturation": False, "max_pages": 5}
    )
    return _await_job(client, r.json()["job_id"])


def test_job_where_every_fetch_fails_ends_failed_with_a_reason():
    with TestClient(_app(_MissingBrowser(), http_fallback=False)) as client:
        job = _submit(client)
        assert job["status"] == "failed"
        assert job["n_pages"] == 0
        assert job["pages_fetched"] == 1 and job["pages_failed"] == 1
        assert "Browser not installed" in job["error"]
        assert "╔" not in job["error"]
        events = client.get(f"/api/jobs/{job['job_id']}/events").json()["events"]
        verdicts = [e["verdict"] for e in events]
        assert verdicts.count("running") == 1  # the seed is not listed twice
        failed = [e for e in events if e["verdict"] == "failed"]
        assert failed and failed[0]["metadata"]["error"].startswith("Browser not installed")
        summary = client.get("/api/jobs").json()[0]
        assert summary["status"] == "failed" and summary["error"] == job["error"]


def test_job_succeeds_over_http_fallback_with_a_warning():
    http = _HttpCrawler(
        {
            "https://ex.com/a": ("# seed page with words", ["https://ex.com/b"]),
            "https://ex.com/b": ("# second page with words", []),
        }
    )
    with TestClient(_app(_MissingBrowser(), http)) as client:
        job = _submit(client)
        assert job["status"] == "succeeded"
        assert job["n_pages"] == 2
        assert "plain HTTP" in (job["warning"] or "")
        events = client.get(f"/api/jobs/{job['job_id']}/events").json()["events"]
        assert sum(e["verdict"] == "warning" for e in events) == 1


def test_partial_failure_succeeds_with_a_count_warning():
    class _Partial(_HttpCrawler):
        async def start(self):
            return None

        async def arun(self, url, config=None):
            if url.endswith("/b"):
                return _Result(url, "", success=False, error_message="404 Not Found")
            return await super().arun(url, config)

    browser = _Partial({"https://ex.com/a": ("# seed page", ["https://ex.com/b"])})
    with TestClient(_app(browser)) as client:
        job = _submit(client)
        assert job["status"] == "succeeded"
        assert job["pages_failed"] == 1
        assert "1 of 2 pages failed to load" in job["warning"]


# --------------------------------------------------------------------- preflight
def test_preflight_auto_installs_a_missing_browser():
    states = iter(
        [
            BrowserStatus("missing", "Browser not installed", checked_at=time.time()),
            BrowserStatus("ready", "Browser installed", "/x/chrome", checked_at=time.time()),
        ]
    )
    installs = []
    pre = BrowserPreflight(
        auto_install=True,
        checker=lambda: next(states),
        installer=lambda: installs.append(1) or (True, "installed"),
    )
    status = pre.run(install=True)
    assert status.state == "ready" and installs == [1]


def test_preflight_reports_a_failed_install_with_the_command():
    pre = BrowserPreflight(
        checker=lambda: BrowserStatus("missing", "Browser not installed", checked_at=time.time()),
        installer=lambda: (False, "network unreachable"),
    )
    status = pre.run(install=True)
    assert status.state == "install_failed"
    assert "network unreachable" in status.message and install_command() in status.message


def test_gateway_healthz_reports_browser_state(tmp_path):
    from adh.service.app import create_app

    pre = BrowserPreflight(
        checker=lambda: BrowserStatus(
            "missing", "Browser not installed. Run: x", "/secret/path", checked_at=time.time()
        )
    )
    pre.run(install=False)
    fetcher = Crawl4AIContentFetcher(crawler_factory=_MissingBrowser)
    app = create_app(
        runs_dir=tmp_path, discovery_model=None, fetcher=fetcher, browser_preflight=pre
    )
    with TestClient(app) as client:
        browser = client.get("/api/healthz").json()["browser"]
    assert browser["state"] in ("missing", "checking")
    assert "executable" not in browser


# --------------------------------------------------------------------- live kept pages
def test_kept_pages_show_while_the_crawl_is_running():
    import asyncio
    import threading

    release = threading.Event()

    class _Slow(_HttpCrawler):
        async def arun(self, url, config=None):
            if url.endswith("/b"):
                while not release.is_set():  # hold the crawl open after the seed
                    await asyncio.sleep(0.01)
            return await super().arun(url, config)

    browser = _Slow(
        {
            "https://ex.com/a": ("# seed page with words", ["https://ex.com/b"]),
            "https://ex.com/b": ("# second page with words", []),
        }
    )
    with TestClient(_app(browser)) as client:
        r = client.post(
            "/api/jobs",
            json={"url": "https://ex.com/a", "judge": "none", "saturation": False, "max_pages": 5},
        )
        job_id = r.json()["job_id"]
        try:
            deadline = time.monotonic() + 5
            live = None
            while time.monotonic() < deadline:
                live = client.get(f"/api/jobs/{job_id}").json()
                if live["n_pages"] >= 1:
                    break
                time.sleep(0.02)
            assert live is not None and live["status"] == "running"
            assert live["n_pages"] == 1 and live["pages"][0]["url"] == "https://ex.com/a"
            assert client.get("/api/jobs").json()[0]["n_pages"] == 1
        finally:
            release.set()  # never leave the worker blocked, even on failure
        done = _await_job(client, job_id)
        assert done["status"] == "succeeded" and done["n_pages"] == 2
