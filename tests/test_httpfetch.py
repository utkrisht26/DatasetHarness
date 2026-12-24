"""Shared polite-fetch plumbing — SSRF guards, robots.txt, spacing, size caps.

Offline: fake HTTP clients/resolvers/clocks exercise every policy branch with
zero network. The real stack (httpx + socket DNS) is wired identically at
runtime; only the seams differ.
"""

from __future__ import annotations

import logging
import socket
from types import SimpleNamespace

import pytest

from adh.net import httpfetch
from adh.net.httpfetch import (
    OversizedAssetError,
    PageSkipped,
    PoliteFetcher,
    SSRFPolicy,
    UnsupportedContentType,
    UrlBlocked,
    decode_html,
    retry_after_seconds,
)


class FakeResponse:
    def __init__(
        self,
        *,
        status_code: int = 200,
        headers: dict[str, str] | None = None,
        body: bytes = b"",
        chunks: list[bytes] | None = None,
        peername: tuple[str, int] | None = None,
    ):
        self.status_code = status_code
        self.headers = {k.lower(): v for k, v in (headers or {}).items()}
        self._chunks = chunks if chunks is not None else ([body] if body else [])
        self._iterated = False
        self.extensions: dict = {}
        if peername is not None:
            self.extensions["network_stream"] = SimpleNamespace(
                get_extra_info=lambda key, default=None: peername if key == "peername" else default
            )

    def iter_bytes(self, chunk_size: int = 65536):
        self._iterated = True
        for chunk in self._chunks:
            for i in range(0, len(chunk), chunk_size):
                yield chunk[i : i + chunk_size]


class FakeClient:
    """Routes URLs to canned responses and records every request."""

    def __init__(self, responses: dict[str, FakeResponse]):
        self.responses = responses
        self.calls: list[tuple[str, dict]] = []

    def get(self, url: str, headers: dict | None = None):
        self.calls.append((url, dict(headers or {})))
        hit = self.responses.get(url)
        if hit is None:
            raise AssertionError(f"unexpected request to {url!r}")
        return hit


PUBLIC_IPS = ["93.184.216.34", "2606:2800:220:1:248:1893:25c8:1946"]


class FakeClock:
    """Monotonic clock advanced by the injected sleeper (deterministic spacing)."""

    def __init__(self, start: float = 1000.0):
        self.now = start
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.now

    def sleeper(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


ROBOTS_ALLOW_ALL = "User-agent: *\nAllow: /"


def _policy(resolver_map: dict[str, list[str]] | None = None) -> SSRFPolicy:
    return SSRFPolicy(
        resolver=(lambda host: resolver_map.get(host, PUBLIC_IPS))
        if resolver_map is not None
        else (lambda host: PUBLIC_IPS)
    )


def _fetcher(
    client: FakeClient,
    *,
    robots: dict[str, str | None] | None = None,
    policy: SSRFPolicy | None = None,
    **over,
) -> tuple[PoliteFetcher, FakeClient, FakeClock]:
    time = FakeClock()
    robots_map = {"example.com": ROBOTS_ALLOW_ALL} if robots is None else robots
    kwargs = dict(
        client_factory=lambda: client,
        policy=policy or _policy(),
        robots_loader=lambda netloc: robots_map.get(netloc, None),
        clock=time.clock,
        sleeper=time.sleeper,
        min_interval_s=1.0,
    )
    kwargs.update(over)
    return PoliteFetcher(**kwargs), client, time


HTML_HEADERS = {"content-type": "text/html; charset=utf-8"}


# ------------------------------------------------------------------- spacing
def test_same_netloc_requests_are_spaced():
    client = FakeClient(
        {
            "https://example.com/a": FakeResponse(headers=HTML_HEADERS, body=b"<html>a</html>"),
            "https://example.com/b": FakeResponse(headers=HTML_HEADERS, body=b"<html>b</html>"),
        }
    )
    fetcher, _, time = _fetcher(client)

    assert fetcher.fetch_html("https://example.com/a") == "<html>a</html>"
    assert fetcher.fetch_html("https://example.com/b") == "<html>b</html>"
    assert time.sleeps == [1.0]


def test_distinct_netlocs_need_no_spacing():
    client = FakeClient(
        {
            "https://a.example/x": FakeResponse(headers=HTML_HEADERS, body=b"a"),
            "https://b.example/y": FakeResponse(headers=HTML_HEADERS, body=b"b"),
        }
    )
    fetcher, _, time = _fetcher(client)

    fetcher.fetch_html("https://a.example/x")
    fetcher.fetch_html("https://b.example/y")

    assert time.sleeps == []


def test_crawl_delay_is_honored_but_capped():
    client = FakeClient({"https://slow.example/p": FakeResponse(headers=HTML_HEADERS, body=b"x")})
    robots = {"slow.example": "User-agent: *\nCrawl-delay: 30\nAllow: /"}
    fetcher, _, time = _fetcher(client, robots=robots, max_crawl_delay_s=10.0)

    fetcher.fetch_html("https://slow.example/p")

    assert time.sleeps == []  # first request to the netloc needs no wait
    fetcher.fetch_html("https://slow.example/p")
    assert time.sleeps == [10.0]  # 30s demand capped at the configured ceiling


def test_crawl_delay_below_interval_still_applies():
    client = FakeClient({"https://mid.example/p": FakeResponse(headers=HTML_HEADERS, body=b"x")})
    robots = {"mid.example": "User-agent: *\nCrawl-delay: 3\nAllow: /"}
    fetcher, _, time = _fetcher(client, robots=robots, min_interval_s=1.0)

    fetcher.fetch_html("https://mid.example/p")
    fetcher.fetch_html("https://mid.example/p")

    assert time.sleeps == [3.0]


# -------------------------------------------------------------------- robots
def test_disallowed_path_is_skipped_without_a_request():
    client = FakeClient({})
    robots = {"example.com": "User-agent: *\nDisallow: /private/"}
    fetcher, _, _ = _fetcher(client, robots=robots)

    assert fetcher.fetch_html("https://example.com/private/page") is None
    assert client.calls == []


def test_unreachable_robots_defaults_to_allow_all_with_warning(caplog):
    client = FakeClient(
        {"https://noregistry.example/p": FakeResponse(headers=HTML_HEADERS, body=b"<html/>")}
    )
    fetcher, _, _ = _fetcher(client, robots={"example.com": ROBOTS_ALLOW_ALL})

    with caplog.at_level(logging.WARNING):
        out = fetcher.fetch_html("https://noregistry.example/p")

    assert out == "<html/>"
    assert any("robots" in r.getMessage().lower() for r in caplog.records)


# ---------------------------------------------------------------------- ssrf
def test_private_dns_resolution_is_blocked(caplog):
    client = FakeClient({})
    policy = _policy({"intranet.example": ["127.0.0.1"]})
    fetcher, _, _ = _fetcher(client, policy=policy)

    with caplog.at_level(logging.WARNING):
        with pytest.raises(UrlBlocked, match="blocked"):
            fetcher.fetch_html("https://intranet.example/p")

    assert client.calls == []


def test_metadata_ip_and_loopback_are_blocked():
    policy = SSRFPolicy(resolver=lambda host: ["169.254.169.254"])
    with pytest.raises(UrlBlocked):
        policy.validate("http://evil.example/latest/meta-data")


def test_non_http_scheme_is_blocked():
    with pytest.raises(UrlBlocked, match="scheme"):
        SSRFPolicy(resolver=lambda host: PUBLIC_IPS).validate("ftp://example.com/file")


def test_redirect_hop_is_revalidated():
    client = FakeClient(
        {
            "https://open.example/start": FakeResponse(
                status_code=302, headers={"location": "https://rebind.example/next"}
            ),
        }
    )

    class RebindingResolver:
        def __call__(self, host: str) -> list[str]:
            return ["93.184.216.34"] if host == "open.example" else ["10.0.0.7"]

    policy = SSRFPolicy(resolver=RebindingResolver())
    fetcher, client, _ = _fetcher(client, policy=policy)

    with pytest.raises(UrlBlocked):
        fetcher.fetch_html("https://open.example/start")


def test_peer_ip_mismatch_blocks_before_body_is_read():
    # DNS said public, the socket connected to an RFC1918 address: rebinding.
    evil = FakeResponse(
        headers=HTML_HEADERS, body=b"<html>stolen</html>", peername=("192.168.1.10", 443)
    )
    client = FakeClient({"https://sneaky.example/p": evil})
    fetcher, _, _ = _fetcher(client)

    with pytest.raises(UrlBlocked):
        fetcher.fetch_html("https://sneaky.example/p")

    assert evil._iterated is False


# --------------------------------------------------------------- fetch_html
def test_non_html_content_type_is_skipped(caplog):
    client = FakeClient(
        {
            "https://example.com/api": FakeResponse(
                headers={"content-type": "application/json"}, body=b"{}"
            )
        }
    )
    fetcher, _, _ = _fetcher(client)

    with caplog.at_level(logging.WARNING):
        assert fetcher.fetch_html("https://example.com/api") is None
    assert any("content-type" in r.getMessage().lower() for r in caplog.records)


def test_http_error_status_is_skipped(caplog):
    client = FakeClient({"https://example.com/gone": FakeResponse(status_code=404)})
    fetcher, _, _ = _fetcher(client)

    with caplog.at_level(logging.WARNING):
        assert fetcher.fetch_html("https://example.com/gone") is None


def test_fetch_html_caps_the_body(caplog):
    big = b"<html>" + b"x" * 5000 + b"</html>"
    client = FakeClient({"https://example.com/big": FakeResponse(headers=HTML_HEADERS, body=big)})
    fetcher, _, _ = _fetcher(client, max_chars=1000)

    with caplog.at_level(logging.WARNING):
        out = fetcher.fetch_html("https://example.com/big")

    assert out is not None and len(out) <= 1000
    assert any("truncated" in r.getMessage().lower() for r in caplog.records)


# -------------------------------------------------------------------- stream
def test_stream_rejects_oversize_content_length_upfront():
    client = FakeClient(
        {
            "https://cdn.example/huge.mp4": FakeResponse(
                headers={"content-type": "video/mp4", "content-length": "999999"},
                body=b"",
            )
        }
    )
    fetcher, _, _ = _fetcher(client)

    with pytest.raises(OversizedAssetError):
        fetcher.stream("https://cdn.example/huge.mp4", max_bytes=1000)


def test_stream_aborts_when_body_exceeds_the_cap():
    client = FakeClient(
        {
            "https://cdn.example/liar.mp4": FakeResponse(
                headers={"content-type": "video/mp4"},  # no content-length: lie in the body
                chunks=[b"x" * 800, b"x" * 800],
            )
        }
    )
    fetcher, _, _ = _fetcher(client)

    got = bytearray()
    with pytest.raises(OversizedAssetError):
        for chunk in fetcher.stream("https://cdn.example/liar.mp4", max_bytes=1000):
            got.extend(chunk)

    assert len(got) <= 1800  # stopped well before an unbounded read


def test_stream_rejects_disallowed_content_type():
    client = FakeClient(
        {"https://cdn.example/page.html": FakeResponse(headers=HTML_HEADERS, body=b"<html/>")}
    )
    fetcher, _, _ = _fetcher(client)

    with pytest.raises(UnsupportedContentType):
        list(fetcher.stream("https://cdn.example/page.html", max_bytes=1000))


def test_stream_yields_image_bytes():
    client = FakeClient(
        {
            "https://cdn.example/pic.jpg": FakeResponse(
                headers={"content-type": "image/jpeg"}, chunks=[b"ab", b"cd"]
            )
        }
    )
    fetcher, _, _ = _fetcher(client)

    assert b"".join(fetcher.stream("https://cdn.example/pic.jpg", max_bytes=100)) == b"abcd"


def test_stream_respects_robots_disallow():
    client = FakeClient({})
    robots = {"cdn.example": "User-agent: *\nDisallow: /nope"}
    fetcher, _, _ = _fetcher(client, robots=robots)

    with pytest.raises(UrlBlocked):
        list(fetcher.stream("https://cdn.example/nope/asset.mp4", max_bytes=100))

    assert client.calls == []


# ------------------------------------------------------------ production defaults
def test_default_client_factory_builds_a_client():
    # The default used to hold a finished client, so calling it raised TypeError and
    # every live fetch failed.
    pytest.importorskip("httpx")
    client = PoliteFetcher().client_factory()
    try:
        assert client.follow_redirects is False
    finally:
        client.close()


def test_one_client_serves_every_request():
    page = FakeResponse(headers=HTML_HEADERS, body=b"<html/>")
    client = FakeClient({f"https://example.com/{i}": page for i in range(3)})
    built: list[int] = []
    fetcher, _, _ = _fetcher(client, client_factory=lambda: built.append(1) or client)

    for i in range(3):
        fetcher.fetch_page(f"https://example.com/{i}")

    assert len(built) == 1


# ------------------------------------------------------------------- pages
def test_fetch_page_reports_where_the_content_came_from():
    client = FakeClient(
        {
            "https://example.com/old": FakeResponse(status_code=301, headers={"location": "/new"}),
            "https://example.com/new": FakeResponse(headers=HTML_HEADERS, body=b"<html>n</html>"),
        }
    )
    fetcher, _, _ = _fetcher(client)

    page = fetcher.fetch_page("https://example.com/old")

    assert (page.url, page.html, page.status) == ("https://example.com/new", "<html>n</html>", 200)


def test_fetch_page_says_why_a_page_was_skipped():
    client = FakeClient({"https://example.com/x": FakeResponse(status_code=404)})
    fetcher, _, _ = _fetcher(client)

    with pytest.raises(PageSkipped, match="HTTP 404"):
        fetcher.fetch_page("https://example.com/x")


# -------------------------------------------------------------- Retry-After
def _busy_then_ok(url: str, retry_after: str | None) -> FakeClient:
    headers = {"retry-after": retry_after} if retry_after is not None else {}
    answers = [
        FakeResponse(status_code=429, headers=headers),
        FakeResponse(headers=HTML_HEADERS, body=b"<html>ok</html>"),
    ]
    client = FakeClient({})
    client.get = lambda u, headers=None: (client.calls.append((u, {})), answers.pop(0))[1]
    return client


def test_retry_after_is_waited_out_once():
    url = "https://example.com/p"
    fetcher, client, time = _fetcher(_busy_then_ok(url, "7"))

    assert fetcher.fetch_html(url) == "<html>ok</html>"
    assert time.sleeps == [7.0]
    assert len(client.calls) == 2


@pytest.mark.parametrize("retry_after", [None, "3600"])
def test_no_blind_retry_and_no_endless_wait(retry_after):
    url = "https://example.com/p"
    fetcher, client, time = _fetcher(_busy_then_ok(url, retry_after))

    with pytest.raises(PageSkipped, match="HTTP 429"):
        fetcher.fetch_page(url)
    assert len(client.calls) == 1 and time.sleeps == []


def test_retry_after_accepts_a_date():
    from email.utils import format_datetime
    from datetime import datetime, timedelta, timezone

    header = format_datetime(datetime.now(timezone.utc) + timedelta(seconds=30), usegmt=True)
    assert 25 < retry_after_seconds(header) <= 30
    assert retry_after_seconds("soon") is None


def test_threads_queue_for_one_host_instead_of_bursting():
    from concurrent.futures import ThreadPoolExecutor

    page = FakeResponse(headers=HTML_HEADERS, body=b"<html/>")
    client = FakeClient({f"https://example.com/{i}": page for i in range(4)})
    waits: list[float] = []
    fetcher, _, _ = _fetcher(client, clock=lambda: 100.0, sleeper=waits.append)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fetcher.fetch_page, client.responses))

    assert sorted(waits) == [1.0, 2.0, 3.0]  # four slots, one second apart


# -------------------------------------------------------------- outbound proxy
@pytest.fixture
def behind_proxy(monkeypatch):
    """A network with a proxy and no public DNS (many companies, most sandboxes)."""
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:3128")
    monkeypatch.setenv("NO_PROXY", "direct.example")


def _no_dns(_host: str) -> list[str]:
    raise socket.gaierror(-2, "Name or service not known")


def test_unresolvable_name_is_left_to_the_proxy(behind_proxy):
    assert SSRFPolicy(resolver=_no_dns).validate("https://docs.rs/x") == ("docs.rs", [])


def test_unresolvable_name_is_refused_without_a_proxy():
    with pytest.raises(UrlBlocked, match="could not resolve"):
        SSRFPolicy(resolver=_no_dns).validate("https://docs.rs/x")


@pytest.mark.parametrize(
    "url",
    [
        "https://direct.example/x",  # NO_PROXY: we would dial it ourselves
        "http://docs.rs/x",  # only HTTPS is proxied
        "https://intranet/x",
        "https://metadata.google.internal/computeMetadata/v1/",
        "https://printer.local/",
    ],
)
def test_the_proxy_is_never_handed_an_internal_or_direct_name(behind_proxy, url):
    with pytest.raises(UrlBlocked):
        SSRFPolicy(resolver=_no_dns).validate(url)


@pytest.mark.parametrize("host", ["10.0.0.7", "127.0.0.1", "[::1]", "169.254.169.254"])
def test_private_addresses_stay_blocked_behind_a_proxy(behind_proxy, host):
    with pytest.raises(UrlBlocked, match="blocked address"):
        SSRFPolicy().validate(f"https://{host}/")


def test_names_that_resolve_to_private_addresses_stay_blocked_behind_a_proxy(behind_proxy):
    with pytest.raises(UrlBlocked, match="blocked address"):
        SSRFPolicy(resolver=lambda _host: ["10.0.0.7"]).validate("https://rebind.example/")


def test_the_proxy_itself_is_not_mistaken_for_a_rebound_peer(behind_proxy):
    page = FakeResponse(headers=HTML_HEADERS, body=b"<html/>", peername=("127.0.0.1", 3128))
    fetcher, _, _ = _fetcher(FakeClient({"https://example.com/p": page}))

    assert fetcher.fetch_html("https://example.com/p") == "<html/>"


# ------------------------------------------------------------------ encodings
@pytest.mark.parametrize(
    ("body", "header", "expected"),
    [
        ("café".encode(), "text/html", "café"),
        ("café".encode("latin-1"), "text/html; charset=ISO-8859-1", "café"),
        ('<meta charset="windows-1251">да'.encode("cp1251"), "text/html", "да"),
        ("“café”".encode("cp1252"), "text/html", "“café”"),  # declares nothing
        ("café".encode(), "text/html; charset=made-up", "café"),
        ("café".encode()[:-1], "text/html", "caf"),  # the size cap split a character
    ],
)
def test_pages_are_decoded_in_their_own_encoding(body, header, expected):
    assert expected in decode_html(body, header)


def test_fetch_json_paces_requests_but_leaves_robots_txt_to_crawlers():
    url = "https://example.com/api?q=a+b"
    client = FakeClient({url: FakeResponse(body=b'{"hits": [1]}')})
    fetcher, client, _ = _fetcher(client, robots={"example.com": "User-agent: *\nDisallow: /api"})

    assert fetcher.fetch_json("https://example.com/api", {"q": "a b"}) == {"hits": [1]}
    client.responses[url] = FakeResponse(status_code=500)
    with pytest.raises(PageSkipped, match="HTTP 500"):
        fetcher.fetch_json("https://example.com/api", {"q": "a b"})


# ------------------------------------------------------------------ slow servers
class _Dripping:
    """Sends a byte every ten seconds, for ever; the client's own timeout never strikes."""

    def __init__(self, time: FakeClock):
        self.time = time

    def iter_bytes(self, chunk_size: int | None = None):
        held = b""
        while True:
            self.time.now += 10
            assert self.time.now < 100_000, "waited for ever"
            held += b"x"
            if chunk_size is None or len(held) >= chunk_size:
                yield held
                held = b""


@pytest.mark.parametrize("kind", ["text/html", "video/mp4"])
def test_a_server_that_never_finishes_is_given_up(kind, monkeypatch):
    time = FakeClock()
    monkeypatch.setattr(httpfetch, "_clock", time.clock)
    response = FakeResponse(headers={"content-type": kind})
    response.iter_bytes = _Dripping(time).iter_bytes
    fetcher, _, _ = _fetcher(FakeClient({"https://example.com/x": response}))
    read = {
        "text/html": fetcher.fetch_page,
        "video/mp4": lambda url: list(fetcher.stream(url, max_bytes=10**9)),
    }

    with pytest.raises(TimeoutError, match="the server took longer than"):
        read[kind]("https://example.com/x")
