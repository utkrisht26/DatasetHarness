"""Polite + SSRF-guarded HTTP fetching for open-internet media acquisition.

One module answers "how does ADH touch a URL it did not choose?" — SERP results
and harvested asset links are attacker-influenceable, so every request passes:

* **SSRF policy** (:class:`SSRFPolicy`) — scheme allowlist, IDNA encoding, DNS
  resolution, and rejection of private/loopback/link-local (incl. cloud IMDS),
  reserved, multicast, and otherwise non-global addresses. Redirect hops are
  re-validated from scratch, and the connected peer IP is re-checked against
  the validated set before any body byte is read (closes the DNS-rebinding
  TOCTOU window as well as the transport allows without monkeypatching). Behind
  an outbound proxy the proxy does the dialing, so a name this machine cannot
  resolve is allowed through it; see :func:`uses_proxy`.
* **Politeness** (:class:`PoliteFetcher`) — cached ``robots.txt`` per host with
  crawl-delay honored (capped), unreachable robots degrading loudly to
  allow-all, per-netloc spacing between requests, and ``Retry-After`` obeyed for
  the whole host. Safe to share between threads.
* **Bounded reads** — HTML bodies capped at a char budget; asset streams
  content-type-checked, refused upfront when ``Content-Length`` exceeds the
  budget, and hard-aborted when the body lies about its size. Either gives up on
  a server that never finishes (:func:`read_within`).

The HTTP client is injected (``client_factory``, called once) and MUST be built
with redirects disabled — this module walks redirects itself so every hop is
gated. Offline tests inject fakes for the client, resolver, clock, sleeper,
and robots loader; production wires httpx.
"""

from __future__ import annotations

import contextlib
import ipaddress
import json
import logging
import re
import socket
import threading
import time
import urllib.error
import urllib.request
import urllib.robotparser
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any
from urllib.parse import urlencode, urljoin, urlsplit

logger = logging.getLogger(__name__)

_ALLOWED_SCHEMES = frozenset({"http", "https"})
_MAX_REDIRECTS = 5
# How long a whole body may take. The client's own timeout starts again with every byte, so a
# server that sends one now and then would hold a run for ever.
PAGE_SECONDS = 120.0
ASSET_SECONDS = 900.0
_clock = time.monotonic  # indirection so tests can fast-forward the wait
_CHARSET_RE = re.compile(r"charset\s*=\s*[\"']?([\w-]+)", re.IGNORECASE)
_HTML_TYPES = ("text/html", "application/xhtml+xml")
# "Too many requests" and "overloaded": worth one more try once the server says when.
_RETRY_STATUS = frozenset({429, 503})
# Names that only mean something inside a private network. Never sent to a proxy, which
# may well be able to reach them (cloud metadata, a router, an intranet host).
_INTERNAL_SUFFIXES = (
    ".corp",
    ".home",
    ".home.arpa",
    ".internal",
    ".intranet",
    ".lan",
    ".local",
    ".localdomain",
    ".localhost",
    ".private",
)

#: Content-type prefixes an asset download may serve. Anything else (HTML error
#: pages, JSON APIs) is rejected before bytes move.
DEFAULT_ASSET_CONTENT_TYPES: tuple[str, ...] = (
    "image/",
    "video/",
    "audio/",
    "application/octet-stream",
    "binary/octet-stream",
)


class UrlBlocked(ValueError):
    """A URL was refused by the SSRF guard or robots.txt — never retried."""


class PageSkipped(ValueError):
    """A page was politely passed over (robots.txt, HTTP error, not HTML); says why."""

    def __init__(self, reason: str, *, status: int | None = None) -> None:
        super().__init__(reason)
        self.status = status


class OversizedAssetError(RuntimeError):
    """The asset exceeds its download budget (declared or actual)."""


class SourceExhaustedError(RuntimeError):
    """The source refuses more requests for longer than this run can wait.

    ``retry_after`` is how many seconds it asked to be left alone, if it said.
    """

    def __init__(self, reason: str, *, retry_after: float | None = None) -> None:
        super().__init__(reason)
        self.retry_after = retry_after


class UnsupportedContentType(ValueError):
    """The response is not an asset stream (HTML page, API payload, …)."""


def read_within(response: Any, seconds: float) -> Iterator[bytes]:
    """The body of a streamed response, or ``TimeoutError`` once it takes too long.

    Pieces are passed on as they arrive. Asking the client for pieces of a certain size would
    wait for a full one, and the time could not be checked in between.
    """
    end = _clock() + seconds
    for piece in response.iter_bytes():
        yield piece
        if _clock() > end:
            raise TimeoutError(f"the server took longer than {seconds:.0f} s to send it")


def is_blocked_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """True for non-globally-routable addresses.

    Rejects private (RFC1918/ULA), loopback, link-local (including the cloud
    IMDS at 169.254.169.254), reserved, multicast, unspecified, and everything
    ``ipaddress`` does not consider global. IPv4-mapped IPv6 and 6to4 wrappers
    are unwrapped first so tunneled private space is still caught.
    """
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None:
            ip = ip.ipv4_mapped
        elif ip.sixtofour is not None:
            ip = ip.sixtofour
    return (
        not ip.is_global
        or ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_reserved
        or ip.is_multicast
        or ip.is_unspecified
    )


def resolve_hostname(hostname: str) -> list[str]:
    """Resolve a hostname to its address strings (the injectable DNS seam)."""
    infos = socket.getaddrinfo(hostname, None, type=socket.SOCK_STREAM, proto=socket.IPPROTO_TCP)
    return [str(info[4][0]) for info in infos]


def proxy_for(url: str) -> str | None:
    """The outbound proxy a request to ``url`` leaves through, if one is configured.

    Follows the standard variables (``HTTPS_PROXY``, ``HTTP_PROXY``, ``ALL_PROXY``,
    ``NO_PROXY``) and, where the platform has them, the system settings.
    """
    parts = urlsplit(url)
    proxies = urllib.request.getproxies()
    proxy = proxies.get(parts.scheme) or proxies.get("all")
    if not proxy or urllib.request.proxy_bypass(parts.hostname or ""):
        return None
    return proxy


def uses_proxy(url: str) -> bool:
    """True when the proxy, not this process, connects to the host in ``url``."""
    return proxy_for(url) is not None


def is_internal_name(hostname: str) -> bool:
    """True for a name only a private network could resolve (``wiki``, ``db.internal``)."""
    host = hostname.lower().rstrip(".")
    return "." not in host or host.endswith(_INTERNAL_SUFFIXES)


def left_to_proxy(url: str) -> bool:
    """Whether a name that failed to resolve *here* may still be requested.

    Company networks and sandboxes often have no public DNS: the proxy resolves names.
    Refusing every unresolvable name there blocks the whole web. It is safe to pass on
    only because this process never dials the host itself, and names that could mean
    something on the proxy's own network stay refused.
    """
    return uses_proxy(url) and not is_internal_name(urlsplit(url).hostname or "")


@dataclass(frozen=True)
class SSRFPolicy:
    """Validate URLs against scheme/DNS/IP policy before any connection."""

    #: hostname → IP strings seam; defaults to real :func:`resolve_hostname`.
    resolver: Callable[[str], list[str]] | None = None

    def validate(self, url: str) -> tuple[str, list[str]]:
        """Return ``(idna_hostname, validated_ips)`` or raise :class:`UrlBlocked`.

        No addresses means the name is resolved by the outbound proxy.
        """
        parts = urlsplit(url.strip())
        if parts.scheme not in _ALLOWED_SCHEMES:
            raise UrlBlocked(f"URL scheme not allowed: {parts.scheme!r} (must be http or https)")
        hostname = parts.hostname
        if not hostname:
            raise UrlBlocked("URL is missing a hostname")
        try:
            encoded = hostname.encode("idna").decode("ascii")
        except UnicodeError as exc:
            raise UrlBlocked(f"could not encode hostname {hostname!r} as IDNA") from exc
        try:
            raw_ips = (self.resolver or resolve_hostname)(encoded)
        except socket.gaierror as exc:
            if left_to_proxy(url):
                return encoded, []
            raise UrlBlocked(f"could not resolve hostname {encoded!r}: {exc}") from exc
        validated: list[str] = []
        for raw in raw_ips:
            try:
                ip = ipaddress.ip_address(raw.split("%", 1)[0])
            except ValueError as exc:
                raise UrlBlocked(f"hostname {hostname!r} resolved to malformed {raw!r}") from exc
            if is_blocked_ip(ip):
                logger.warning("SSRF guard blocked %r: %s resolves to %s", url, hostname, ip)
                raise UrlBlocked(f"URL hostname {hostname!r} resolves to blocked address {ip}")
            validated.append(str(ip))
        if not validated:
            raise UrlBlocked(f"hostname {hostname!r} resolved to no usable addresses")
        return encoded, validated


USER_AGENT = "Mozilla/5.0 (compatible; ADH/0.1; open-dataset-acquisition)"
_ROBOTS_NAME = "ADH"  # falls back to the "*" rules when a site has none for us
_NO_RULES = "User-agent: *\nAllow: /"


class _CheckedRedirects(urllib.request.HTTPRedirectHandler):
    """Vets every hop, so robots.txt cannot point us at an internal address."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: ANN001, PLR0913
        SSRFPolicy().validate(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _fetch_robots_text(netloc: str) -> str | None:
    """Best-effort robots.txt fetch for the production loader seam.

    ``None`` when no server could be reached. A site that answers without a robots.txt has
    no rules, which is not the same as being unreachable.
    """
    opener = urllib.request.build_opener(_CheckedRedirects)
    for scheme in ("https", "http"):
        request = urllib.request.Request(  # noqa: S310 - scheme pinned above
            f"{scheme}://{netloc}/robots.txt", headers={"User-Agent": USER_AGENT}
        )
        try:
            with opener.open(request, timeout=5) as resp:
                return resp.read(256 * 1024).decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            if exc.code in (404, 410):
                return _NO_RULES
        except Exception:  # noqa: BLE001 - unreachable robots must degrade, not raise
            continue
    return None


class RobotsRules:
    """``robots.txt`` per host, fetched once and shared between threads."""

    def __init__(self, loader: Callable[[str], str | None] | None = None) -> None:
        self._loader = loader or _fetch_robots_text
        self._parsers: dict[str, urllib.robotparser.RobotFileParser | None] = {}
        self._host_locks: dict[str, threading.Lock] = {}
        self._lock = threading.Lock()

    def allows(self, url: str) -> bool:
        parser = self._parser(urlsplit(url).netloc.lower())
        return parser is None or parser.can_fetch(_ROBOTS_NAME, url)

    def crawl_delay(self, netloc: str) -> float:
        parser = self._parser(netloc)
        return float((parser and parser.crawl_delay(_ROBOTS_NAME)) or 0.0)

    def _parser(self, netloc: str) -> urllib.robotparser.RobotFileParser | None:
        """Cached parser; ``None`` means unreachable → allow-all (warned once)."""
        with self._lock:
            host_lock = self._host_locks.setdefault(netloc, threading.Lock())
        with host_lock:
            if netloc not in self._parsers:
                self._parsers[netloc] = self._load(netloc)
            return self._parsers[netloc]

    def _load(self, netloc: str) -> urllib.robotparser.RobotFileParser | None:
        try:
            text = self._loader(netloc)
        except Exception as exc:  # noqa: BLE001 - loader faults degrade to allow-all
            logger.debug("robots loader failed for %s: %s", netloc, exc)
            text = None
        if not text:
            logger.warning(
                "robots.txt unreachable for %s — proceeding with allow-all "
                "(politeness degraded, SSRF guards unchanged)",
                netloc,
            )
            return None
        parser = urllib.robotparser.RobotFileParser()
        parser.parse(text.splitlines())
        return parser


def retry_after_seconds(value: str | None) -> float | None:
    """A ``Retry-After`` header as seconds from now (it may be a number or a date)."""
    text = (value or "").strip()
    if not text:
        return None
    if text.isdigit():
        return float(text)
    try:
        when = parsedate_to_datetime(text)
    except (TypeError, ValueError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return max(0.0, (when - datetime.now(timezone.utc)).total_seconds())


def decode_html(body: bytes, content_type: str = "") -> str:
    """Page bytes as text, in the encoding the header or the page itself declares.

    Pages that declare nothing are UTF-8 today or Windows-1252 from before it.
    """
    declared = _CHARSET_RE.search(content_type) or _CHARSET_RE.search(
        body[:2048].decode("ascii", errors="ignore")
    )
    if declared:
        try:
            return body.decode(declared.group(1), errors="replace")
        except LookupError:  # an encoding nobody knows
            pass
    try:
        return body.decode("utf-8")
    except UnicodeDecodeError as exc:
        # A cap can cut the last character in half; anything earlier is another encoding.
        cut_short = exc.start >= len(body) - 3
        return body.decode("utf-8" if cut_short else "cp1252", errors="replace")


def _default_httpx_client() -> Any:
    """Live httpx transport; redirects DISABLED (per-hop revalidation owns
    them). Lazy import keeps the core stdlib-only — without the media extra,
    this fails loudly exactly where a live fetch would have happened."""
    import httpx

    return httpx.Client(follow_redirects=False, timeout=httpx.Timeout(30.0))


@dataclass(frozen=True)
class HtmlPage:
    """One fetched page: where the content really came from, and its markup."""

    url: str  # after redirects
    html: str
    status: int = 200


@dataclass
class PoliteFetcher:
    """The one way acquisition code touches foreign URLs.

    ``fetch_page`` raises :class:`PageSkipped` with the reason for any politely-skipped
    page (robots, non-HTML, HTTP errors); ``fetch_html`` is the same but returns ``None``.
    ``stream`` raises typed errors, because a failed asset download is a concrete,
    countable event for the caller.
    """

    #: Builds the httpx.Client-like transport on first use; redirects DISABLED.
    client_factory: Callable[[], Any] = _default_httpx_client
    policy: SSRFPolicy = field(default_factory=SSRFPolicy)
    min_interval_s: float = 1.0
    max_crawl_delay_s: float = 10.0
    #: Longest pause a server may ask for before we move on without the page.
    max_retry_after_s: float = 60.0
    max_chars: int = 2_000_000
    user_agent: str = USER_AGENT
    clock: Callable[[], float] = time.monotonic
    sleeper: Callable[[float], None] = time.sleep
    #: netloc → robots.txt text (None = unreachable); defaults to live fetch.
    robots_loader: Callable[[str], str | None] | None = None
    _next_turn: dict[str, float] = field(default_factory=dict, init=False, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)
    _client: Any = field(default=None, init=False, repr=False)
    _robots: RobotsRules = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._robots = RobotsRules(self.robots_loader)

    # ------------------------------------------------------------------ html
    def fetch_html(self, url: str, *, max_chars: int | None = None) -> str | None:
        """GET ``url`` through every gate; the page text or None when skipped."""
        try:
            return self.fetch_page(url, max_chars=max_chars).html
        except PageSkipped as exc:
            logger.warning("skipping %s: %s", url, exc)
            return None

    def fetch_page(
        self, url: str, *, max_chars: int | None = None, respect_robots: bool = True
    ) -> HtmlPage:
        """GET ``url`` through every gate, following redirects hop by hop."""
        current = url
        for _hop in range(_MAX_REDIRECTS + 1):
            with contextlib.closing(self._request(current, respect_robots=respect_robots)) as resp:
                status = resp.status
                location = resp.header("location")
                if 300 <= status < 400:  # noqa: PLR2004 - HTTP redirect class
                    if not location:
                        raise PageSkipped(f"redirect {status} lacks Location")
                    current = urljoin(current, location)
                    continue
                if status >= 400:  # noqa: PLR2004 - HTTP error class
                    raise PageSkipped(f"HTTP {status}", status=status)
                ctype = resp.header("content-type").strip().lower()
                if not ctype.startswith(_HTML_TYPES):
                    raise PageSkipped(f"content-type {ctype or 'unknown'!r} is not HTML")
                budget = self.max_chars if max_chars is None else max_chars
                body = self._read_capped(resp.raw, current, budget)
                return HtmlPage(current, decode_html(body, ctype), status)
        raise PageSkipped(f"exceeded {_MAX_REDIRECTS} redirects")

    # ------------------------------------------------------------------ json
    def fetch_json(self, url: str, params: Mapping[str, object] | None = None) -> Any:
        """GET a public JSON API at the same pace, obeying the same ``Retry-After``.

        robots.txt is not consulted: it speaks to crawlers, and sites that offer an API
        commonly keep crawlers out of it. Raises :class:`PageSkipped` on an HTTP error.
        """
        target = f"{url}?{urlencode(params)}" if params else url
        with contextlib.closing(self._request(target, respect_robots=False)) as resp:
            if resp.status != 200:  # noqa: PLR2004 - an API answers directly or not at all
                raise PageSkipped(f"HTTP {resp.status}", status=resp.status)
            return json.loads(self._read_capped(resp.raw, url, self.max_chars))  # bytes: UTF-8

    # ---------------------------------------------------------------- stream
    def stream(
        self,
        url: str,
        *,
        max_bytes: int,
        content_type_prefixes: tuple[str, ...] = DEFAULT_ASSET_CONTENT_TYPES,
    ) -> Iterator[bytes]:
        """Preflight every gate, then yield the asset in chunks.

        Raises :class:`UrlBlocked` / :class:`UnsupportedContentType` /
        :class:`OversizedAssetError` / OSError at call time whenever the gates
        can decide before bytes move; mid-stream size lies abort iteration.
        """
        try:
            response = self._request(url)
        except PageSkipped as exc:
            raise UrlBlocked(f"{exc}: {url!r}") from exc
        try:
            if response.status >= 400:  # noqa: PLR2004 - HTTP error class
                raise OSError(f"HTTP {response.status} fetching {url!r}")
            ctype = response.header("content-type").strip().lower()
            if content_type_prefixes and not ctype.startswith(content_type_prefixes):
                raise UnsupportedContentType(
                    f"{url!r} serves {ctype or 'unknown'!r}; not an asset stream"
                )
            length = response.header("content-length")
            if length.isdigit() and int(length) > max_bytes:
                raise OversizedAssetError(
                    f"{url!r} declares {length} bytes > the {max_bytes}-byte budget"
                )
        except BaseException:
            response.close()
            raise
        return self._chunks(response, url, max_bytes)

    @staticmethod
    def _chunks(response: _Response, url: str, max_bytes: int) -> Iterator[bytes]:
        total = 0
        with contextlib.closing(response):
            for chunk in read_within(response.raw, ASSET_SECONDS):
                total += len(chunk)
                if total > max_bytes:
                    raise OversizedAssetError(
                        f"{url!r} streamed past the {max_bytes}-byte budget; aborted"
                    )
                yield chunk

    # ---------------------------------------------------------------- request
    def _request(self, url: str, *, respect_robots: bool = True) -> _Response:
        """One gated GET, body unread. Waits out a short ``Retry-After`` once."""
        host, ips = self.policy.validate(url)  # UrlBlocked propagates
        netloc = urlsplit(url).netloc.lower()
        for attempt in range(2):
            self.admit(url, respect_robots=respect_robots)
            response = _Response(self._get(url))
            try:
                if not uses_proxy(url):  # through a proxy the peer is the proxy
                    self._check_peer(response.raw, host, ips)
            except UrlBlocked:
                response.close()
                raise
            if response.status not in _RETRY_STATUS or attempt:
                return response
            pause = retry_after_seconds(response.header("retry-after"))
            if pause is None or pause > self.max_retry_after_s:
                return response
            response.close()
            logger.info("%s asked us to wait %.0f s", netloc, pause)
            self._hold(netloc, pause)
        raise AssertionError("unreachable")  # pragma: no cover

    def _get(self, url: str) -> Any:
        """Send the request with its body still unread, where the client can do that."""
        with self._lock:
            if self._client is None:
                self._client = self.client_factory()
            client = self._client
        headers = {"User-Agent": self.user_agent}
        if hasattr(client, "build_request"):
            return client.send(client.build_request("GET", url, headers=headers), stream=True)
        return client.get(url, headers=headers)

    # ---------------------------------------------------------------- gates
    def admit(self, url: str, *, respect_robots: bool = True) -> None:
        """Ask robots.txt, then wait for this host's next slot.

        Public so a browser, which does its own dialing, keeps the same manners.
        """
        if respect_robots and not self._robots.allows(url):
            raise PageSkipped("robots.txt disallows this path")
        self._wait_turn(urlsplit(url).netloc.lower(), respect_robots=respect_robots)

    def _wait_turn(self, netloc: str, *, respect_robots: bool) -> None:
        """Take this host's next slot: max(min_interval, crawl-delay capped) apart.

        Slots are reserved under the lock and waited for outside it, so threads queue per
        host without holding up requests to other hosts.
        """
        delay = self.min_interval_s
        if respect_robots:
            delay = max(delay, min(self._robots.crawl_delay(netloc), self.max_crawl_delay_s))
        with self._lock:
            now = self.clock()
            turn = max(now, self._next_turn.get(netloc, now))
            self._next_turn[netloc] = turn + delay
        if turn > now:
            self.sleeper(turn - now)

    def _hold(self, netloc: str, seconds: float) -> None:
        """No request to ``netloc`` for ``seconds``, from any thread."""
        with self._lock:
            resume_at = self.clock() + seconds
            self._next_turn[netloc] = max(resume_at, self._next_turn.get(netloc, resume_at))

    def _check_peer(self, response: Any, host: str, ips: list[str]) -> None:
        """Re-check the connected peer against the validated set (rebinding).

        Best-effort: transports that don't expose the peer name pass through;
        ones that do (httpx/httpcore streams) get a hard post-connect check so
        a rebinding DNS switch is caught before any body byte is consumed.
        """
        peername = None
        with contextlib.suppress(Exception):
            network_stream = response.extensions["network_stream"]
            peername = network_stream.get_extra_info("peername")
        if not peername:
            return
        try:
            peer_ip = ipaddress.ip_address(str(peername[0]).split("%", 1)[0])
        except ValueError:
            raise UrlBlocked(f"peer reported malformed address {peername!r}") from None
        allowed = {ipaddress.ip_address(raw.split("%", 1)[0]) for raw in ips}
        if is_blocked_ip(peer_ip) or peer_ip not in allowed:
            logger.warning(
                "SSRF guard: %s connected to %s but DNS validated %s — blocking",
                host,
                peer_ip,
                sorted(map(str, allowed)),
            )
            raise UrlBlocked(
                f"connected peer {peer_ip} is not among the validated addresses for {host!r}"
            )

    @staticmethod
    def _read_capped(response: Any, url: str, max_chars: int) -> bytes:
        buf = bytearray()
        truncated = False
        for chunk in read_within(response, PAGE_SECONDS):
            buf.extend(chunk)
            if len(buf) >= max_chars:
                truncated = True
                break
        if truncated:
            logger.warning("HTML body from %s truncated at %d chars", url, max_chars)
        return bytes(buf[:max_chars])


@dataclass(frozen=True)
class _Response:
    """The few things we read off a response, tolerant of minimal test doubles."""

    raw: Any

    @property
    def status(self) -> int:
        return getattr(self.raw, "status_code", 0)

    def header(self, name: str) -> str:
        headers = getattr(self.raw, "headers", None)
        return (headers.get(name) if headers is not None else None) or ""

    def close(self) -> None:
        close = getattr(self.raw, "close", None)
        if callable(close):
            close()
