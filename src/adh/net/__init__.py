"""Shared network plumbing — polite, SSRF-guarded fetching for open-internet sources."""

from .httpfetch import (
    DEFAULT_ASSET_CONTENT_TYPES,
    USER_AGENT,
    HtmlPage,
    OversizedAssetError,
    PageSkipped,
    PoliteFetcher,
    RobotsRules,
    SSRFPolicy,
    UnsupportedContentType,
    UrlBlocked,
    is_blocked_ip,
    left_to_proxy,
    proxy_for,
    resolve_hostname,
    retry_after_seconds,
    uses_proxy,
)

__all__ = [
    "DEFAULT_ASSET_CONTENT_TYPES",
    "USER_AGENT",
    "HtmlPage",
    "OversizedAssetError",
    "PageSkipped",
    "PoliteFetcher",
    "RobotsRules",
    "SSRFPolicy",
    "UnsupportedContentType",
    "UrlBlocked",
    "is_blocked_ip",
    "left_to_proxy",
    "proxy_for",
    "resolve_hostname",
    "retry_after_seconds",
    "uses_proxy",
]
