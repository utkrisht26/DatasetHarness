"""HTTP for the public media APIs: one client setup, and respect for rate limits.

Keyless tiers are small and shared, so running into a limit is normal. A short wait the
server asks for is honoured; a long one means the source is out for this run, which is
raised as :class:`SourceExhaustedError` so the caller can use another source instead of
sleeping for hours or hammering a server that already said no.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from itertools import count
from pathlib import Path
from typing import Any

USER_AGENT = "adh-dataset-tool/0.1"
MAX_WAIT_S = 60.0
_DEFAULT_WAIT_S = 5.0
_sleep = time.sleep  # indirection so tests can fast-forward the wait


class SourceExhaustedError(RuntimeError):
    """The source refuses more requests for longer than this run can wait."""


def user_cache_dir() -> Path:
    """Where downloads worth keeping between runs live (follows XDG_CACHE_HOME)."""
    base = os.environ.get("XDG_CACHE_HOME")
    return (Path(base) if base else Path.home() / ".cache") / "adh"


def new_client(**kwargs: Any):
    try:
        import httpx
    except ImportError as exc:  # pragma: no cover - needs the media extra absent
        raise RuntimeError(
            "Live media sources require httpx; install with: pip install 'adh[media]'"
        ) from exc
    kwargs.setdefault("timeout", 60.0)
    kwargs.setdefault("follow_redirects", True)
    headers = {"User-Agent": USER_AGENT, **kwargs.pop("headers", {})}
    return httpx.Client(headers=headers, **kwargs)


def get_json(
    client: Any,
    url: str,
    *,
    params: dict | None = None,
    headers: dict | None = None,
    is_busy: Callable[[Any], bool] = lambda payload: False,
):
    """GET ``url`` as JSON, waiting out short rate limits.

    ``is_busy`` recognises a "try again later" that arrives as a successful response.
    """
    waited = 0.0
    for attempt in count():
        response = client.get(url, params=params, headers=headers)
        if getattr(response, "status_code", 200) not in (429, 503):
            response.raise_for_status()
            payload = response.json()
            if not is_busy(payload):
                return payload
        # A limit shared with others asks for one second and is still full after it.
        wait = max(_retry_after(response), 2.0**attempt)
        if waited + wait > MAX_WAIT_S:
            raise SourceExhaustedError(f"busy or rate limited; asks to wait {wait:.0f} s")
        _sleep(wait)
        waited += wait
    raise AssertionError("unreachable")  # pragma: no cover


def _retry_after(response: Any) -> float:
    try:
        return max(float(response.headers.get("retry-after", "")), 1.0)
    except (AttributeError, TypeError, ValueError):
        return _DEFAULT_WAIT_S
