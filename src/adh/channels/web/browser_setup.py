"""Playwright browser preflight, install and error wording for the web channel.

Crawl4AI drives Playwright's Chromium, and each Playwright release expects one
exact Chromium build (``chromium-<revision>``). Installing the Python packages
does not download it, and running ``playwright install`` from a *different*
Python (another venv, a global ``pip``, or after Playwright was upgraded) fills
the wrong slot. The fix is always the same: run the installer with the server's
own interpreter, which is what :func:`install_command` prints and
:func:`install_browser` does.

Nothing here imports Playwright at module import time, so the module is safe to
import (and unit-test) without the ``adh[web]`` extra.
"""

from __future__ import annotations

import logging
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

logger = logging.getLogger(__name__)

BrowserState = Literal["unknown", "checking", "ready", "missing", "installing", "install_failed"]

# Substrings Playwright uses when the Chromium build it expects is not on disk.
_MISSING_MARKERS = (
    "executable doesn't exist",
    "looks like playwright was just installed",
    "playwright install",
)
# Box-drawing characters from Playwright's ASCII banner; never shown to a person.
_BANNER_CHARS = set("╔╗╚╝║═╟╢─│┌┐└┘")
_MAX_ERROR_CHARS = 240


def install_command() -> str:
    """The exact command that installs the browser for *this* server's Playwright."""
    exe = sys.executable or "python"
    if " " in exe:
        exe = f'"{exe}"'
    return f"{exe} -m playwright install chromium"


def is_browser_missing_error(text: str | None) -> bool:
    """True if ``text`` is Playwright's "browser executable not found" failure."""
    if not text:
        return False
    low = text.lower()
    return any(marker in low for marker in _MISSING_MARKERS)


def browser_missing_message() -> str:
    return f"Browser not installed. Run: {install_command()}"


def summarize_error(raw: str | None) -> str:
    """Turn a raw crawler exception into one short, readable line.

    The known "browser missing" failure becomes an instruction with the exact
    install command; anything else loses Playwright's ASCII banner, collapses to
    one line and is capped so it fits in a list row.
    """
    if not raw or not raw.strip():
        return "Unknown error"
    if is_browser_missing_error(raw):
        return browser_missing_message()
    lines = []
    for line in raw.splitlines():
        line = line.strip()
        if not line or any(ch in _BANNER_CHARS for ch in line):
            continue
        lines.append(line)
    text = " ".join(lines) or raw.strip()
    # Crawl4AI prefixes some errors with a source excerpt ("Unexpected error in
    # _crawl_web at line ..."); the first sentence is the useful part.
    if text.startswith("Unexpected error in") and ":" in text:
        text = text.split(":", 1)[1].strip() or text
    if len(text) > _MAX_ERROR_CHARS:
        text = text[: _MAX_ERROR_CHARS - 1].rstrip() + "…"
    return text


@dataclass(frozen=True)
class BrowserStatus:
    state: BrowserState
    message: str
    executable: str | None = None
    install_command: str = ""
    checked_at: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def _probe_executable(timeout: float = 30.0) -> str:
    """Ask Playwright which Chromium executable it will launch.

    ``sync_playwright`` refuses to start inside a running asyncio loop (the
    FastAPI server), so the probe runs on a throwaway thread.
    """
    out: list[object] = []

    def probe() -> None:
        try:
            from playwright.sync_api import sync_playwright

            with sync_playwright() as pw:
                out.append(pw.chromium.executable_path)
        except Exception as exc:  # noqa: BLE001 - reported to the caller
            out.append(exc)

    t = threading.Thread(target=probe, name="playwright-probe", daemon=True)
    t.start()
    t.join(timeout)
    if not out:
        raise TimeoutError("timed out asking Playwright for its browser path")
    if isinstance(out[0], BaseException):
        raise out[0]
    return str(out[0])


def check_browser() -> BrowserStatus:
    """Is the Chromium build this Playwright expects actually on disk?"""
    now = time.time()
    try:
        path = _probe_executable()
    except ImportError:
        return BrowserStatus(
            "missing",
            "Playwright is not installed in the server's environment. "
            "Install the web extra: pip install 'adh[web]'",
            install_command=install_command(),
            checked_at=now,
        )
    except Exception as exc:  # noqa: BLE001 - a probe failure is not fatal
        return BrowserStatus(
            "unknown",
            f"Could not check the browser: {summarize_error(str(exc))}",
            install_command=install_command(),
            checked_at=now,
        )
    if Path(path).exists():
        return BrowserStatus("ready", "Browser installed", path, install_command(), now)
    return BrowserStatus(
        "missing", browser_missing_message(), path, install_command(), checked_at=now
    )


def install_browser(timeout: float = 900.0) -> tuple[bool, str]:
    """Run ``playwright install chromium`` with the server's own interpreter."""
    cmd = [sys.executable, "-m", "playwright", "install", "chromium"]
    logger.info("Installing the Playwright browser: %s", " ".join(cmd))
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, summarize_error(str(exc))
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-3:]
        return False, summarize_error(" ".join(tail) or f"exit code {proc.returncode}")
    return True, "installed"


class BrowserPreflight:
    """Startup check (and optional auto-install) of the Playwright browser.

    ``start()`` runs in the background so the server comes up immediately; the
    cached :meth:`status` feeds ``/api/healthz``. While the browser is missing,
    :meth:`status` re-checks at most every ``recheck_seconds`` (in the background)
    so a manual install shows up without restarting the server.
    """

    def __init__(
        self,
        *,
        auto_install: bool = False,
        checker: Callable[[], BrowserStatus] = check_browser,
        installer: Callable[[], tuple[bool, str]] = install_browser,
        recheck_seconds: float = 60.0,
    ) -> None:
        self.auto_install = auto_install
        self._checker = checker
        self._installer = installer
        self._recheck_seconds = recheck_seconds
        self._lock = threading.Lock()
        self._status = BrowserStatus(
            "unknown", "Not checked yet", install_command=install_command()
        )
        self._busy = False

    def start(self) -> None:
        self._spawn(install=self.auto_install)

    def status(self) -> BrowserStatus:
        with self._lock:
            status, busy = self._status, self._busy
        stale = (
            status.checked_at is not None
            and time.time() - status.checked_at >= self._recheck_seconds
        )
        if not busy and status.state in ("missing", "unknown", "install_failed") and stale:
            self._spawn(install=False)
        return status

    def run(self, *, install: bool) -> BrowserStatus:
        """Check (and if asked, install) synchronously; returns the final status."""
        self._set(
            BrowserStatus("checking", "Checking the browser…", install_command=install_command())
        )
        status = self._checker()
        if status.state == "missing" and install:
            self._set(
                BrowserStatus(
                    "installing",
                    "Installing the browser (one-time download, about 150 MB)…",
                    status.executable,
                    install_command(),
                    time.time(),
                )
            )
            ok, detail = self._installer()
            status = self._checker() if ok else status
            if not ok or status.state != "ready":
                status = BrowserStatus(
                    "install_failed",
                    f"Automatic browser install failed ({detail}). Run: {install_command()}",
                    status.executable,
                    install_command(),
                    time.time(),
                )
        self._set(status)
        if status.state == "ready":
            logger.info("Playwright browser ready: %s", status.executable)
        else:
            logger.warning("Playwright browser not ready: %s", status.message)
        return status

    def _set(self, status: BrowserStatus) -> None:
        with self._lock:
            self._status = status

    def _spawn(self, *, install: bool) -> None:
        with self._lock:
            if self._busy:
                return
            self._busy = True

        def work() -> None:
            try:
                self.run(install=install)
            finally:
                with self._lock:
                    self._busy = False

        threading.Thread(target=work, name="browser-preflight", daemon=True).start()
