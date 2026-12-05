"""The crawl microservice — the web channel as a deployable HTTP service (OUTLINE §1.1).

This is the design doc's "Hands" behind a real process boundary. A caller states
*what* it wants (seed URL, topic keywords, budgets); the service owns *how*:

* **relevance** — per-job content judge (``bm25`` default, ``llm`` optional, ``none``)
  dropping off-topic pages and their links;
* **saturation** — the coverage-saturation stop (design-doc §2 loop): the job halts
  when new pages stop adding novel information, not when a page count runs out;
* **budgets** — ``max_pages`` (kept) and ``max_fetches`` (fetched) caps;
* **accounting** — LLM token usage aggregated across jobs at ``GET /api/usage``.

Endpoints: ``POST /api/jobs`` (submit, 202 + id) · ``GET /api/jobs`` (list) · ``GET /api/jobs/{id}`` (status/results) ·
``POST /api/jobs/{id}/cancel`` (flush the frontier) · ``GET /api/jobs/{id}/events`` · ``GET /api/healthz`` · ``GET /api/usage``.

One browser (one :class:`CrawlService`) serves all jobs; job execution runs on a small
thread pool over the synchronous bridge. Everything is injectable for offline tests.
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Callable, Literal

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field

from adh.llm import DEFAULT_CHAT_MODEL, UsageTracker
from adh.orchestration.saturation import SaturationTracker

from .browser_setup import summarize_error
from .channel import Crawl4AIContentFetcher, FetchedPage, _response_to_page
from .internal.contracts import CrawlRequest, CrawlResponse
from .internal.policy import assemble_policy
from .internal.relevance import (
    Bm25RelevanceJudge,
    KeepAllJudge,
    LlmRelevanceJudge,
    RelevanceJudge,
)

logger = logging.getLogger(__name__)

# A judge factory turns a model id into a RelevanceJudge (injectable in tests).
JudgeFactory = Callable[[str, UsageTracker], RelevanceJudge]

# Fetch-budget headroom when the caller doesn't set max_fetches explicitly: allow
# the judge to discard up to 3 pages for every kept one before the job is cut off.
_FETCH_HEADROOM = 4


class CrawlJobRequest(BaseModel):
    """What a client asks the service for. Everything beyond ``url`` is steering."""

    model_config = ConfigDict(extra="forbid")

    url: str
    max_pages: int = Field(8, ge=1, le=500)
    max_fetches: int | None = Field(None, ge=1)  # default: _FETCH_HEADROOM * max_pages
    max_depth: int = Field(2, ge=0, le=10)  # how far outlinks may travel from the seed
    keywords: list[str] = Field(default_factory=list)  # topic vocabulary for relevance
    include_domains: list[str] = Field(default_factory=list)
    exclude_domains: list[str] = Field(default_factory=list)
    allowed_locales: list[str] = Field(default_factory=list)
    respect_robots_txt: bool = True
    # Relevance: which judge gates fetched content, and how strictly.
    judge: Literal["none", "bm25", "llm"] = "bm25"
    llm_model: str = DEFAULT_CHAT_MODEL  # used only when judge == "llm"
    content_threshold: float = Field(0.35, ge=0.0, le=1.0)  # calibrated for bm25
    # Saturation-driven stop (novelty tracking) — the primary stop signal.
    saturation: bool = True
    # Opt-in site-shape strategies (see internal.policy).
    collapse_versions: bool = False
    pin_locales: bool = False


class PageOut(BaseModel):
    url: str
    markdown: str
    license_hint: str | None = None
    relevance_score: float | None = None
    depth: int = 0
    fetched_at: float | None = None
    token_estimate: int | None = None


class JobOut(BaseModel):
    job_id: str
    status: Literal["queued", "running", "succeeded", "failed", "cancelled"]
    url: str
    pages: list[PageOut] = Field(default_factory=list)
    n_pages: int = 0
    saturated: bool = False
    error: str | None = None
    created_at: float | None = None
    started_at: float | None = None
    completed_at: float | None = None
    duration: float = 0.0
    pages_fetched: int = 0
    pages_failed: int = 0
    # Plain-words caveat on a job that finished but not cleanly (some pages failed,
    # or pages were fetched without a browser).
    warning: str | None = None


class JobSummaryOut(BaseModel):
    job_id: str
    status: Literal["queued", "running", "succeeded", "failed", "cancelled"]
    url: str
    n_pages: int
    pages_fetched: int
    duration: float
    saturated: bool
    created_at: float
    pages_failed: int = 0
    error: str | None = None
    warning: str | None = None


@dataclass
class _JobRecord:
    """Server-side state for one submitted crawl job."""

    request: CrawlJobRequest
    status: str = "queued"
    pages: list[FetchedPage] = field(default_factory=list)
    saturated: bool = False
    error: str | None = None
    cancelled: bool = field(default=False)
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    completed_at: float | None = None
    pages_fetched: int = 0
    pages_failed: int = 0
    # Fetches that produced a page outcome other than an error (kept/dropped/pruned).
    pages_loaded: int = 0
    first_error: str | None = None
    warning: str | None = None
    events: list[dict] = field(default_factory=list)

    def __post_init__(self):
        self._lock = threading.Lock()


def _default_llm_judge(model_id: str, usage: UsageTracker) -> RelevanceJudge:
    return LlmRelevanceJudge.from_model_id(model_id, usage=usage)


class CrawlServiceApp:
    """Owns the shared fetcher, the job registry, and the worker pool."""

    def __init__(
        self,
        fetcher: Crawl4AIContentFetcher | None = None,
        *,
        llm_judge_factory: JudgeFactory | None = None,
        workers: int = 2,
    ) -> None:
        self.fetcher = fetcher or Crawl4AIContentFetcher()
        self.usage = UsageTracker()
        self._llm_judge_factory = llm_judge_factory or _default_llm_judge
        self._executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="crawl-job")
        self._jobs: dict[str, _JobRecord] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ job API
    def submit(self, request: CrawlJobRequest) -> str:
        job_id = f"crawl-{uuid.uuid4().hex[:12]}"
        with self._lock:
            self._jobs[job_id] = _JobRecord(request=request)
        self._executor.submit(self._run, job_id)
        return job_id

    def get(self, job_id: str) -> _JobRecord | None:
        with self._lock:
            return self._jobs.get(job_id)

    def cancel(self, job_id: str) -> bool:
        record = self.get(job_id)
        if record is None:
            return False
        with record._lock:
            if record.status in ("succeeded", "failed", "cancelled"):
                return False
            record.cancelled = True
        # The seed carries job_id as its aspect_id, so this flushes exactly this job.
        self.fetcher.cancel_aspect(job_id)
        return True

    def counts(self) -> dict:
        with self._lock:
            out: dict[str, int] = {}
            for record in self._jobs.values():
                with record._lock:
                    out[record.status] = out.get(record.status, 0) + 1
            return out

    def close(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)
        self.fetcher.close()

    # ------------------------------------------------------------------ execution
    def _run(self, job_id: str) -> None:
        record = self.get(job_id)
        if record is None:
            return

        with record._lock:
            if record.cancelled:  # cancelled while still queued
                record.status = "cancelled"
                record.completed_at = time.time()
                return
            record.status = "running"
            record.started_at = time.time()
            # No seed "running" event here: the router emits one per fetch (seed
            # included), so adding one here showed the seed as running twice.

        req = record.request
        try:
            tracker = SaturationTracker() if req.saturation else None

            def on_result(resp: CrawlResponse) -> bool:
                # Called once per kept page: publish it now so the job view shows kept
                # pages while the crawl runs, not only after it finishes.
                with record._lock:
                    record.pages.append(_response_to_page(resp))
                    if record.cancelled:
                        return False
                if tracker is None:
                    return True
                tracker.update(resp.markdown)
                if tracker.is_saturated():
                    with record._lock:
                        record.saturated = True
                        record.events.append(
                            {
                                "timestamp": time.time(),
                                "url": resp.final_url or resp.url,
                                "verdict": "saturated",
                                "metadata": {
                                    "reason": "Novelty threshold reached (coverage saturated)",
                                    "depth": resp.depth,
                                },
                            }
                        )
                    return False
                return True

            def on_event(verdict: str, url: str, metadata: dict):
                fallback = self._fallback_reason()
                with record._lock:
                    if verdict == "running":
                        record.pages_fetched += 1
                    elif verdict == "failed":
                        record.pages_failed += 1
                        if record.first_error is None:
                            record.first_error = metadata.get("error")
                    elif verdict in ("kept", "dropped", "pruned"):
                        record.pages_loaded += 1
                    if fallback and record.warning is None:
                        record.warning = fallback
                        record.events.append(
                            {
                                "timestamp": time.time(),
                                "url": url,
                                "verdict": "warning",
                                "metadata": {"reason": fallback},
                            }
                        )
                    record.events.append(
                        {
                            "timestamp": time.time(),
                            "url": url,
                            "verdict": verdict,
                            "metadata": metadata,
                        }
                    )

            seed = CrawlRequest(
                url=req.url,
                max_pages=req.max_pages,
                aspect_id=job_id,  # cancel() flushes by this id
                respect_robots_txt=req.respect_robots_txt,
                include_domains=tuple(req.include_domains) or None,
                exclude_domains=tuple(req.exclude_domains) or None,
                allowed_locales=tuple(req.allowed_locales),
                keywords=tuple(req.keywords),
            )
            policy = assemble_policy(
                seed,
                judge=self._make_judge(req),
                content_threshold=req.content_threshold if req.judge != "none" else 0.0,
                collapse_versions=req.collapse_versions,
                pin_locales=req.pin_locales,
            )
            pages = self.fetcher.fetch_source(
                seed,
                on_result=on_result,
                policy=policy,
                max_fetches=req.max_fetches or _FETCH_HEADROOM * req.max_pages,
                max_depth=req.max_depth,
                on_event=on_event,
            )
            with record._lock:
                record.pages = pages
                self._finish(record)
        except Exception as exc:  # noqa: BLE001 - job failure must not kill the worker
            logger.exception("crawl job %s failed", job_id)
            with record._lock:
                record.error = summarize_error(str(exc))
                record.status = "failed"
                record.events.append(
                    {
                        "timestamp": time.time(),
                        "url": req.url,
                        "verdict": "failed",
                        "metadata": {
                            "error": record.error,
                            "reason": "Job execution failed",
                        },
                    }
                )
        finally:
            with record._lock:
                record.completed_at = time.time()

    @staticmethod
    def _finish(record: _JobRecord) -> None:
        """Pick the terminal status from what actually happened (caller holds the lock).

        A job whose every fetch failed is *failed*, not succeeded with 0 pages; a
        job that kept pages but lost some fetches succeeds with a warning.
        """
        if record.cancelled:
            record.status = "cancelled"
            return
        if not record.pages and record.pages_failed and not record.pages_loaded:
            reason = record.first_error or "The page could not be loaded"
            if record.pages_failed == 1:
                record.error = reason
            else:
                record.error = f"All {record.pages_failed} pages failed to load. {reason}"
            record.status = "failed"
            return
        record.status = "succeeded"
        if record.pages_failed:
            note = (
                f"{record.pages_failed} of {record.pages_fetched} pages failed to load "
                f"(first error: {record.first_error})."
            )
            record.warning = f"{note} {record.warning}" if record.warning else note

    def _fallback_reason(self) -> str | None:
        service = getattr(self.fetcher, "_service", None)
        return getattr(service, "fallback_reason", None) if service is not None else None

    def _make_judge(self, req: CrawlJobRequest) -> RelevanceJudge:
        if req.judge == "bm25":
            return Bm25RelevanceJudge()
        if req.judge == "llm":
            return self._llm_judge_factory(req.llm_model, self.usage)
        return KeepAllJudge()


def create_app(
    fetcher: Crawl4AIContentFetcher | None = None,
    *,
    llm_judge_factory: JudgeFactory | None = None,
    workers: int = 2,
) -> FastAPI:
    """Build the legacy standalone crawl app (routes at ``/api/*``).

    Superseded by the gateway (:func:`adh.service.app.create_app`), which mounts
    the same router at ``/api/crawl/*``. All collaborators stay injectable for
    offline tests.
    """
    # Lazy import: the router module imports this module's models at runtime.
    from adh.service.routers.crawl import build_crawl_router
    from adh.service.spa import mount_spa

    service = CrawlServiceApp(fetcher, llm_judge_factory=llm_judge_factory, workers=workers)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        service.close()  # graceful browser + pool teardown on shutdown

    app = FastAPI(title="adh crawl service", lifespan=lifespan)
    app.state.service = service

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(build_crawl_router(service), prefix="/api")
    mount_spa(app)
    return app
