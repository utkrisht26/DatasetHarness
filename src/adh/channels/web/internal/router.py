"""CrawlRouter — the internal dispatcher (design-doc §2.3, component map).

The doc separates *Browser Mgmt* (``CrawlService``) from *Dispatching*
(``CrawlRouter``: "Queue management, async result routing"). The router turns one seed
:class:`CrawlRequest` into a bounded deep-crawl *job*: a **best-first** frontier drained
by a worker pool, until the page budget is hit.

The router is a pure mechanism. *Every* judgement — what is a duplicate, which links are
eligible, how to prioritise them, whether a fetched page is on-topic — is delegated to a
:class:`FrontierPolicy` (see :mod:`policy`). Nothing site-specific (versioning, locales,
keyword lists) is baked in here; the default policy is site-agnostic and callers compose
stronger strategies.

Control surface (doc §2.3):

* **Queue Flush (primary):** the per-page ``on_result`` hook is the saturation stop —
  when the agent's coverage map says "saturated", the hook returns ``False`` and the
  router drains the remaining frontier *without* crawling it.
* **Cancellation (optional):** :meth:`flush_aspect` sets the cancel flag of every job
  serving an aspect, from any thread, killing its pending frontier.

It runs its coordinator coroutine on the *service's* event loop (one loop, one browser,
one semaphore) via ``service.run_coroutine`` — never its own.
"""

from __future__ import annotations

import asyncio
import itertools
import logging
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace
from typing import Protocol

from adh.junk import is_junk_url
from adh.provenance import approx_token_count

from .contracts import CrawlRequest, CrawlResponse
from .policy import FrontierPolicy, in_other_locale

logger = logging.getLogger(__name__)

# Returns True to keep crawling, False to request a Queue Flush for this job.
OnResult = Callable[[CrawlResponse], bool]
# Told of every step: the event, the URL it is about, and its details.
OnEvent = Callable[[str, str, dict], None]

# Priority given to the seed so it is always crawled before any scored outlink.
_SEED_PRIORITY = -2.0


class _ServiceLike(Protocol):
    """The slice of CrawlService the router depends on (keeps it test-fakeable)."""

    async def acrawl(self, request: CrawlRequest) -> CrawlResponse: ...
    def run_coroutine(self, coro): ...


@dataclass(eq=False)  # one job is only ever equal to itself, so jobs can sit in a set
class _Job:
    """Per-job working state, threaded through the worker coroutines."""

    seed: CrawlRequest
    max_pages: int
    on_result: OnResult | None
    policy: FrontierPolicy
    seen: set[str]
    frontier: asyncio.PriorityQueue[tuple[float, int, CrawlRequest]] = field(
        default_factory=asyncio.PriorityQueue
    )
    cancelled: bool = False
    # Post-fetch dedup on the *resolved* URL: two requested URLs can redirect to the
    # same page, which pre-fetch dedup (requested URL) cannot see.
    seen_final: set[str] = field(default_factory=set)
    # Fetch budget: max_pages caps *kept* results, but a content judge that drops
    # many pages would otherwise keep fetching unboundedly. None == no budget.
    max_fetches: int | None = None
    # Per-job depth bound (falls back to the router's default when not overridden).
    max_depth: int = 2
    fetches: int = 0
    results: list[CrawlResponse] = field(default_factory=list)
    on_event: OnEvent | None = None
    # Monotonic tiebreaker so equal-priority items keep FIFO order.
    _seq: Iterator[int] = field(default_factory=itertools.count)

    def enqueue(self, priority: float, request: CrawlRequest) -> None:
        self.frontier.put_nowait((priority, next(self._seq), request))

    def emit(self, event: str, url: str, **data) -> None:
        if self.on_event is not None:
            self.on_event(event, url, data)

    @property
    def full(self) -> bool:
        return len(self.results) >= self.max_pages


class CrawlRouter:
    """Dispatches deep-crawl jobs best-first over a worker pool, with flush/cancel."""

    def __init__(self, service: _ServiceLike, *, workers: int = 4, max_depth: int = 2) -> None:
        self._service = service
        self._workers = max(1, workers)
        self._max_depth = max(0, max_depth)
        self._jobs: set[_Job] = set()
        self._jobs_lock = threading.Lock()  # flush_aspect() may be called cross-thread

    # ------------------------------------------------------------------ sync API
    def run_job(
        self,
        seed: CrawlRequest,
        *,
        max_pages: int = 1,
        max_fetches: int | None = None,
        max_depth: int | None = None,
        on_result: OnResult | None = None,
        policy: FrontierPolicy | None = None,
        timeout: float | None = None,
        on_event: OnEvent | None = None,
    ) -> list[CrawlResponse]:
        """Run one deep-crawl job to completion (or flush) and return its pages.

        Synchronous: bridges onto the service loop and blocks until the frontier is
        drained. ``policy`` supplies dedup/filter/scoring/relevance (default: a fully
        generic, no-pruning policy); ``on_result`` is the saturation hook.
        ``max_fetches`` bounds pages *fetched* (kept or judged-off-topic); ``None``
        leaves only the ``max_pages`` kept-results cap. ``max_depth`` overrides the
        router's default depth bound for this job.
        """
        policy = policy or FrontierPolicy()
        job = _Job(
            seed=seed,
            max_pages=max_pages,
            max_fetches=max_fetches,
            max_depth=self._max_depth if max_depth is None else max(0, max_depth),
            on_result=on_result,
            policy=policy,
            seen={policy.dedup_key(seed.url)},
            on_event=on_event,
        )
        job.enqueue(_SEED_PRIORITY, seed)
        return self._service.run_coroutine(self._run(job)).result(timeout=timeout)

    # ------------------------------------------------------------------ control API
    def flush_aspect(self, aspect_id: str) -> int:
        """Cancel every in-flight job serving ``aspect_id``. Returns how many."""
        with self._jobs_lock:
            matched = [job for job in self._jobs if job.seed.aspect_id == aspect_id]
            for job in matched:
                job.cancelled = True
        return len(matched)

    # ------------------------------------------------------------------ async core
    async def _run(self, job: _Job) -> list[CrawlResponse]:
        with self._jobs_lock:
            self._jobs.add(job)

        async def worker() -> None:
            while True:
                _, _, req = await job.frontier.get()
                try:
                    await self._process(job, req)
                except Exception as exc:  # noqa: BLE001 - one bad page must not wedge join()
                    logger.warning("router worker error on %s: %s", req.url, exc)
                finally:
                    job.frontier.task_done()

        # More workers than pages wanted would load pages that are thrown away.
        n_workers = max(1, min(self._workers, job.max_pages))
        tasks = [asyncio.create_task(worker()) for _ in range(n_workers)]
        try:
            await job.frontier.join()
        finally:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            with self._jobs_lock:
                self._jobs.discard(job)
        return job.results[: job.max_pages]

    async def _process(self, job: _Job, req: CrawlRequest) -> None:
        """Crawl one frontier item, gate it on relevance, and expand its outlinks."""
        # Queue Flush: once cancelled or a budget is met, drain without crawling.
        if job.cancelled or job.full:
            return
        if job.max_fetches is not None and job.fetches >= job.max_fetches:
            logger.debug("fetch budget reached (%d); draining frontier", job.max_fetches)
            return
        job.fetches += 1
        job.emit("running", req.url, depth=req.depth)
        fetched_at = time.time()
        resp = await self._service.acrawl(req)
        resp = replace(resp, depth=req.depth, fetched_at=fetched_at)
        if resp.error is not None:
            logger.debug("crawl error for %s: %s", req.url, resp.error)
            if "robots.txt" in resp.error.lower():
                # A robots.txt refusal is the crawler obeying the site, not a failure.
                job.emit("pruned", req.url, reason="blocked by robots.txt", depth=req.depth)
            else:
                job.emit("failed", req.url, error=resp.error, depth=req.depth)
            return
        if not resp.markdown.strip():
            job.emit("pruned", req.url, reason="empty content", depth=req.depth)
            return
        # Redirect dedup: drop a page whose resolved URL we already fetched (and stop
        # links to it from re-entering the frontier). Runs before the judge so
        # duplicates never cost a judge call.
        final_key = job.policy.dedup_key(resp.final_url or resp.url)
        if final_key in job.seen_final:
            logger.debug("dropped redirect-duplicate of %s: %s", resp.final_url, req.url)
            job.emit(
                "pruned",
                req.url,
                reason="redirect duplicate",
                final_url=resp.final_url,
                depth=req.depth,
            )
            return
        job.seen_final.add(final_key)
        job.seen.add(final_key)
        relevance = 1.0
        # Content relevance gate (the seed is always kept; it was chosen deliberately).
        # Judging may block (a network LLM call), so run it off the event loop to avoid
        # stalling the shared browser; the judge's tracker is thread-safe.
        if req.depth > 0 and job.policy.content_threshold > 0.0:
            relevance = await asyncio.get_running_loop().run_in_executor(
                None, job.policy.judge.score, job.policy.query, resp.markdown
            )
            if relevance < job.policy.content_threshold:
                logger.debug(
                    "dropped off-topic page (%.2f<%.2f): %s",
                    relevance,
                    job.policy.content_threshold,
                    req.url,
                )
                job.emit(
                    "dropped",
                    req.url,
                    judge=job.policy.judge.name,
                    score=relevance,
                    threshold=job.policy.content_threshold,
                    depth=req.depth,
                )
                return  # drop the page and do not expand its links
        resp = replace(resp, relevance_score=relevance)
        # Thin-content gate: too little text to ground on, but navigation pages are how the
        # crawl reaches articles, so expand the links. A thin seed is no better than a thin
        # page it links to: search results often point at an index.
        if job.policy.min_content_tokens > 0:
            n_tokens = approx_token_count(resp.markdown)
            if n_tokens < job.policy.min_content_tokens:
                job.emit("pruned", req.url, reason="thin content", tokens=n_tokens, depth=req.depth)
                self._enqueue_outlinks(job, req, resp)
                return
        if job.full:  # a peer worker may have filled it
            return
        job.results.append(resp)
        job.emit("kept", req.url, score=relevance, depth=req.depth, license=resp.license_hint)
        if job.on_result is not None and not job.on_result(resp):
            job.cancelled = True  # saturation -> flush this job's frontier
            job.emit(
                "saturated",
                resp.final_url or resp.url,
                reason="coverage saturated",
                depth=req.depth,
            )
            return
        self._enqueue_outlinks(job, req, resp)

    # ------------------------------------------------------------------ frontier
    def _enqueue_outlinks(self, job: _Job, parent: CrawlRequest, resp: CrawlResponse) -> None:
        """Score each outlink; enqueue the eligible ones, best (highest score) first."""
        if parent.depth >= job.max_depth or job.full:
            return
        policy = job.policy
        depth = parent.depth + 1
        scores = policy.url_scorer.score_page(resp.links)
        for link, score in zip(resp.links, scores, strict=True):
            key = policy.dedup_key(link.url)
            if key in job.seen:
                continue
            if not policy.link_filter(link.url, job.seed):
                if is_junk_url(link.url, keywords=job.seed.keywords):
                    reason = "junk source"
                elif in_other_locale(link.url, job.seed.allowed_locales):
                    reason = "locale filter"
                else:
                    reason = "domain filter"
                job.emit("pruned", link.url, reason=reason, depth=depth)
                continue
            if score < policy.url_threshold:
                job.emit(
                    "pruned",
                    link.url,
                    reason="url scorer threshold",
                    score=score,
                    threshold=policy.url_threshold,
                    depth=depth,
                )
                continue
            job.seen.add(key)
            job.enqueue(-score, replace(job.seed, url=link.url, depth=depth))
