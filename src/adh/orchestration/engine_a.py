"""Engine A driver — discovery -> approval -> acquisition -> corpus + manifest.

Ties the Phase 1 pieces into one resumable, limit-bounded run:

    discover (1.0) -> approval gate (1.0) -> per-channel fetch (1.1/1.6/1.7)
        with coverage-saturation stop (1.4) and the circuit-breaker floor (1.4)
        -> offloaded corpus (1.3) + manifest + lineage (3.3) + durable state (1.5)

The run is split into two phases around the approval gate (step-2 plan, T1):

* :func:`plan_run` — discover, meter the LLM spend, persist ``plan.json``, and
  park the run at ``awaiting_approval``. Holds NO thread while parked; the plan
  survives a restart.
* :func:`resume_run` — apply an :class:`ApprovalDecision` to the persisted plan
  and run the acquisition loop through to artifacts.

:func:`run_engine_a` composes the two (plan -> approve -> resume) so the CLI and
tests keep their one-call contract. The functions are *mechanism*: the caller
chooses the approver (the CLI prompts a human when ``approval_gate`` is on; the
service parks the run and waits for ``POST .../approve``; tests inject a policy).
Synthesis-routed aspects bypass acquisition and are recorded as hand-offs to
Engine B.
"""

from __future__ import annotations

import json
import logging
import shutil
import sys
import time
from collections import Counter
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from adh.channels import FetchContext, handoffs_for
from adh.channels.base import Channel
from adh.contract import JobSpec, SourceChannel
from adh.corpus import CorpusChunk, CorpusStore, LocalCorpusStore, SynthesisHandoff
from adh.discovery import (
    ApprovalDecision,
    Approver,
    AutoApprover,
    DiscoveryAgent,
    FetchPlan,
    RankedSource,
    SourceDiscoveryAgent,
    apply_decision,
)
from adh.discovery.agent import RESEARCH_CACHE
from adh.llm import UsageTracker
from adh.net import SourceExhaustedError
from adh.provenance import build_lineage, write_lineage
from adh.telemetry import TelemetryRecorder, bind_telemetry, current_telemetry

from .limits import CircuitBreaker, RunMetrics
from .run_store import (
    RUN_FILE,
    SUCCESS_EXIT_REASONS,
    RunRecord,
    RunStatus,
    fresh_run_id,
    load_plan,
    load_record,
    load_spec,
    new_record,
    save_plan,
    save_record,
    save_spec,
)
from .saturation import SaturationTracker
from .state import JobState, atomic_write_text, load_state, save_state

logger = logging.getLogger(__name__)

# Frontier channels the saturation governor may cut short (1.4): web crawls and
# media downloads both stream open-ended content for an aspect.
_SATURATION_CHANNELS = frozenset({SourceChannel.WEB, SourceChannel.MEDIA})


@dataclass
class EngineAResult:
    job_id: str
    plan: FetchPlan
    approved_plan: FetchPlan
    chunks: list[CorpusChunk]
    handoffs: list[SynthesisHandoff]
    metrics: RunMetrics
    exit_reason: str
    work_dir: Path
    manifest_path: Path
    lineage_path: Path
    summary_path: Path
    notes: list[str] = field(default_factory=list)

    @property
    def n_chunks(self) -> int:
        return len(self.chunks)

    @property
    def n_handoffs(self) -> int:
        return len(self.handoffs)


@dataclass
class PlannedRun:
    """Outcome of the discovery phase: the plan, parked at the approval gate."""

    record: RunRecord
    plan: FetchPlan
    work_dir: Path

    @property
    def awaiting_approval(self) -> bool:
        return self.record.status is RunStatus.AWAITING_APPROVAL


# --------------------------------------------------------------------- phase 1
def plan_run(
    spec: JobSpec,
    *,
    work_dir: str | Path,
    agent: DiscoveryAgent | None = None,
    usage: UsageTracker | None = None,
    resume: bool = True,
    run_id: str | None = None,
) -> PlannedRun:
    """Discover sources for ``spec`` and park the run at the approval gate.

    Persists ``spec.json`` + ``plan.json`` + the run record into ``work_dir`` so the
    pause survives a restart. Discovery LLM spend recorded in ``usage`` is folded
    into the durable :class:`RunMetrics`; if that already trips the circuit
    breaker (``max_llm_tokens``/``max_cost_usd``), a usable plan is still parked
    at ``awaiting_approval`` with the breaker noted — discovery was paid for, so
    a human decides whether to proceed. Only an empty plan fails the run here.

    ``run_id`` defaults to a unique ``{safe(job_id)}-{suffix}`` (same scheme as
    :meth:`RunStore.create`) so two runs of one spec can never collide.
    """
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)

    agent = agent or SourceDiscoveryAgent()
    job_id = spec.job_id or spec.name

    record = load_record(work) or new_record(run_id=run_id or fresh_run_id(job_id), job_id=job_id)
    save_spec(work, spec)
    record = save_record(work, record)

    state = load_state(work, job_id) if resume else JobState(job_id=job_id)
    if not resume:  # a fresh start asks the web and the model again
        shutil.rmtree(work / RESEARCH_CACHE, ignore_errors=True)

    # ---- 1.0 discovery (LLM-backed when the agent's provider is; metered) ----
    telemetry = current_telemetry() or TelemetryRecorder(work, record.run_id, job_id=job_id)
    discovery_attributes = {"agent": type(agent).__name__}
    with bind_telemetry(telemetry):
        with telemetry.span("discovery", "phase", attributes=discovery_attributes):
            try:
                plan = agent.discover(spec, work_dir=work)
            except Exception as exc:
                save_record(
                    work,
                    replace(
                        record,
                        status=RunStatus.FAILED,
                        exit_reason="discovery_error",
                        error=str(exc),
                    ),
                )
                raise
            discovery_attributes.update(
                {
                    "sources": len(plan.sources),
                    "synthesis_aspects": len(plan.synthesis_aspects),
                    "llm": usage.to_dict() if usage is not None else None,
                }
            )

    if usage is not None:
        total = usage.total
        state.metrics = state.metrics.add_tokens(total.total_tokens).add_cost(total.cost_usd)
    save_state(work, state)
    save_plan(work, plan)

    # ---- pre-approval breaker check: discovery spend over the ceiling.
    # Only the two spend limits gate here; pages/storage/runtime caps are
    # acquisition concerns and still gate every fetch inside resume_run. A usable
    # plan is parked for review (the spend already happened — discarding it would
    # waste paid discovery); an empty plan has nothing worth reviewing -> FAILED.
    trip = CircuitBreaker(spec.limits).check(state.metrics)
    if trip is not None and trip.reason in ("max_llm_tokens", "max_cost_usd"):
        if plan.sources or plan.synthesis_aspects:
            state.notes = list(state.notes) + [
                f"circuit breaker at discovery: {trip} — plan kept for review"
            ]
            save_state(work, state)
            record = save_record(work, replace(record, status=RunStatus.AWAITING_APPROVAL))
            return PlannedRun(record=record, plan=plan, work_dir=work)
        state.notes = list(state.notes) + [f"circuit breaker at discovery: {trip}"]
        state.exit_reason = trip.reason
        save_state(work, state)
        record = save_record(
            work, replace(record, status=RunStatus.FAILED, exit_reason=trip.reason, error=str(trip))
        )
        return PlannedRun(record=record, plan=plan, work_dir=work)

    record = save_record(work, replace(record, status=RunStatus.AWAITING_APPROVAL))
    return PlannedRun(record=record, plan=plan, work_dir=work)


# --------------------------------------------------------------------- phase 2
def resume_run(
    work_dir: str | Path,
    decision: ApprovalDecision,
    *,
    channels: dict[SourceChannel, Channel] | None = None,
    store: CorpusStore | None = None,
    resume: bool = True,
    max_items_per_source: int = 50,
    media_extra: int | None = None,
    should_cancel: Callable[[], bool] | None = None,
    clock_seconds: Callable[[], float] = time.monotonic,
    wallclock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
) -> EngineAResult:
    """Apply ``decision`` to the persisted plan and run acquisition to artifacts.

    Loads ``spec.json`` + ``plan.json`` written by :func:`plan_run` (raises
    ``FileNotFoundError`` if either is missing), re-checks the circuit breaker
    before any fetch (discovery tokens already count), and reuses the per-source
    breaker + saturation stop + ``state.mark_done`` resume machinery.
    ``should_cancel`` is polled between sources; when it fires the loop stops with
    exit reason ``cancelled`` and the record lands at CANCELLED — an operator's
    cancel also wins over a racing terminal write.

    ``media_extra`` asks the plan's media queries again for that many further assets, for
    a dataset that came out short.
    """
    work = Path(work_dir)
    spec = load_spec(work)
    if spec is None:
        raise FileNotFoundError(f"no {work / 'spec.json'} — run plan_run() first")
    plan = load_plan(work)
    if plan is None:
        raise FileNotFoundError(f"no {work / 'plan.json'} — run plan_run() first")

    record = load_record(work)
    if record is None:
        # never fabricate: a missing record means broken/corrupted history
        raise FileNotFoundError(f"no {work / RUN_FILE} — run plan_run() first")
    record = save_record(work, replace(record, status=RunStatus.ACQUIRING))

    telemetry = current_telemetry() or TelemetryRecorder(work, record.run_id, job_id=record.job_id)
    acquisition_attributes = {
        "approved_sources": len(decision.approved_source_ids),
        "approve_synthesis": decision.approve_synthesis,
    }
    try:
        with bind_telemetry(telemetry):
            with telemetry.span("acquisition", "phase", attributes=acquisition_attributes):
                result = _acquire(
                    spec,
                    plan,
                    decision,
                    work=work,
                    channels=channels or {},
                    store=store or LocalCorpusStore(work / "corpus"),
                    resume=resume,
                    max_items_per_source=max_items_per_source,
                    media_extra=media_extra,
                    should_cancel=should_cancel,
                    clock_seconds=clock_seconds,
                    wallclock=wallclock,
                )
                acquisition_attributes.update(
                    {
                        "chunks": result.n_chunks,
                        "handoffs": result.n_handoffs,
                        "exit_reason": result.exit_reason,
                        "metrics": result.metrics.to_dict(),
                    }
                )
    except Exception as exc:
        save_record(
            work,
            replace(
                record, status=RunStatus.FAILED, exit_reason="acquisition_error", error=str(exc)
            ),
        )
        raise

    current = load_record(work)
    cancelled_in_flight = current is not None and current.status is RunStatus.CANCELLED
    if result.exit_reason == "cancelled" or cancelled_in_flight:
        terminal = RunStatus.CANCELLED  # operator cancel beats the outcome
    else:
        terminal = (
            RunStatus.SUCCEEDED if result.exit_reason in SUCCESS_EXIT_REASONS else RunStatus.FAILED
        )
    save_record(work, replace(current or record, status=terminal, exit_reason=result.exit_reason))
    return result


# --------------------------------------------------------------------- composed
def run_engine_a(
    spec: JobSpec,
    *,
    work_dir: str | Path,
    agent: DiscoveryAgent | None = None,
    channels: dict[SourceChannel, Channel] | None = None,
    approver: Approver | None = None,
    store: CorpusStore | None = None,
    resume: bool = True,
    max_items_per_source: int = 50,
    clock_seconds: Callable[[], float] = time.monotonic,
    wallclock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    usage: UsageTracker | None = None,
) -> EngineAResult:
    """Run Engine A for ``spec`` and return the corpus + hand-offs + run report.

    Thin ``plan_run`` + approve + ``resume_run`` composition — one call, no pause.
    """
    planned = plan_run(spec, work_dir=work_dir, agent=agent, usage=usage, resume=resume)

    resolved_approver = approver or AutoApprover()
    if spec.discovery.approval_gate and approver is None:
        planned.plan.notes.append(
            "approval_gate on but no approver supplied -> auto-approving (non-interactive)"
        )
    decision = resolved_approver.review(planned.plan)

    return resume_run(
        work_dir,
        decision,
        channels=channels,
        store=store,
        resume=resume,
        max_items_per_source=max_items_per_source,
        clock_seconds=clock_seconds,
        wallclock=wallclock,
    )


# --------------------------------------------------------------------- acquisition
def _acquire(
    spec: JobSpec,
    plan: FetchPlan,
    decision: ApprovalDecision,
    *,
    work: Path,
    channels: dict[SourceChannel, Channel],
    store: CorpusStore,
    resume: bool,
    max_items_per_source: int,
    media_extra: int | None = None,
    should_cancel: Callable[[], bool] | None = None,
    clock_seconds: Callable[[], float],
    wallclock: Callable[[], datetime],
) -> EngineAResult:
    """The acquisition loop + artifacts (the body of the pre-split run_engine_a)."""
    job_id = spec.job_id or spec.name
    breaker = CircuitBreaker(spec.limits)

    manifest_path = work / "manifest.jsonl"
    lineage_path = work / "lineage.json"
    summary_path = work / "run_summary.json"

    # plan_run persisted the (possibly fresh) state, so always read it back here:
    # it carries the discovery token/cost spend even on a non-resumed run.
    state = load_state(work, job_id)
    notes: list[str] = list(state.notes)

    # ---- prior chunks (resume): reconstruct from an existing manifest ----
    chunks: list[CorpusChunk] = []
    if resume and manifest_path.exists():
        chunks = _load_prior_chunks(manifest_path, store)
        if chunks:
            notes.append(f"resumed: {len(chunks)} chunk(s) from prior manifest")

    approved = apply_decision(plan, decision)
    notes.extend(approved.notes)  # plan notes + the approval audit line

    # ---- acquisition ----
    metrics = state.metrics
    start = clock_seconds()
    # Coverage "Brain": channels report acquired content here; it owns the
    # saturation stop signal so no novelty logic leaks into the crawler.
    governor = _SaturationGovernor()
    noted_saturated: set[str] = set()
    exit_reason: str | None = None

    fetch_ctx = FetchContext(
        job_id=job_id,
        store=store,
        spec=spec,
        max_items_per_source=max_items_per_source,
        clock=wallclock,
        governor=governor,
        staging_root=work / "media_staging",
        aspect_terms={a.aspect_id: (a.topic, *a.keywords) for a in approved.aspects},
    )

    if not chunks and not (decision.approve_synthesis and approved.synthesis_aspects):
        # Sources were read and nothing came of it, which would end this run too. A search
        # service that was down looks just the same, so they are read once more.
        state.completed_source_ids.clear()
    if media_extra is not None:  # a short dataset: ask the same media queries for more
        state.reopen(s.source_id for s in approved.sources if s.channel is SourceChannel.MEDIA)
    pending_ids = [s.source_id for s in approved.sources if not state.is_done(s.source_id)]
    media = _MediaQuota.for_run(spec, approved, pending_ids, extra=media_extra, have=chunks)
    text = _TextQuota.for_run(spec, approved, state, have=chunks)
    state.passed_over_source_ids.clear()
    unneeded = 0
    failure: Exception | None = None
    already, busy = len(chunks), 0
    for source in approved.sources:
        sid = source.source_id
        if state.is_done(sid):
            continue  # resume: already fetched
        remaining_sources = len(pending_ids) - pending_ids.index(sid)

        if should_cancel is not None and should_cancel():
            exit_reason = "cancelled"
            notes.append("cancelled by operator between sources")
            break

        elapsed = clock_seconds() - start
        trip = breaker.check(
            metrics, storage_mb=_storage_mb(store, job_id), elapsed_seconds=elapsed
        )
        if trip is not None:
            exit_reason = trip.reason
            notes.append(f"circuit breaker: {trip}")
            break

        aspect_id = source.candidate.aspect_id
        # 1.4 coverage-saturation: skip remaining frontier sources (web crawl /
        # media downloads) for a saturated aspect
        if source.channel in _SATURATION_CHANNELS and governor.should_stop(aspect_id):
            notes.append(f"skip {sid}: aspect {aspect_id!r} already saturated")
            continue

        channel = channels.get(source.channel)
        if channel is None:
            notes.append(f"skip {sid}: no channel configured for {source.channel.value!r}")
            continue

        if source.channel in _TEXT_CHANNELS and text.is_met(aspect_id):
            state.passed_over_source_ids.add(sid)
            unneeded += 1
            continue

        # The channel reports acquired content to the governor as it fetches (and
        # flushes its own frontier mid-crawl once an aspect saturates).
        per_source = _fair_share(
            spec.limits.max_pages_scraped - metrics.pages_scraped,
            remaining_sources,
            ceiling=media.next_share(chunks)
            if source.channel is SourceChannel.MEDIA
            else min(max_items_per_source, text.next_share(source)),
        )
        unloaded = fetch_ctx.page_tally["failed"]
        try:
            fetched = channel.fetch(
                source,
                replace(
                    fetch_ctx,
                    max_items_per_source=per_source,
                    acquired=frozenset(c.source_sha256 for c in chunks if c.source_sha256),
                ),
            )
        except SourceExhaustedError as exc:
            notes.append(f"source {sid} is busy: {exc}")
            state.passed_over_source_ids.add(sid)  # stays open for a later run
            busy += 1
            continue
        except Exception as exc:
            if source.channel not in _TEXT_CHANNELS:
                raise
            logger.warning("source %s failed: %s", sid, exc, exc_info=True)
            notes.append(f"source {sid} failed: {exc}")
            fetched, unloaded, failure = [], -1, exc
        if not fetched and fetch_ctx.page_tally["failed"] > unloaded:
            # One bad source among many. It stays open: a later run tries it again, which
            # after a network outage is every one of them.
            state.passed_over_source_ids.add(sid)
            text.close(source)
            continue
        chunks.extend(fetched)
        text.add(source, fetched)
        metrics = metrics.add_pages(_n_pages(source.channel, fetched))
        # Before marking the source done: a kill between the two repeats a source, the other
        # way round it would lose everything the source gave.
        _write_manifest(manifest_path, chunks, [])
        state.mark_done(sid)
        state.metrics = metrics  # what a source cost counts against the limits after a kill too

        # note the first time an aspect crosses the saturation line
        if (
            source.channel in _SATURATION_CHANNELS
            and governor.should_stop(aspect_id)
            and aspect_id not in noted_saturated
        ):
            noted_saturated.add(aspect_id)
            tracker = governor.trackers[aspect_id]
            notes.append(
                f"aspect {aspect_id!r} saturated after {tracker.chunks_seen} chunk(s) "
                f"(confidence={tracker.confidence:.2f})"
            )

        save_state(work, state)

    if failure is not None and not chunks:
        raise failure  # not one bad source: nothing works
    if unneeded:
        notes.append(f"{unneeded} source(s) not needed: their topics already have enough material")
    if fetch_ctx.page_tally:
        notes.append(_page_yield(fetch_ctx.page_tally))

    # ---- 1.7 synthesis hand-offs ----
    handoffs = (
        handoffs_for(job_id, approved.synthesis_aspects) if decision.approve_synthesis else []
    )

    # ---- exit reason ----
    if exit_reason is None:
        if approved.is_empty:
            exit_reason = "no_sources"
        elif fetch_ctx.limits_hit and len(chunks) == already:
            exit_reason = min(fetch_ctx.limits_hit)  # not "nothing found": there was no room
        elif fetch_ctx.page_tally["failed"] and not chunks and not handoffs:
            exit_reason = "sources_unreachable"  # e.g. no network; a rerun tries them again
        elif busy and len(chunks) == already:
            exit_reason = "sources_unreachable"
        else:
            exit_reason = "completed"
    state.exit_reason = exit_reason
    state.metrics = metrics
    state.notes = notes
    save_state(work, state)

    # ---- artifacts: manifest + lineage + summary ----
    _write_manifest(manifest_path, chunks, handoffs)
    lineage = build_lineage(job_id, chunks, exit_reason=exit_reason)
    write_lineage(lineage_path, lineage)
    _write_summary(summary_path, spec, chunks, handoffs, metrics, exit_reason, plan, approved)

    return EngineAResult(
        job_id=job_id,
        plan=plan,
        approved_plan=approved,
        chunks=chunks,
        handoffs=handoffs,
        metrics=metrics,
        exit_reason=exit_reason,
        work_dir=work,
        manifest_path=manifest_path,
        lineage_path=lineage_path,
        summary_path=summary_path,
        notes=notes,
    )


# --------------------------------------------------------------------- helpers
class _SaturationGovernor:
    """Coverage Brain backing :class:`FetchContext` (OUTLINE §1.4).

    One :class:`SaturationTracker` per aspect. Channels call :meth:`observe` as they
    acquire content; :meth:`should_stop` reports saturation so the web frontier is
    flushed mid-crawl and remaining same-aspect sources are skipped. Saturation
    logic lives here, in the orchestrator — never in the crawler.
    """

    def __init__(self) -> None:
        self.trackers: dict[str, SaturationTracker] = {}

    def observe(self, aspect_id: str, text: str) -> None:
        self.trackers.setdefault(aspect_id, SaturationTracker()).update(text)

    def should_stop(self, aspect_id: str) -> bool:
        tracker = self.trackers.get(aspect_id)
        return tracker is not None and tracker.is_saturated()


def _fair_share(remaining_pages: int, remaining_sources: int, *, ceiling: int) -> int:
    """Pages one source may fetch: its even split of the budget still unspent.

    Recomputed before every source, so budget a thin source leaves unused flows to
    the ones after it, and no single deep crawl can starve the rest of the plan or
    overshoot ``max_pages_scraped`` (the breaker only checks *between* sources).
    """
    if remaining_pages <= 0:
        return 0
    share = -(-remaining_pages // max(remaining_sources, 1))  # ceil division
    return max(1, min(ceiling, share, remaining_pages))


def _n_pages(channel: SourceChannel, chunks: list[CorpusChunk]) -> int:
    """What ``max_pages_scraped`` counts: a web page is one page however many passages it gave."""
    if channel is SourceChannel.WEB:
        return len({c.source_url for c in chunks})
    return len(chunks)


def _page_yield(tally: Counter[str]) -> str:
    """``web pages: 12 loaded, 9 kept (75%); 2 off topic, 1 failed``"""
    loaded, kept = tally["loaded"], tally["kept"]
    rest = ", ".join(f"{n} {why}" for why, n in tally.most_common() if why not in _PAGE_TOTALS)
    share = f" ({kept / loaded:.0%})" if loaded else ""
    return f"web pages: {loaded} loaded, {kept} kept{share}" + (f"; {rest}" if rest else "")


_PAGE_TOTALS = frozenset({"loaded", "kept"})
_TEXT_CHANNELS = frozenset({SourceChannel.WEB, SourceChannel.DATASETS})

# Different passages to ground on per record wanted: as many as the build plans attempts
# (see engine_b.SEED_OVERSAMPLE), so that no two attempts need to share one.
PASSAGES_PER_RECORD = 3
_PASSAGES_PER_PAGE = 3  # what one page is expected to give when deciding how many to load


@dataclass
class _TextQuota:
    """How much text each topic still needs, sized by the dataset asked for.

    A page that no record will be written from costs a download, and it dilutes the ones
    picked as good: the build draws on everything acquired.
    """

    per_topic: int | None  # passages; None when the size asked for says nothing about it
    have: Counter[str]
    waiting: Counter[str]  # sources not read yet, by topic

    @classmethod
    def for_run(
        cls, spec: JobSpec, plan: FetchPlan, state: JobState, *, have: list[CorpusChunk]
    ) -> "_TextQuota":
        sources = [s for s in plan.sources if s.channel in _TEXT_CHANNELS]
        pending = [s for s in sources if not state.is_done(s.source_id)]
        held = Counter(c.aspect_id for c in have)
        if state.exit_reason == "completed":
            # A further round. A topic that was given new sources came out thin in spite of
            # what it has, so it is owed a full share again.
            for source in pending:
                if source.source_id not in state.passed_over_source_ids:
                    held.pop(source.candidate.aspect_id, None)
        records = spec.target_size.records
        topics = {s.candidate.aspect_id for s in sources}
        return cls(
            per_topic=_ceil_div(records * PASSAGES_PER_RECORD, len(topics))
            if records is not None and topics
            else None,
            have=held,
            waiting=Counter(s.candidate.aspect_id for s in pending),
        )

    def is_met(self, aspect_id: str) -> bool:
        return self.per_topic is not None and self.have[aspect_id] >= self.per_topic

    def next_share(self, source: RankedSource) -> int:
        """Items (pages or rows) to take from ``source``: its part of what is missing."""
        if self.per_topic is None:
            return sys.maxsize
        aspect_id = source.candidate.aspect_id
        missing = self.per_topic - self.have[aspect_id]
        per_item = _PASSAGES_PER_PAGE if source.channel is SourceChannel.WEB else 1
        return max(1, _ceil_div(missing, per_item * max(self.waiting[aspect_id], 1)))

    def add(self, source: RankedSource, fetched: list[CorpusChunk]) -> None:
        self.have[source.candidate.aspect_id] += len(fetched)
        self.close(source)

    def close(self, source: RankedSource) -> None:
        self.waiting[source.candidate.aspect_id] -= 1


# Assets fetched per record wanted. Captioning turns some away (off topic, blurred, a
# caption the judges reject); a build that still falls short asks for more.
MEDIA_OVERSAMPLE = 3
_MEDIA_PER_SOURCE = 50


@dataclass
class _MediaQuota:
    """How many assets to take from each media source, sized by the dataset asked for.

    Without this a six-record job would download the same 50 assets per query as a
    six-thousand-record one. A source that comes up short leaves its share to the ones
    after it.
    """

    goal: int  # assets the run should hold afterwards
    share: int  # an even split over the plan's media sources
    pending: int  # media sources not fetched yet

    @classmethod
    def for_run(
        cls,
        spec: JobSpec,
        plan: FetchPlan,
        pending_ids: list[str],
        *,
        extra: int | None,
        have: list[CorpusChunk],
    ) -> "_MediaQuota":
        media = [s.source_id for s in plan.sources if s.channel is SourceChannel.MEDIA]
        records = spec.target_size.records
        if extra is not None:
            wanted = extra
        elif records is not None:
            wanted = records * MEDIA_OVERSAMPLE
        else:  # a token budget says nothing about how many assets it takes
            wanted = len(media) * _MEDIA_PER_SOURCE
        return cls(
            goal=wanted + (_n_media(have) if extra is not None else 0),
            share=_ceil_div(wanted, len(media)),
            pending=sum(1 for sid in pending_ids if sid in set(media)),
        )

    def next_share(self, have: list[CorpusChunk]) -> int:
        share = max(self.share, _ceil_div(self.goal - _n_media(have), self.pending))
        self.pending -= 1
        return share


def _n_media(chunks: list[CorpusChunk]) -> int:
    return sum(1 for c in chunks if c.source_channel is SourceChannel.MEDIA)


def _ceil_div(amount: int, parts: int) -> int:
    return -(-amount // max(parts, 1))


def _storage_mb(store: CorpusStore, job_id: str) -> float:
    size = getattr(store, "size_mb", None)
    return size(job_id) if callable(size) else 0.0


def _load_prior_chunks(manifest_path: Path, store: CorpusStore) -> list[CorpusChunk]:
    out: list[CorpusChunk] = []
    for n, line in enumerate(manifest_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            # a torn/corrupt manifest means provenance is broken — surface it
            raise ValueError(f"corrupt {manifest_path.name} line {n}: {exc}") from exc
        if row.get("kind") != "chunk":
            continue
        preview = ""
        uri = row.get("content_uri", "")
        is_media = row.get("source_channel") == SourceChannel.MEDIA.value
        if uri and not is_media and store.exists(uri):  # an image has no text to preview
            preview = store.get(uri).strip()[:280]
        out.append(CorpusChunk.from_manifest_row(row, text_preview=preview))
    return out


def _write_manifest(
    path: Path, chunks: list[CorpusChunk], handoffs: list[SynthesisHandoff]
) -> None:
    rows = [c.to_manifest_row() for c in chunks]
    rows += [{**h.to_manifest_row(), "kind": "handoff"} for h in handoffs]
    atomic_write_text(path, "".join(json.dumps(row) + "\n" for row in rows))


def _write_summary(
    path: Path,
    spec: JobSpec,
    chunks: list[CorpusChunk],
    handoffs: list[SynthesisHandoff],
    metrics: RunMetrics,
    exit_reason: str,
    plan: FetchPlan,
    approved: FetchPlan,
) -> None:
    by_channel: dict[str, int] = {}
    for c in chunks:
        by_channel[c.source_channel.value] = by_channel.get(c.source_channel.value, 0) + 1
    summary = {
        "job_id": spec.job_id or spec.name,
        "name": spec.name,
        "exit_reason": exit_reason,
        "metrics": metrics.to_dict(),
        "n_chunks": len(chunks),
        "chunks_by_channel": by_channel,
        "n_synthesis_handoffs": len(handoffs),
        "n_aspects": len(plan.aspects),
        "discovered_sources": len(plan.sources),
        "approved_sources": len(approved.sources),
        "total_tokens_in_corpus": sum(c.n_tokens for c in chunks),
    }
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
