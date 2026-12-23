"""One spec in, one finished dataset out: the driver behind ``adh make``.

Runs discovery, acquisition and the build, then closes the gap to the target: a first
pass rarely lands exactly on it, because assets turn out off topic and judges reject
drafts. Each round looks for what is missing — further pictures for a media job, further
questions (and sources for thin topics) for a text job — and builds again.

It ends in one of a few states and always says which:

* ``complete`` — the dataset on disk has the number of records asked for;
* ``paused`` — a model or a spending limit stopped it; running it again continues;
* ``short`` — everything available was used and it was not enough;
* ``no_sources`` — discovery or acquisition found nothing to build from.

Every step is recorded in the work directory, so a killed run continues where it was.
"""

from __future__ import annotations

import json
import logging
import math
import shutil
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal

from adh.channels.base import Channel
from adh.contract import JobSpec, SourceChannel, check_job_spec, is_media_modality
from adh.contract.validation import JobSpecError
from adh.discovery.agent import RESEARCH_CACHE
from adh.discovery.approval import ApprovalDecision, Approver, AutoApprover
from adh.discovery.models import FetchPlan
from adh.generation.generator import Generator
from adh.llm import UsageTracker
from adh.verification import JudgePanel

from .engine_a import EngineAResult, plan_run, resume_run
from .engine_b import SEED_OVERSAMPLE, EngineBResult, run_engine_b
from .loop import rediscover_thin
from .run_store import load_plan, load_spec, save_plan, save_spec
from .state import atomic_write_text

logger = logging.getLogger(__name__)

Outcome = Literal["complete", "paused", "short", "no_sources"]

_BUILD_DONE = frozenset({"completed", "no_records"})
_ACQUIRED = frozenset({"completed", "no_sources"})
_UNREACHABLE = "sources_unreachable"
# Limits on what a run may use up in all: running it again starts from what is already used.
_USED_UP = frozenset({"max_pages_scraped", "max_llm_tokens", "max_cost_usd", "max_storage_mb"})
# Assume at least this share of further assets is kept, however bad the first batch was.
_MIN_KEEP_RATE = 0.2
_STALLED_ROUNDS = 2  # rounds without a single new record before giving up
_EXTERNAL = frozenset({SourceChannel.WEB, SourceChannel.DATASETS})
# Changing one of these makes the stored plan answer a different question.
_PLAN_FIELDS = ("description", "modality", "languages", "discovery", "allowed_licenses")
# What an earlier run left to continue from. In this order: deleting can be interrupted too,
# and then whatever is left still belongs together, or is refused for another spec.
_RUN_STATE = (
    "engine_b_state.json",
    "engine_b_verified.jsonl",
    "engine_b_dead_letter.jsonl",
    "state.json",
    "manifest.jsonl",
    "approval.json",
    "plan.json",
    "spec.json",
)


@dataclass
class MakeResult:
    outcome: Outcome
    reason: str
    target: int
    records: int  # counted in the delivered files, not in memory
    rounds: int = 0
    build: EngineBResult | None = None
    notes: list[str] = field(default_factory=list)


@dataclass
class _Run:
    """What every step of one ``make`` needs."""

    spec: JobSpec
    work: Path
    agent: object
    channels: dict[SourceChannel, Channel]
    approver: Approver
    generator: Generator | None
    judge: JudgePanel | None
    base_dir: Path | None
    notes: list[str] = field(default_factory=list)

    @property
    def media(self) -> bool:
        return is_media_modality(self.spec.modality)

    def acquire(self, plan: FetchPlan, **kwargs) -> EngineAResult:
        return resume_run(self.work, self._decide(plan), channels=self.channels, **kwargs)

    def build(self, *, n_seeds: int | None) -> EngineBResult:
        # A tracker per build: each one adds its own spend to the durable total.
        return run_engine_b(
            self.spec,
            work_dir=self.work,
            generator=self.generator,
            judge=self.judge,
            usage=UsageTracker(),
            n_seeds=n_seeds,
            schema_base_dir=self.base_dir,
        )

    def _decide(self, plan: FetchPlan) -> ApprovalDecision:
        """The approval for ``plan``; asks again only about sources nobody has seen."""
        path = self.work / "approval.json"
        stored = {"seen": [], "approved": [], "synthesis": None}
        if path.exists():
            stored = json.loads(path.read_text(encoding="utf-8"))
        seen, approved = set(stored["seen"]), set(stored["approved"])
        synthesis = stored["synthesis"]
        new = [s for s in plan.sources if s.source_id not in seen]
        if new or synthesis is None:
            decision = self.approver.review(replace(plan, sources=tuple(new)))
            approved |= decision.approved_source_ids
            synthesis = decision.approve_synthesis if synthesis is None else synthesis
        atomic_write_text(
            path,
            json.dumps(
                {
                    "seen": sorted(seen | {s.source_id for s in new}),
                    "approved": sorted(approved),
                    "synthesis": synthesis,
                },
                indent=2,
            ),
        )
        return ApprovalDecision(frozenset(approved), synthesis, reason="recorded approval")


def make_dataset(
    spec: JobSpec,
    *,
    work_dir: str | Path,
    agent,
    channels: dict[SourceChannel, Channel] | None = None,
    approver: Approver | None = None,
    generator: Generator | None = None,
    judge: JudgePanel | None = None,
    discovery_usage: UsageTracker | None = None,
    schema_base_dir: Path | None = None,
    fresh: bool = False,
    max_rounds: int = 8,
) -> MakeResult:
    """Take ``spec`` to a finished dataset in ``work_dir``, or say what stopped it."""
    check_job_spec(spec, base_dir=schema_base_dir).raise_if_errors()
    target = spec.target_size.records
    if target is None:
        raise JobSpecError("adh make needs target_size.records; a token budget has no finish line")
    run = _Run(
        spec=spec,
        work=Path(work_dir),
        agent=agent,
        channels=channels or {},
        approver=approver or AutoApprover(),
        generator=generator,
        judge=judge,
        base_dir=schema_base_dir,
    )
    if fresh:
        _start_over(run.work)

    def finish(outcome: Outcome, reason: str, build=None, rounds=0) -> MakeResult:
        return MakeResult(
            outcome=outcome,
            reason=reason,
            target=target,
            records=_delivered(build),
            rounds=rounds,
            build=build,
            notes=run.notes,
        )

    plan = _plan(run, discovery_usage)
    if not plan.sources and not plan.synthesis_aspects:
        run.notes.extend(plan.notes)
        return finish("no_sources", "discovery found nothing to build from")
    acquired = run.acquire(plan)
    if acquired.exit_reason not in _ACQUIRED and not _has_enough_to_start(acquired):
        run.notes.extend(acquired.notes)
        return finish("paused", _stopped("acquisition", acquired.exit_reason))
    if not acquired.chunks and not acquired.handoffs:
        run.notes.extend(acquired.notes)
        return finish("no_sources", "no source could be fetched")

    n_seeds: int | None = None
    result = run.build(n_seeds=n_seeds)
    rounds = stalled = 0
    while True:
        have = _delivered(result)
        if have >= target:
            return finish("complete", f"{have} record(s)", result, rounds)
        if result.exit_reason not in _BUILD_DONE:
            return finish("paused", _stopped("the build", result.exit_reason), result, rounds)
        if stalled >= _STALLED_ROUNDS:
            return finish("short", f"{stalled} rounds in a row added no record", result, rounds)
        if rounds >= max_rounds:
            return finish("short", f"round limit ({max_rounds}) reached", result, rounds)

        rounds += 1
        logger.info("%d of %d record(s); round %d looks for more", have, target, rounds)
        if run.media:
            found, stopped = _more_assets(run, result, missing=target - have)
            if stopped:
                return finish("paused", stopped, result, rounds)
            if not found and not result.left_open:
                return finish("short", "no further assets could be found", result, rounds)
        else:
            stopped = _more_text(run, result)
            if stopped:
                return finish("paused", stopped, result, rounds)
            n_seeds = (n_seeds or target * SEED_OVERSAMPLE) * 2
        result = run.build(n_seeds=n_seeds)
        stalled = stalled + 1 if _delivered(result) <= have else 0


# --------------------------------------------------------------------- steps
def _start_over(work: Path) -> None:
    """Forget the earlier run before anything new is written.

    Clearing its files one by one, as each step reaches them, left a run that was interrupted
    in between with the new spec next to the old plan and records. Downloaded pictures stay:
    they are found again by their source's id.
    """
    shutil.rmtree(work / RESEARCH_CACHE, ignore_errors=True)
    for name in _RUN_STATE:
        (work / name).unlink(missing_ok=True)


def _plan(run: _Run, usage: UsageTracker | None) -> FetchPlan:
    """The stored plan when there is one: discovery costs calls and may answer differently."""
    stored, plan = load_spec(run.work), load_plan(run.work)
    if stored is not None and plan is not None:
        changed = [
            name for name in _PLAN_FIELDS if getattr(stored, name) != getattr(run.spec, name)
        ]
        if changed:
            raise JobSpecError(
                f"{run.work} holds a run made with a different {', '.join(changed)}; "
                "start over with --fresh, or choose another --work-dir"
            )
        if stored.judge_config != run.spec.judge_config:
            run.notes.append(
                "judge_config has changed: records approved before that are kept as they were "
                "judged; start over with --fresh to judge all of them the new way"
            )
        if stored != run.spec:
            save_spec(run.work, run.spec)  # e.g. a larger target: the plan still fits
        if plan.sources or plan.synthesis_aspects:
            logger.info("continuing the run in %s", run.work)
            return plan
    return plan_run(run.spec, work_dir=run.work, agent=run.agent, usage=usage).plan


def _stopped(what: str, exit_reason: str) -> str:
    remedy = f"; raise limits.{exit_reason} in the spec first" if exit_reason in _USED_UP else ""
    return f"{what} stopped: {exit_reason}{remedy}"


def _has_enough_to_start(acquired: EngineAResult) -> bool:
    """Sources that cannot be reached now do not hold up what earlier runs brought in."""
    return acquired.exit_reason == _UNREACHABLE and bool(acquired.chunks)


def _more_assets(run: _Run, result: EngineBResult, *, missing: int) -> tuple[bool, str | None]:
    """Acquire further assets: deeper into the same searches, then with new ones.

    Whether there are any, and what stopped the search if it could not be finished.
    """
    plan = load_plan(run.work)
    before = _n_assets(run.work)
    keep_rate = max(_delivered(result) / max(before, 1), _MIN_KEEP_RATE)
    extra = max(2, math.ceil(missing / keep_rate))

    def found(plan: FetchPlan) -> tuple[bool, str | None]:
        acquired = run.acquire(plan, media_extra=extra)
        if _n_assets(run.work) > before:
            return True, None
        if acquired.exit_reason in _ACQUIRED:
            return False, None
        run.notes.extend(note for note in acquired.notes if note not in run.notes)
        return False, _stopped("acquisition", acquired.exit_reason)

    more, stopped = found(plan)
    if more or stopped:  # new searches would meet the same closed door
        return more, stopped
    everything = tuple(a.aspect_id for a in plan.aspects)
    merged, fresh, _dry = rediscover_thin(run.spec, plan, everything, run.agent, run.notes)
    if not fresh:
        return False, None
    save_plan(run.work, merged)
    return found(merged)


def _more_text(run: _Run, result: EngineBResult) -> str | None:
    """New sources for thin topics. Further questions come from a larger seed plan."""
    thin = tuple(result.coverage.thin_aspects)
    if not thin or not _EXTERNAL & set(run.spec.discovery.channels):
        return None
    plan = load_plan(run.work)
    merged, fresh, _dry = rediscover_thin(run.spec, plan, thin, run.agent, run.notes)
    if not fresh:
        return None
    save_plan(run.work, merged)
    acquired = run.acquire(merged)
    if acquired.exit_reason not in _ACQUIRED:
        return _stopped("acquisition", acquired.exit_reason)
    return None


# ------------------------------------------------------------------- counting
def _delivered(build: EngineBResult | None) -> int:
    """Records in the files on disk that also pass the record schema."""
    if build is None or build.quality_report is None:
        return 0
    report = build.quality_report
    return round(report.total_records * report.schema_validation_pass_rate)


def _n_assets(work: Path) -> int:
    path = work / "manifest.jsonl"
    if not path.exists():
        return 0
    rows = (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line)
    return sum(1 for row in rows if row.get("source_channel") == SourceChannel.MEDIA.value)
