"""Engine B driver — corpus + hand-offs -> verified, deduplicated dataset (OUTLINE §2).

Mirrors the Engine A driver's discipline (resumable, metered, limit-bounded) for the
synthesis + curation half:

    load Engine A corpus/hand-offs (§1) -> seed/taxonomy (§2.1) -> generate (§2.2)
      -> novelty gate + tiered verify (§2.3) -> near-dedup + decontaminate (§2.4)
      -> format/validate + dead-letter (§2.5) -> shards + datasheet/croissant (§4.1)

Every model call is metered into a :class:`UsageTracker`; the circuit breaker gates
generation on ``max_llm_tokens`` / ``max_cost_usd`` / ``max_runtime_seconds``; and
verified candidates are journaled to ``engine_b_verified.jsonl`` so a killed run
resumes without regenerating. A model outage stops the build with exit reason
``model_unavailable`` and leaves the untried seeds open, so rerunning continues from
there once the model is back. A coverage report against the taxonomy flags thin
aspects — the signal Engine A uses to re-discover (the coverage-gap loop).
"""

from __future__ import annotations

import json
import logging
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable

from adh.contract import (
    JobSpec,
    Record,
    RecordValidationError,
    SourceChannel,
    check_job_spec,
    get_verifier_hook,
    is_media_modality,
    load_record_schema,
)
from adh.corpus import CorpusChunk, CorpusStore, LocalCorpusStore, SynthesisHandoff
from adh.curation import (
    Decontaminator,
    Deduper,
    assign_split,
    build_record,
    dead_letter_row,
    resolve_redactor,
)
from adh.discovery.models import Aspect
from adh.generation import (
    Candidate,
    CoverageReport,
    NoveltyGate,
    SeedEngine,
    SeedSkipped,
    build_generator,
    coverage_report,
)
from adh.generation.generator import Generator
from adh.delivery import (
    DeliveryResult,
    DatasetQualityReport,
    emit_docs,
    evaluate_dataset,
    write_dataset,
)
from adh.generation.media_packager import package_asset
from adh.generation.models import make_candidate_id
from adh.llm import ModelUnavailableError, Outage, TokenUsage, UsageTracker
from adh.verification import JudgePanel, VerificationRouter, Verdict, build_judge

from .limits import CircuitBreaker, RunMetrics
from .run_store import load_plan
from .state import atomic_write_text

logger = logging.getLogger(__name__)

# Seeds planned per target record. Live runs keep ~4 in 10 seeds (junk grounding is
# skipped, the jury rejects some), so one seed per record falls far short. Generation
# stops once the target is verified, so unneeded seeds cost nothing.
SEED_OVERSAMPLE = 3

# Exit reason when a configured model could not be used. Not a success: rerun to continue.
MODEL_UNAVAILABLE = "model_unavailable"
# Seeds in a row a passing outage (timeout, overload) may cost before the build stops. More
# than one, so a single input that hangs the model cannot block the seeds after it.
MAX_CONSECUTIVE_OUTAGES = 3
# Builds in which a seed may go unanswered while the seeds around it are not. Without a limit
# an input that hangs the model every time, once it is the last one open, would report an
# outage on every run and the job would never end.
MAX_UNANSWERED = 3
# Earlier questions on the same topic shown to the generator so it writes a new one.
AVOID_RECENT = 8
_AVOID_CHARS = 240


@dataclass
class EngineBResult:
    job_id: str
    records: list[Record]
    metrics: RunMetrics
    coverage: CoverageReport
    delivery: DeliveryResult
    docs: list[Path]
    exit_reason: str
    work_dir: Path
    dataset_dir: Path
    dead_letter_path: Path
    summary_path: Path
    counts: dict[str, int] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    quality_report: DatasetQualityReport | None = None  # offline quality card (§4.2)
    left_open: int = 0  # seeds passed over because a model did not answer; a rebuild retries them

    @property
    def n_records(self) -> int:
        return len(self.records)


def run_engine_b(
    spec: JobSpec,
    *,
    work_dir: str | Path,
    generator: Generator | None = None,
    judge: JudgePanel | None = None,
    store: CorpusStore | None = None,
    usage: UsageTracker | None = None,
    seed_engine: SeedEngine | None = None,
    n_seeds: int | None = None,
    resume: bool = True,
    schema_base_dir: Path | None = None,
    clock_seconds: Callable[[], float] = time.monotonic,
) -> EngineBResult:
    """Build a verified dataset from an Engine A run directory."""
    # Validate before constructing models, consuming tokens, or resetting any
    # prior build artifacts. A missing Tier-1 oracle would reject every candidate.
    check_job_spec(spec, base_dir=schema_base_dir).raise_if_errors()
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    job_id = spec.job_id or spec.name
    dataset_dir = work / "dataset"
    store = store or LocalCorpusStore(work / "corpus")
    usage = usage or UsageTracker()
    breaker = CircuitBreaker(spec.limits)
    notes: list[str] = []

    verified_path = work / "engine_b_verified.jsonl"
    dead_letter_path = work / "engine_b_dead_letter.jsonl"
    summary_path = work / "engine_b_summary.json"
    if not resume:
        for p in (verified_path, dead_letter_path, _bstate_path(work)):
            p.unlink(missing_ok=True)

    # ---- record schema + Tier-1 verifier hook ----
    schema, hook = _load_schema(spec, schema_base_dir)

    # ---- Engine A outputs ----
    plan = load_plan(work)
    aspects: tuple[Aspect, ...] = plan.aspects if plan else ()
    chunks, handoffs = load_corpus(work, store)

    # ---- collaborators (offline heuristics unless a model is configured) ----
    generator = generator or build_generator(spec, usage=usage)
    judge = judge or build_judge(spec, usage=usage)
    router = VerificationRouter(
        spec=spec, verifier_hook=hook, judge=judge, base_dir=schema_base_dir
    )
    novelty = NoveltyGate()

    # ---- seed the sampling space (diversity_strategy honored from the spec) ----
    target = _target_records(spec)
    media = is_media_modality(spec.modality)
    default_seeds = max(len(chunks), 1) if media else target * SEED_OVERSAMPLE
    seeds = (
        seed_engine
        or SeedEngine(
            seed=int(spec.generation_params.get("seed", 42)),
            diversity_strategy=spec.diversity_strategy,
        )
    ).plan(
        job_id,
        aspects=aspects,
        chunks=chunks,
        handoffs=handoffs,
        n_seeds=n_seeds or default_seeds,
        spec=spec,
    )

    # ---- durable state + prior verified candidates ----
    state = _load_bstate(work, job_id, resume)
    state.meter(usage)
    kept: list[tuple[Candidate, Verdict]] = _load_verified(verified_path) if resume else []
    progress = _TargetProgress(spec, aspects, target)
    for cand, _ in kept:
        novelty.is_novel(_novelty_key(cand))  # re-prime so resume keeps the diversity gate honest
        progress.add(cand)
    if kept:
        notes.append(f"resumed: {len(kept)} verified candidate(s) from prior run")
    decided = any(n for name, n in state.counters.items() if name != "generation_errors")
    if resume and not kept and state.completed_seed_ids and not decided:
        # A prior build marked seeds complete but generated nothing — the signature of a
        # transient provider outage swallowed inside the generator. Bookkeeping without
        # work must not strand the run: clear it so this build regenerates. (Inputs the
        # model looked at and skipped are work: they stay done.)
        stranded = len(state.completed_seed_ids)
        state.completed_seed_ids.clear()
        notes.append(
            f"prior build marked {stranded} seed(s) complete but generated nothing "
            "(likely a transient provider outage) — clearing seed bookkeeping to regenerate"
        )
        _save_bstate(work, state)

    # ---- generate -> verify (metered, limit-bounded, resumable), then
    # ---- curate (PII policy + per-shard dedup + decontaminate) -> records ----
    while True:
        exit_reason = _generate_and_verify(
            seeds,
            spec=spec,
            generator=generator,
            router=router,
            novelty=novelty,
            store=store,
            state=state,
            kept=kept,
            verified_path=verified_path,
            breaker=breaker,
            work=work,
            clock_seconds=clock_seconds,
            progress=progress,
        )
        curation_notes: list[str] = []
        records, accepted_aspects, dead, dup_count, pii_stats = _curate(
            kept, spec=spec, schema=schema, schema_base_dir=schema_base_dir, notes=curation_notes
        )
        if exit_reason is not None or len(records) >= target or not progress.reached():
            break
        # Curation took verified records out, e.g. for personal data: make up for them.
        progress.target += target - len(records)
    notes.extend(state.notes)
    if state.outage:
        notes.append(
            f"stopped because a model was unavailable: {state.outage}. Finished records are "
            "kept; run the same command again, without --fresh, to continue"
        )
    elif state.left_open:
        notes.append(f"{state.left_open} seed(s) left for a later build: a model did not answer")
    given_up = state.counters.get("given_up", 0)
    if given_up:
        notes.append(f"{given_up} seed(s) given up: no answer in {MAX_UNANSWERED} builds")
    skipped = state.counters.get("skipped_grounding", 0)
    if skipped and media:
        notes.append(
            f"captioner skipped {skipped}/{len(seeds)} asset(s): off topic or not usable "
            "(blurred, mostly text, collage, unreadable)"
        )
    elif skipped:
        notes.append(
            f"generator skipped {skipped}/{len(seeds)} seed(s): grounding not substantive "
            "(navigation, index or unrelated pages) — improve crawl quality to raise yield"
        )
    exhausted = getattr(generator, "exhausted", 0)
    if exhausted:
        notes.append(
            f"generator exhausted {exhausted}/{len(seeds)} seed(s) across every configured "
            "tier — check provider health and ADH_GENERATOR_MODELS"
        )

    notes.extend(curation_notes)
    _write_dead_letter(dead_letter_path, dead)

    if exit_reason is None:
        exit_reason = "completed" if records else "no_records"
    if len(records) < target:
        notes.append(f"short of target: {len(records)}/{target} record(s) ({exit_reason})")

    metrics = state.metrics

    # ---- deliver: shards + manifest + documentation-as-byproduct ----
    # media_staging holds the content-addressed clips Engine A downloaded; layouts
    # copy from there into the dataset. Absent for text jobs (no-op).
    delivery = write_dataset(
        records,
        spec=spec,
        out_dir=dataset_dir,
        exit_reason=exit_reason,
        staged_media_root=work / "media_staging",
    )
    notes.extend(delivery.notes)
    coverage = coverage_report(accepted_aspects, aspects, target)

    counts = _counts(
        state,
        records=records,
        duplicates=dup_count,
        dead=len(dead),
        coverage=coverage,
        pii=pii_stats,
        metrics=metrics,
    )
    docs: list[Path] = []
    if spec.emit_datasheet:
        docs = emit_docs(
            spec,
            stats={
                **counts,
                "counts_by_split": delivery.counts_by_split,
                "file_licenses": Counter(r.source_license or "unknown" for r in records)
                if media
                else {},
            },
            files=_croissant_files(delivery, dataset_dir),
            out_dir=dataset_dir,
        )

    # ---- offline quality card (§4.2): markdown beside the shards + into the summary
    quality = evaluate_dataset(
        dataset_dir, schema=schema, references=_decontam_references(spec, schema_base_dir)
    )
    quality_md_path = dataset_dir / "quality_report.md"
    quality_md_path.write_text(quality.to_markdown(), encoding="utf-8")

    _write_summary(
        summary_path,
        spec,
        exit_reason,
        metrics,
        counts,
        delivery,
        coverage,
        notes,
        quality=_quality_summary(quality),
        dataset_dir=dataset_dir,
    )

    return EngineBResult(
        job_id=job_id,
        records=records,
        metrics=metrics,
        coverage=coverage,
        delivery=delivery,
        docs=docs,
        exit_reason=exit_reason,
        work_dir=work,
        dataset_dir=dataset_dir,
        dead_letter_path=dead_letter_path,
        summary_path=summary_path,
        counts=counts,
        notes=notes,
        quality_report=quality,
        left_open=state.left_open,
    )


# --------------------------------------------------------------------- generation loop
def _generate_and_verify(
    seeds,
    *,
    spec,
    generator,
    router,
    novelty,
    store,
    state,
    kept,
    verified_path,
    breaker,
    work,
    clock_seconds,
    progress: _TargetProgress,
) -> str | None:
    start = clock_seconds()
    total = len(seeds)
    media = is_media_modality(spec.modality)
    covered = _Covered(kept)
    state.left_open = 0
    unanswered = []  # seeds in a row lost to a model outage
    done_before = sum(1 for s in seeds if s.seed_id in state.completed_seed_ids)
    logger.info(
        "engine B: %d seed(s) to generate (%d already complete), stopping at %d distinct record(s)",
        total - done_before,
        done_before,
        progress.target,
    )
    for seed in seeds:
        if seed.seed_id in state.completed_seed_ids:
            continue
        if progress.reached():
            thin = progress.thin_aspects()
            if not thin:
                _note_once(
                    state,
                    f"target reached: {progress.distinct} distinct record(s) after "
                    f"{done_before}/{total} seed(s); the remaining seeds were not needed",
                )
                _save_bstate(work, state)
                return None
            if seed.aspect_id not in thin:
                continue  # left unmarked: a later build may still need it
            _note_once(
                state,
                f"target reached; generating only for thin aspect(s): {', '.join(thin)}",
            )
        metrics = state.metrics
        trip = breaker.check(
            metrics,
            storage_mb=_storage_mb(store, seed.job_id),
            elapsed_seconds=clock_seconds() - start,
        )
        if trip is not None:
            state.notes.append(f"circuit breaker: {trip}")
            return trip.reason

        if media and not _asset_passes(seed, spec=spec, router=router, state=state):
            _finish_seed(work, state, seed)
            continue
        try:
            try:
                cands = generator.generate(
                    replace(seed, avoid=covered.recent(seed.aspect_id)), spec=spec, store=store
                )
            except (SeedSkipped, ModelUnavailableError):
                raise
            except Exception as exc:  # noqa: BLE001 - a failed seed must not kill the run
                logger.warning("generation failed for seed %s: %s", seed.seed_id, exc)
                state.counters["generation_errors"] += 1
                _finish_seed(work, state, seed)  # durable evidence even if every seed fails
                continue
            # Verified before anything is recorded: an outage half way leaves the seed open.
            judged = [_judged(cand, router, novelty, covered) for cand in cands]
        except SeedSkipped as exc:
            logger.info("seed %s skipped: %s", seed.seed_id, exc.reason)
            state.counters["skipped_grounding"] += 1
            _finish_seed(work, state, seed)
            continue
        except ModelUnavailableError as exc:
            unanswered.append(seed)
            state.left_open += 1
            logger.warning("seed %s left for later: %s", seed.seed_id, exc)
            if exc.kind is Outage.PERMANENT or len(unanswered) >= MAX_CONSECUTIVE_OUTAGES:
                state.outage = str(exc)
                return MODEL_UNAVAILABLE
            continue  # the seed stays open: nothing was decided about it
        _count_unanswered(work, state, unanswered)
        unanswered = []
        for cand, verdict in judged:
            state.counters["generated"] += 1
            if verdict is None:
                state.counters["dropped_novelty"] += 1
                continue
            if verdict.dropped:
                _record_rejection(state, cand, verdict)
                continue
            kept.append((cand, verdict))
            progress.add(cand)
            covered.add(cand)
            _append_verified(verified_path, cand, verdict)
        _finish_seed(work, state, seed)
        done_before += 1
        c = state.counters
        logger.info(
            "engine B progress: seed %d/%d (%s) — generated=%d kept=%d "
            "dropped_verifier=%d dropped_jury=%d errors=%d",
            done_before,
            total,
            seed.aspect_id,
            c.get("generated", 0),
            len(kept),
            c.get("dropped_verifier", 0),
            c.get("dropped_jury", 0),
            c.get("generation_errors", 0),
        )
    if _count_unanswered(work, state, unanswered):
        # The last seeds failed on an outage and nothing after them succeeded.
        state.outage = "the last seed(s) could not reach a model"
        return MODEL_UNAVAILABLE
    return None


def _judged(
    cand: Candidate, router: VerificationRouter, novelty, covered: _Covered
) -> tuple[Candidate, Verdict | None]:
    """The candidate as approved, and the verdict; ``None`` for one that is not new."""
    if not novelty.is_novel(_novelty_key(cand)):
        return cand, None
    verdict = router.verify(cand, earlier=covered.near(cand))
    if verdict.kept and verdict.output:
        cand = replace(
            cand,
            output=verdict.output,
            candidate_id=make_candidate_id(cand.job_id, cand.aspect_id, cand.input, verdict.output),
        )
    return cand, verdict


def _count_unanswered(work: Path, state: _BState, seeds: list) -> int:
    """Count one more try for ``seeds``, give up those that had enough; how many stay open.

    Not called when the build stops for an outage: that says nothing about the seeds.
    """
    still_open = 0
    for seed in seeds:
        tries = state.unanswered[seed.seed_id] = state.unanswered.get(seed.seed_id, 0) + 1
        if tries < MAX_UNANSWERED:
            still_open += 1
            _save_bstate(work, state)
            continue
        logger.warning("seed %s given up: no answer in %d builds", seed.seed_id, tries)
        state.counters["given_up"] += 1
        state.left_open -= 1
        _finish_seed(work, state, seed)
    return still_open


def _finish_seed(work: Path, state: _BState, seed) -> None:
    state.completed_seed_ids.add(seed.seed_id)
    _save_bstate(work, state)


def _asset_passes(seed, *, spec, router: VerificationRouter, state) -> bool:
    """Check the staged file itself before a model spends time on it."""
    asset = package_asset(seed, spec=spec)
    if asset is None:
        return False
    verdict = router.check_asset(asset)
    if verdict is None or verdict.kept:
        return True
    _record_rejection(state, asset, verdict)
    return False


def _record_rejection(state, cand: Candidate, verdict: Verdict) -> None:
    state.counters[f"dropped_{verdict.stage}"] += 1
    logger.warning(
        "candidate %s rejected at %s: %s", cand.candidate_id, verdict.stage, verdict.reason
    )
    # Keep a bounded sample of distinct reasons in the durable build summary, without
    # persisting rejected (potentially PII) content.
    note = f"verification rejection ({verdict.stage}): {verdict.reason[:500]}"
    if (
        note not in state.notes
        and sum(n.startswith("verification rejection (") for n in state.notes) < 10
    ):
        state.notes.append(note)


class _Covered:
    """Accepted questions per aspect and page, newest last, which are not to be asked again."""

    def __init__(self, kept: list[tuple[Candidate, Verdict]]) -> None:
        self._inputs: dict[str, list[str]] = defaultdict(list)
        self._by_page: dict[str, list[str]] = defaultdict(list)
        for cand, _ in kept:
            self.add(cand)

    def add(self, cand: Candidate) -> None:
        if cand.media is None:
            text = " ".join(cand.input.split())[:_AVOID_CHARS]
            self._inputs[cand.aspect_id].append(text)
            if cand.source_url:
                self._by_page[cand.source_url].append(text)

    def recent(self, aspect_id: str) -> tuple[str, ...]:
        return tuple(self._inputs[aspect_id][-AVOID_RECENT:])

    def near(self, cand: Candidate) -> tuple[str, ...]:
        """The questions ``cand`` may repeat: a page can serve more than one aspect."""
        if cand.media is not None:
            return ()
        same_page = self._by_page[cand.source_url or ""][-AVOID_RECENT:]
        return tuple(dict.fromkeys([*self.recent(cand.aspect_id), *same_page]))


# --------------------------------------------------------------------- curation stage
def _curate(kept, *, spec, schema, schema_base_dir, redactor=None, notes=None):
    """PII policy (§2.4) -> per-shard near-dedup + decontaminate (§2.4) -> format.

    Returns ``(records, accepted_aspects, dead_letter_rows, duplicate_count,
    pii_stats)``; ``pii_stats`` is ``{"pii_dropped": int, "pii_redacted": int}``.
    Dedup clusters live *inside* their split (identical text landing in two
    shards yields two representatives) so eval splits keep their own copies of
    recurring content. ``notes`` collects loud-degradation messages (e.g. an
    unenforceable PII default) for the run summary.
    """
    notes = notes if notes is not None else []
    redactor = resolve_redactor(spec, injected=redactor, notes=notes)
    pii_stats = {"pii_dropped": 0, "pii_redacted": 0}

    survivors: list[tuple[Candidate, Verdict]] = []
    dead: list[dict] = []
    for cand, verdict in kept:
        if redactor is None:
            survivors.append((cand, verdict))
            continue
        input_entities = redactor.analyze(cand.input)
        output_entities = redactor.analyze(cand.output)
        if not input_entities and not output_entities:
            survivors.append((cand, verdict))
            continue
        entity_types = sorted({e.entity_type for e in [*input_entities, *output_entities]})
        if spec.pii_policy == "drop":
            error = RecordValidationError(
                f"pii_policy='drop': candidate bears {', '.join(entity_types)}", record=None
            )
            dead.append(dead_letter_row(cand, error))
            pii_stats["pii_dropped"] += 1
            continue
        cand = replace(
            cand,
            input=redactor.redact(cand.input, input_entities),
            output=redactor.redact(cand.output, output_entities),
            generation_params={
                **cand.generation_params,
                "pii_redaction": {
                    "tool": redactor.name,
                    "policy": "redact",
                    "entity_types": entity_types,
                },
            },
        )
        pii_stats["pii_redacted"] += 1
        survivors.append((cand, verdict))

    decon = Decontaminator.from_paths(spec.decontaminate_against, base_dir=schema_base_dir)
    media_modality = is_media_modality(spec.modality)
    deduper = _job_deduper(spec)
    contaminated_flags = [
        decon.is_contaminated(c.output) or decon.is_contaminated(c.input) for c, _ in survivors
    ]
    # the split each candidate will land in — computed with the same deterministic
    # assign_split build_record uses, so clustering and record stamping agree
    split_of = [
        assign_split(c.candidate_id, spec.splits, contaminated=flag)
        for (c, _), flag in zip(survivors, contaminated_flags)
    ]
    assigns = deduper.cluster_per_split(
        list(zip(split_of, [_dedup_text(c, media_modality) for c, _ in survivors]))
    )

    records: list[Record] = []
    accepted_aspects: list[str] = []
    duplicates = 0
    for (cand, verdict), flag, assign in zip(survivors, contaminated_flags, assigns):
        if assign.is_duplicate:
            duplicates += 1
            continue  # deduplicated dataset: keep the shard's representative, drop near-dups
        try:
            record = build_record(
                cand, spec=spec, schema=schema, verdict=verdict, dedup=assign, contaminated=flag
            )
        except RecordValidationError as exc:
            dead.append(dead_letter_row(cand, exc))
            continue
        records.append(record)
        accepted_aspects.append(cand.aspect_id)
    return records, accepted_aspects, dead, duplicates, pii_stats


# --------------------------------------------------------------------- loaders
def load_corpus(work: Path, store: CorpusStore) -> tuple[list[CorpusChunk], list[SynthesisHandoff]]:
    """Reconstruct Engine A's corpus chunks + synthesis hand-offs from its manifest."""
    manifest = Path(work) / "manifest.jsonl"
    chunks: list[CorpusChunk] = []
    handoffs: list[SynthesisHandoff] = []
    if not manifest.exists():
        return chunks, handoffs
    for line in manifest.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        kind = row.get("kind")
        if kind == "chunk":
            preview = ""
            uri = row.get("content_uri", "")
            is_media = row.get("source_channel") == SourceChannel.MEDIA.value
            if uri and not (Path(uri).exists() if is_media else store.exists(uri)):
                # Without a text, a model would write from memory and cite the page all the
                # same; without its picture, a seed would be crossed off unseen.
                raise FileNotFoundError(
                    f"the source file {uri} is gone, though {manifest} lists it; run from the "
                    "folder the run was started in, put the file back, or start over"
                )
            if uri and not is_media:
                preview = store.get(uri).strip()[:280]
            chunks.append(CorpusChunk.from_manifest_row(row, text_preview=preview))
        elif kind == "handoff":
            handoffs.append(
                SynthesisHandoff(
                    job_id=row["job_id"],
                    aspect_id=row["aspect_id"],
                    topic=row.get("topic", ""),
                    keywords=tuple(row.get("keywords", [])),
                )
            )
    return chunks, handoffs


def _load_schema(spec, schema_base_dir) -> tuple[dict, dict | None]:
    schema = load_record_schema(spec.record_schema_ref, base_dir=schema_base_dir)
    return schema, get_verifier_hook(schema)


# --------------------------------------------------------------------- durable state
@dataclass
class _BState:
    job_id: str
    completed_seed_ids: set[str] = field(default_factory=set)
    base_metrics: RunMetrics = field(default_factory=RunMetrics)  # spend carried across resumes
    counters: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    notes: list[str] = field(default_factory=list)
    unanswered: dict[str, int] = field(default_factory=dict)  # seed id -> builds without a reply
    # Why this build stopped early, and the seeds it passed over; not carried into the next one.
    outage: str = ""
    left_open: int = 0
    _usage: UsageTracker = field(default_factory=UsageTracker, repr=False)
    _already: TokenUsage = field(default_factory=TokenUsage, repr=False)

    def meter(self, usage: UsageTracker) -> None:
        """Count what ``usage`` records from now on; it may already hold earlier builds."""
        self._usage, self._already = usage, usage.total

    @property
    def metrics(self) -> RunMetrics:
        """All spend so far. Saved with every seed, so a resume keeps its spending limits."""
        now, before = self._usage.total, self._already
        cost = None if now.cost_usd is None else now.cost_usd - (before.cost_usd or 0.0)
        return self.base_metrics.add_tokens(now.total_tokens - before.total_tokens).add_cost(cost)

    def to_dict(self) -> dict:
        return {
            "job_id": self.job_id,
            "completed_seed_ids": sorted(self.completed_seed_ids),
            "metrics": self.metrics.to_dict(),
            "counters": dict(self.counters),
            "notes": self.notes,
            "unanswered": self.unanswered,
        }


def _bstate_path(work: Path) -> Path:
    return Path(work) / "engine_b_state.json"


def _load_bstate(work: Path, job_id: str, resume: bool) -> _BState:
    p = _bstate_path(work)
    if resume and p.exists():
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if data.get("job_id") == job_id:
                st = _BState(
                    job_id=job_id,
                    completed_seed_ids=set(data.get("completed_seed_ids", [])),
                    base_metrics=RunMetrics.from_dict(data.get("metrics", {})),
                    notes=list(data.get("notes", [])),
                    unanswered=dict(data.get("unanswered", {})),
                )
                st.counters = defaultdict(int, data.get("counters", {}))
                return st
            logger.warning("%s holds state for another job; starting fresh", p)
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning(
                "%s is unreadable (%s); starting fresh, so the seeds done and the tokens spent "
                "by earlier builds no longer count",
                p,
                exc,
            )
    return _BState(job_id=job_id)


def _save_bstate(work: Path, state: _BState) -> None:
    atomic_write_text(_bstate_path(work), json.dumps(state.to_dict(), indent=2))


def _append_verified(path: Path, cand: Candidate, verdict: Verdict) -> None:
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"candidate": cand.to_dict(), "verdict": verdict.to_dict()}) + "\n")


def _load_verified(path: Path) -> list[tuple[Candidate, Verdict]]:
    out: list[tuple[Candidate, Verdict]] = []
    if not path.exists():
        return out
    text = path.read_text(encoding="utf-8")
    whole = text[: text.rfind("\n") + 1]
    if whole != text:
        # A kill cut the last record short. Its seed was not marked done yet, so it is written
        # again; the half line has to go, or the next record would be appended to it.
        logger.warning("%s ends in half a record; writing that one again", path)
        atomic_write_text(path, whole)
    for line in whole.splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        out.append((Candidate.from_dict(row["candidate"]), Verdict.from_dict(row["verdict"])))
    return out


def _write_dead_letter(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.unlink(missing_ok=True)
        return
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


# --------------------------------------------------------------------- small helpers
def _novelty_key(cand: Candidate) -> str:
    """Video candidates collide on asset identity (media sha); text ones on payload."""
    return cand.media.sha256 if cand.media is not None else cand.input


def _note_once(state, note: str) -> None:
    if note not in state.notes:
        state.notes.append(note)


def _job_deduper(spec: JobSpec) -> Deduper:
    """The near-dedup curation applies; generation counts progress with the same one."""
    if is_media_modality(spec.modality):
        # MinHash degenerates on short captions, and identical captions over
        # different assets ARE training signal — cluster on asset identity instead.
        return Deduper(method="exact")
    return Deduper(
        method=spec.dedup_policy.method,
        ngram=spec.dedup_policy.ngram,
        jaccard=spec.dedup_policy.jaccard,
    )


class _TargetProgress:
    """Distinct verified records per aspect, measured against the build target.

    Counts what curation will ship (one per near-duplicate cluster), not raw verified
    candidates, so a build never stops short on duplicates. Clustering here is across
    splits, which is at least as strict as curation's per-split clustering.
    """

    def __init__(self, spec: JobSpec, aspects: tuple[Aspect, ...], target: int) -> None:
        self.target = target
        self._aspects = aspects
        self._media = is_media_modality(spec.modality)
        self._index = _job_deduper(spec).index()
        self._aspect_ids: list[str] = []

    def add(self, cand: Candidate) -> None:
        if not self._index.add(_dedup_text(cand, self._media)).is_duplicate:
            self._aspect_ids.append(cand.aspect_id)

    @property
    def distinct(self) -> int:
        return len(self._aspect_ids)

    def reached(self) -> bool:
        return self.distinct >= self.target

    def thin_aspects(self) -> tuple[str, ...]:
        return coverage_report(self._aspect_ids, self._aspects, self.target).thin_aspects


def _dedup_text(cand: Candidate, media_modality: bool) -> str:
    """The string dedup clusters on: media sha for media jobs, output text otherwise."""
    if media_modality and cand.media is not None:
        return cand.media.sha256
    return cand.output


def _target_records(spec: JobSpec) -> int:
    if spec.target_size.records:
        return spec.target_size.records
    return max(1, spec.target_size.tokens // 512)  # the contract requires one of the two


def _storage_mb(store: CorpusStore, job_id: str) -> float:
    size = getattr(store, "size_mb", None)
    return size(job_id) if callable(size) else 0.0


def _counts(state, *, records, duplicates, dead, coverage, pii, metrics) -> dict:
    generated = state.counters.get("generated", 0)
    accepted = len(records)
    return {
        "generated": generated,
        "generation_errors": state.counters.get("generation_errors", 0),
        "skipped_grounding": state.counters.get("skipped_grounding", 0),
        "accepted": accepted,
        "accept_rate": (accepted / generated) if generated else 0.0,
        "dropped_novelty": state.counters.get("dropped_novelty", 0),
        "dropped_quality": state.counters.get("dropped_quality", 0),
        "dropped_verifier": state.counters.get("dropped_verifier", 0),
        "dropped_jury": state.counters.get("dropped_jury", 0),
        "duplicates": duplicates,
        "dead_lettered": dead,
        "pii_dropped": pii["pii_dropped"],
        "pii_redacted": pii["pii_redacted"],
        "contaminated": sum(1 for r in records if r.contamination_flag),
        "total_records": accepted,
        # OUTLINE §3.4 efficiency per accepted record; cost stays None unless a
        # provider surfaced spend (decision 4 — no self-maintained price table).
        "tokens_per_accepted_record": (metrics.llm_tokens / accepted) if accepted else None,
        "cost_per_accepted_record": (
            round(metrics.cost_usd / accepted, 6)
            if accepted and metrics.cost_usd is not None
            else None
        ),
        "thin_aspects": list(coverage.thin_aspects),
    }


def _decontam_references(spec: JobSpec, schema_base_dir: Path | None) -> list[Path] | None:
    """Resolve ``decontaminate_against`` against the spec base dir (same rule as curation)."""
    out: list[Path] = []
    for ref in spec.decontaminate_against or []:
        p = Path(ref)
        if not p.is_absolute() and schema_base_dir is not None:
            p = Path(schema_base_dir) / p
        out.append(p)
    return out or None


def _croissant_files(delivery: DeliveryResult, dataset_dir: Path) -> list[str]:
    """Distribution ids for croissant: dataset-dir-relative POSIX paths.

    Layout assets (videos/, media/) keep their subdirectory instead of being
    flattened to a basename; anything outside the dataset dir falls back to its
    bare name.
    """
    names = []
    for f in delivery.files:
        if f.is_relative_to(dataset_dir):
            names.append(f.relative_to(dataset_dir).as_posix())
        else:
            names.append(f.name)
    return sorted(set(names))


def _quality_summary(q: DatasetQualityReport) -> dict:
    """The JSON-serializable slice of the quality report for the run summary."""
    return {
        "total_records": q.total_records,
        "counts_by_split": q.counts_by_split,
        "duplicate_rate": round(q.duplicate_rate, 4),
        "contamination_residual_count": q.contamination_residual_count,
        "license_coverage": round(q.license_coverage, 4),
        "schema_validation_pass_rate": round(q.schema_validation_pass_rate, 4),
        "n_media_assets": q.n_media_assets,
        "total_media_seconds": round(q.total_media_seconds, 3),
        "warnings": list(q.warnings),
    }


def _write_summary(
    path,
    spec,
    exit_reason,
    metrics,
    counts,
    delivery,
    coverage,
    notes,
    *,
    quality=None,
    dataset_dir: Path | None = None,
) -> None:
    summary = {
        "job_id": spec.job_id or spec.name,
        "engine": "B",
        "exit_reason": exit_reason,
        "metrics": metrics.to_dict(),
        "counts": counts,
        "output_format": delivery.format,
        "counts_by_split": delivery.counts_by_split,
        "coverage": coverage.to_dict(),
        "notes": notes,
    }
    if quality is not None:
        summary["quality"] = quality
    if dataset_dir is not None:
        summary["dataset_dir"] = str(dataset_dir)
        summary["files"] = _dataset_files(dataset_dir)
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")


def _dataset_files(dataset_dir: Path) -> list[dict]:
    """What the build wrote, for the console: top-level files one by one, folders rolled up.

    Media layouts can hold thousands of clips, so each subfolder is one entry
    with its file count and total size instead of a line per asset.
    """
    if not dataset_dir.is_dir():
        return []
    out: list[dict] = []
    for entry in sorted(dataset_dir.iterdir(), key=lambda p: p.name):
        if entry.is_file():
            out.append({"path": entry.name, "bytes": entry.stat().st_size})
        elif entry.is_dir():
            files = [f for f in entry.rglob("*") if f.is_file()]
            out.append(
                {
                    "path": f"{entry.name}/",
                    "bytes": sum(f.stat().st_size for f in files),
                    "files": len(files),
                }
            )
    return out
