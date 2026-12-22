"""The Source Discovery Agent — the intelligent core (OUTLINE §1.0).

Given only a goal + record shape (NO sources), answer "where does this data live?"
as a research loop over the search and registry ports:

    1. Decompose the goal into aspects.
    2. Generate and persist the complete, channel-scoped search plan.
    3. Route each aspect and execute the planned queries: datasets > web > synthesis.
    4. Evaluate each candidate against the spec (shape / quality / license / freshness / yield).
    5. Rank + dedupe -> a FetchPlan.

Modes: ``auto`` (goal only), ``seeded`` (expand from hints), ``fixed`` (exact sources).
The approval gate and coverage-gap re-discovery live in sibling modules.
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, runtime_checkable
from urllib.parse import urlparse

from adh.contract import (
    DiscoveryMode,
    JobSpec,
    SourceChannel,
    is_media_modality,
    resolved_media_types,
)
from adh.contract.licenses import normalize_license
from adh.junk import is_junk_source
from adh.llm import (
    AspectDraft,
    CandidateAssessment,
    CandidateText,
    HeuristicLLMProvider,
    LLMProvider,
)
from adh.search import (
    DatasetRegistry,
    InMemoryDatasetRegistry,
    InMemorySearchProvider,
    SearchProvider,
)
from adh.telemetry import current_telemetry

from .models import Aspect, CandidateSource, FetchPlan, RankedSource, SourceEvaluation

if TYPE_CHECKING:
    from adh.channels.media import MediaProvider


logger = logging.getLogger(__name__)


@runtime_checkable
class DiscoveryAgent(Protocol):
    """The discovery seam: anything that turns a JobSpec into a FetchPlan.

    :class:`SourceDiscoveryAgent` is the default: a fixed loop that asks its
    :class:`~adh.llm.LLMProvider` a handful of questions. The deepagents-driven
    :class:`adh.discovery.deep_agent.DeepAgentDiscoveryAgent` lets the model steer every
    step instead, for roughly 80 model calls a run, and is opt-in.
    """

    def discover(self, spec: JobSpec, work_dir: Path) -> FetchPlan:
        """Produce a ranked, deduped fetch plan for ``spec``."""
        ...


@dataclass(frozen=True)
class DiscoveryConfig:
    """Tunable thresholds for routing + ranking (safe, documented defaults)."""

    max_aspects: int = 6
    # Plan one topic per this many target records (at least two), because a 10-record job is
    # not worth researching six topics. Only for a provider whose topics cover the goal
    # however few there are; cutting the heuristic's goal fragments would drop content.
    records_per_aspect: int | None = None
    queries_per_aspect: int = 4
    max_candidates_per_aspect: int = 8
    max_media_hits_per_query: int = 20  # one page of the smallest media API
    dataset_shape_threshold: float = 0.35  # reuse a dataset only if it plausibly matches
    web_shape_threshold: float = 0.15  # crawl when no dataset, lower bar
    media_shape_threshold: float = 0.15  # stock clips: same low bar as crawling
    # ranking weights
    w_shape: float = 0.5
    w_quality: float = 0.3
    w_yield: float = 0.2
    channel_bonus_datasets: float = 0.15  # reuse-first tie-break
    license_penalty: float = 0.5  # applied when license not in allowed_licenses
    freshness_penalty: float = 0.2


@dataclass(frozen=True)
class _Unjudged:
    """A search hit that passed policy, with the text it will be judged on."""

    candidate: CandidateSource
    sample: str


def _draft(aspect: Aspect) -> AspectDraft:
    """The provider's view of a planned aspect."""
    return AspectDraft(aspect.topic, aspect.rationale, aspect.keywords)


def _aspect_queries(aspects: list[Aspect]) -> Iterator[tuple[Aspect, str]]:
    return ((aspect, query) for aspect in aspects for query in aspect.queries)


@dataclass
class SourceDiscoveryAgent:
    """Runs the discovery loop against injectable ports.

    Defaults are the offline/deterministic implementations so the agent is usable
    and testable with no configuration; production injects model- and network-backed
    providers (:class:`adh.discovery.planner.ModelPlanner`, HF Hub, live web search).
    """

    llm: LLMProvider = field(default_factory=HeuristicLLMProvider)
    search: SearchProvider = field(default_factory=InMemorySearchProvider)
    registry: DatasetRegistry = field(default_factory=InMemoryDatasetRegistry)
    # MEDIA channel port (media provider). None means the host has no media
    # stack — media-modality jobs then degrade to a loud coverage gap, never to
    # a text-about-media crawl.
    media_provider: MediaProvider | None = None
    config: DiscoveryConfig = field(default_factory=DiscoveryConfig)

    # ------------------------------------------------------------------ public
    def discover(self, spec: JobSpec, work_dir: Path) -> FetchPlan:
        """Produce a ranked, deduped fetch plan for ``spec``."""
        job_id = spec.job_id or spec.name
        notes: list[str] = []

        if spec.discovery.mode == DiscoveryMode.FIXED:
            return self._fixed_plan(spec, job_id, notes)

        aspects = self._aspects(spec)
        self._persist_search_plan(spec, work_dir, aspects)
        found, synthesis_aspects = self._research(aspects, spec, notes)

        return FetchPlan(
            job_id=job_id,
            sources=tuple(self._dedupe_and_rank(found)),
            synthesis_aspects=tuple(synthesis_aspects),
            aspects=tuple(aspects),
            notes=notes,
        )

    def rediscover(self, spec: JobSpec, aspect: Aspect, *, existing: FetchPlan) -> FetchPlan:
        """Coverage-gap re-discovery: find more sources for one aspect and merge them.

        Engine B calls this when an aspect reports thin coverage (OUTLINE §1.0).
        Discovery is a loop, not a one-shot.
        """
        job_id = spec.job_id or spec.name
        seen = {s.candidate.locator for s in existing.sources}
        # Ask for queries that were not tried yet; a provider with none left repeats the
        # old ones, which can still surface hits that were cut from the first plan.
        fresh_queries = self._queries(_draft(aspect), spec, tried=aspect.queries)
        retry = replace(aspect, queries=fresh_queries or aspect.queries)
        skipped: list[str] = []
        found, _ = self._research([retry], spec, skipped, exclude=seen)
        fresh = [s for s in found if s.candidate.locator not in seen]
        searched = replace(aspect, queries=tuple(dict.fromkeys((*aspect.queries, *fresh_queries))))
        notes = (
            list(existing.notes)
            + [f"re-discovery for aspect {aspect.aspect_id!r}: +{len(fresh)} candidate(s)"]
            + [n for n in skipped if n not in existing.notes]
        )
        return FetchPlan(
            job_id=job_id,
            sources=tuple(self._dedupe_and_rank([*existing.sources, *fresh])),
            synthesis_aspects=existing.synthesis_aspects,
            aspects=tuple(
                searched if a.aspect_id == aspect.aspect_id else a for a in existing.aspects
            ),
            notes=notes,
        )

    # ------------------------------------------------------------------ aspects
    def _aspects(self, spec: JobSpec) -> list[Aspect]:
        limit = self.config.max_aspects
        records, share = spec.target_size.records, self.config.records_per_aspect
        if records is not None and share is not None:
            limit = min(limit, max(2, -(-records // share)))
        drafts = self.llm.decompose(
            self._goal_text(spec),
            max_aspects=limit,
            modality=spec.modality,
        )
        return [
            Aspect(
                aspect_id=f"a{i}",
                topic=d.topic,
                rationale=d.rationale,
                keywords=d.keywords,
                queries=tuple(
                    dict.fromkeys(q.strip() for q in self._queries(d, spec) if q.strip())
                ),
            )
            for i, d in enumerate(drafts)
        ]

    def _queries(
        self, draft: AspectDraft, spec: JobSpec, *, tried: tuple[str, ...] = ()
    ) -> tuple[str, ...]:
        """The queries planned with the aspect, or fresh ones when it has none left."""
        planned = tuple(q for q in draft.queries if q not in tried)
        return planned or tuple(
            self.llm.queries(
                draft, n=self.config.queries_per_aspect, modality=spec.modality, tried=tried
            )
        )

    @staticmethod
    def _goal_text(spec: JobSpec) -> str:
        return goal_text(spec)

    @staticmethod
    def _target_shape(spec: JobSpec) -> str:
        return target_shape(spec)

    def _persist_search_plan(
        self,
        spec: JobSpec,
        work_dir: Path,
        aspects: list[Aspect],
    ) -> None:
        """Persist the search plan before any search, when running inside an observable job."""
        telemetry = current_telemetry()
        if telemetry is None:
            return

        enabled = set(spec.discovery.channels)
        searchable = enabled & {
            SourceChannel.DATASETS,
            SourceChannel.WEB,
            SourceChannel.MEDIA,
        }
        all_queries = list(dict.fromkeys(query for aspect in aspects for query in aspect.queries))
        queries = {
            channel.value: all_queries if channel in searchable else []
            for channel in (SourceChannel.DATASETS, SourceChannel.WEB, SourceChannel.MEDIA)
        }
        payload = {
            "agent": "heuristic-agent"
            if isinstance(self.llm, HeuristicLLMProvider)
            else type(self.llm).__name__,
            "aspects": [
                {
                    "aspect_id": aspect.aspect_id,
                    "topic": aspect.topic,
                    "queries": list(aspect.queries),
                }
                for aspect in aspects
            ],
            "queries": queries,
            "rationale": "complete plan generated before any provider search",
            "allowed_channels": sorted(channel.value for channel in enabled),
        }
        research_dir = Path(work_dir) / "research"
        research_dir.mkdir(parents=True, exist_ok=True)
        primary_path = research_dir / "search_plan.json"
        path = research_dir / "search_plan_fallback.json" if primary_path.exists() else primary_path
        attributes = {
            "artifact": str(path.relative_to(work_dir)),
            "aspects": len(aspects),
            "queries": len(all_queries),
            "channels": sorted(channel.value for channel in enabled),
        }
        with telemetry.span("planning", "search_plan", attributes=attributes):
            with path.open("w", encoding="utf-8") as stream:
                json.dump(payload, stream, indent=2)

    # ------------------------------------------------------------------ research
    def _research(
        self,
        aspects: list[Aspect],
        spec: JobSpec,
        notes: list[str],
        *,
        exclude: set[str] | None = None,
    ) -> tuple[list[RankedSource], list[Aspect]]:
        """Find sources for ``aspects``; returns them with the aspects left to synthesis.

        Reuse > crawl > synthesize, each gated by a shape-match threshold. One stage runs
        for every open aspect before the next starts, so a query two aspects share is
        searched once and the judge sees one list instead of one candidate at a time.
        """
        exclude = exclude or set()
        channels = spec.discovery.channels
        # Media modalities want real assets. Without a configured provider this reports a
        # loud gap rather than silently crawling text *about* the media (the b6b176e6
        # failure mode).
        if is_media_modality(spec.modality) and SourceChannel.MEDIA in channels:
            return self._media_sources(aspects, spec, notes, exclude), []

        found: list[RankedSource] = []
        open_aspects = list(aspects)
        stages = (
            (SourceChannel.DATASETS, self._dataset_hits, self.config.dataset_shape_threshold),
            (SourceChannel.WEB, self._web_hits, self.config.web_shape_threshold),
        )
        for channel, search, threshold in stages:
            if channel not in channels or not open_aspects:
                continue
            judged = self._judge(search(open_aspects, spec, exclude, notes), open_aspects, spec)
            still_open = []
            for aspect in open_aspects:
                passing = [
                    s
                    for s in judged
                    if s.candidate.aspect_id == aspect.aspect_id
                    and s.evaluation.shape_match >= threshold
                ]
                found.extend(self._rank_and_limit(passing))
                if not passing:
                    still_open.append(aspect)
            open_aspects = still_open

        synthesis: list[Aspect] = []
        for aspect in open_aspects:
            if SourceChannel.SYNTHESIS in channels and self.llm.domain_is_model_known(
                _draft(aspect)
            ):
                synthesis.append(aspect)
                notes.append(f"aspect {aspect.aspect_id!r} routed to synthesis (model-known)")
            else:
                notes.append(f"aspect {aspect.aspect_id!r} found no viable source (coverage gap)")
        return found, synthesis

    def _media_sources(
        self, aspects: list[Aspect], spec: JobSpec, notes: list[str], exclude: set[str]
    ) -> list[RankedSource]:
        found: list[RankedSource] = []
        for aspect in aspects:
            media = (
                self._media_for(aspect, spec, exclude, aspect.queries)
                if self.media_provider is not None
                else []
            )
            passing = [
                s for s in media if s.evaluation.shape_match >= self.config.media_shape_threshold
            ]
            found.extend(self._rank_and_limit(passing))
            if not passing:
                notes.append(
                    f"aspect {aspect.aspect_id!r} routed to MEDIA but produced no sources "
                    "(no media provider configured, or no clips passed evaluation) — coverage gap"
                )
        return found

    def _dataset_hits(
        self, aspects: list[Aspect], spec: JobSpec, exclude: set[str], notes: list[str]
    ) -> list[_Unjudged]:
        out: list[_Unjudged] = []
        for aspect, query in _aspect_queries(aspects):
            for hit in self.registry.search(query, limit=self.config.max_candidates_per_aspect):
                if hit.locator in exclude:
                    continue
                cand = CandidateSource(
                    source_id=f"{aspect.aspect_id}:ds:{hit.dataset_id}",
                    channel=SourceChannel.DATASETS,
                    locator=hit.locator,
                    title=hit.title,
                    aspect_id=aspect.aspect_id,
                    snippet=hit.description,
                    license=hit.license,
                    published=hit.last_modified,
                    discovered_via=query,
                )
                sample = self.registry.sample(hit.dataset_id) or hit.description
                out.append(_Unjudged(cand, sample))
        return out

    def _web_hits(
        self, aspects: list[Aspect], spec: JobSpec, exclude: set[str], notes: list[str]
    ) -> list[_Unjudged]:
        out: list[_Unjudged] = []
        for aspect, query in _aspect_queries(aspects):
            for hit in self.search.search(query, limit=self.config.max_candidates_per_aspect):
                if hit.url in exclude or not self._domain_allowed(hit.url, spec):
                    continue
                junk = is_junk_source(
                    hit.url, title=hit.title, snippet=hit.snippet, spec=spec, aspect=aspect
                )
                if junk:
                    note = f"skip {hit.url}: junk source ({junk.reason})"
                    if note not in notes:  # the same hit recurs across an aspect's queries
                        notes.append(note)
                    continue
                cand = CandidateSource(
                    source_id=f"{aspect.aspect_id}:web:{hit.url}",
                    channel=SourceChannel.WEB,
                    locator=hit.url,
                    title=hit.title,
                    aspect_id=aspect.aspect_id,
                    snippet=hit.snippet,
                    license=hit.license_hint,
                    published=hit.published,
                    discovered_via=query,
                )
                out.append(_Unjudged(cand, hit.snippet))
        return out

    def _media_for(
        self,
        aspect: Aspect,
        spec: JobSpec,
        exclude: set[str],
        queries: tuple[str, ...],
    ) -> list[RankedSource]:
        """One candidate per query that finds usable assets; its locator is the query.

        The channel repeats the search and picks the assets itself, so a query is the unit
        worth ranking and approving. Whether each picture shows the aspect is decided
        later, by the model that captions it; a title cannot tell.
        """
        assert self.media_provider is not None  # guarded by the routing branch
        from adh.channels.media.composite import provider_for

        provider = provider_for(self.media_provider, spec)
        wanted = resolved_media_types(spec.modality, constraints=spec.discovery.constraints)
        out: list[RankedSource] = []
        for query in dict.fromkeys(q.strip() for q in queries if q.strip()):
            source_id = f"{aspect.aspect_id}:media:{'-'.join(query.lower().split())}"
            if query in exclude:
                continue
            hits = provider.search(
                query,
                limit=self.config.max_media_hits_per_query,
                media_types=tuple(sorted(wanted)),
            )
            usable = [hit for hit in hits if license_ok(hit.license, spec)]
            if not usable:
                if hits:
                    found = sorted({normalize_license(hit.license) for hit in hits})
                    logger.warning(
                        "%r finds media, but only under %s; the spec allows %s",
                        query,
                        ", ".join(found),
                        ", ".join(spec.allowed_licenses),
                    )
                continue
            share = len(usable) / len(hits)
            licenses = Counter(normalize_license(hit.license) for hit in usable)
            examples = ", ".join(hit.title for hit in usable[:3] if hit.title)
            cand = CandidateSource(
                source_id=source_id,
                channel=SourceChannel.MEDIA,
                locator=query,
                title=f"{len(usable)} asset(s) for “{query}”",
                aspect_id=aspect.aspect_id,
                snippet=examples,
                license=licenses.most_common(1)[0][0],
                discovered_via=query,
            )
            score = score_candidate(
                shape_match=1.0,
                quality=share,
                est_yield=len(usable),
                channel=SourceChannel.MEDIA,
                license_ok=True,
                freshness_ok=True,
                config=self.config,
            )
            evaluation = SourceEvaluation(
                source_id=source_id,
                shape_match=1.0,
                quality=share,
                license_ok=True,
                freshness_ok=True,
                estimated_yield=len(usable),
                score=round(score, 4),
                notes=f"{len(usable)} of {len(hits)} hits have a usable licence: "
                + ", ".join(f"{name} ×{n}" for name, n in licenses.most_common()),
            )
            out.append(RankedSource(candidate=cand, evaluation=evaluation))
        return out

    # ------------------------------------------------------------------ eval
    def _judge(
        self, hits: list[_Unjudged], aspects: list[Aspect], spec: JobSpec
    ) -> list[RankedSource]:
        """Have the provider judge every hit as one list, then score them here."""
        if not hits:
            return []
        drafts = {a.aspect_id: _draft(a) for a in aspects}
        assessments = self.llm.assess_candidates(
            [
                CandidateText(
                    aspect=drafts[h.candidate.aspect_id],
                    title=h.candidate.title,
                    locator=h.candidate.locator,
                    text=h.sample,
                )
                for h in hits
            ],
            goal=self._goal_text(spec),
            target_shape=self._target_shape(spec),
        )
        return [
            self._ranked(hit.candidate, assessment, spec)
            for hit, assessment in zip(hits, assessments, strict=True)
        ]

    def _evaluate(
        self, cand: CandidateSource, draft: AspectDraft, spec: JobSpec, sample_text: str
    ) -> RankedSource:
        """Judge one media hit from its title and tags."""
        assessment = self.llm.assess_candidate(
            target_shape=self._target_shape(spec),
            keywords=draft.keywords,
            sample_text=sample_text,
        )
        return self._ranked(cand, assessment, spec)

    def _ranked(
        self, cand: CandidateSource, assessment: CandidateAssessment, spec: JobSpec
    ) -> RankedSource:
        """Add the verdicts that stay harness-side: license, freshness, score."""
        lic_ok = license_ok(cand.license, spec)
        fresh_ok = freshness_ok(cand.published, spec)
        score = score_candidate(
            shape_match=assessment.shape_match,
            quality=assessment.quality,
            est_yield=assessment.est_yield,
            channel=cand.channel,
            license_ok=lic_ok,
            freshness_ok=fresh_ok,
            config=self.config,
        )
        evaluation = SourceEvaluation(
            source_id=cand.source_id,
            shape_match=assessment.shape_match,
            quality=assessment.quality,
            license_ok=lic_ok,
            freshness_ok=fresh_ok,
            estimated_yield=assessment.est_yield,
            score=round(score, 4),
            notes=assessment.notes,
        )
        return RankedSource(candidate=cand, evaluation=evaluation)

    # ------------------------------------------------------------------ filters
    def _license_ok(self, license_: str | None, spec: JobSpec) -> bool:
        return license_ok(license_, spec)

    def _freshness_ok(self, published: str | None, spec: JobSpec) -> bool:
        return freshness_ok(published, spec)

    def _domain_allowed(self, url: str, spec: JobSpec) -> bool:
        return domain_allowed(url, spec)

    # ------------------------------------------------------------------ rank
    def _dedupe_and_rank(self, sources: list[RankedSource]) -> list[RankedSource]:
        return dedupe_and_rank(sources)

    def _rank_and_limit(self, sources: list[RankedSource]) -> list[RankedSource]:
        """Keep the best unique candidates within the per-aspect search budget."""
        limit = max(self.config.max_candidates_per_aspect, 0)
        return self._dedupe_and_rank(sources)[:limit]

    # ------------------------------------------------------------------ fixed
    def _fixed_plan(self, spec: JobSpec, job_id: str, notes: list[str]) -> FetchPlan:
        return fixed_plan(spec, job_id, notes)


# ------------------------------------------------------------- shared verdicts
# Deterministic evaluation shared by BOTH discovery agents (heuristic and deep):
# the model may judge shape/quality/yield, but license, freshness, domain policy,
# scoring, and ranking always stay harness-side.
def goal_text(spec: JobSpec) -> str:
    """The plain-English goal: description + motivation (+ seed hints when seeded)."""
    parts = [spec.description, spec.motivation]
    if spec.discovery.mode == DiscoveryMode.SEEDED and spec.discovery.seeds:
        parts.append("Hints: " + ", ".join(spec.discovery.seeds))
    return ". ".join(p for p in parts if p)


def target_shape(spec: JobSpec) -> str:
    return f"{' '.join(spec.task_categories)} {spec.modality} input output"


def license_ok(license_: str | None, spec: JobSpec) -> bool:
    if not license_:
        return False  # missing info is not a declared unknown — stay quarantined
    normalized = normalize_license(license_)
    if normalized == "unknown":
        # Two-layer policy: open-web sources with unknown licenses only enter
        # when the spec explicitly opted in (distribution consent stays separate).
        return bool(spec.discovery.allow_unknown_licenses)
    allowed = {normalize_license(lic).lower() for lic in spec.allowed_licenses}
    return normalized.lower() in allowed


def freshness_ok(published: str | None, spec: JobSpec) -> bool:
    after = spec.discovery.constraints.recency_after
    if not after or not published:
        return True  # unknown date: don't penalize
    return str(published)[:10] >= str(after)[:10]


def domain_allowed(url: str, spec: JobSpec) -> bool:
    host = (urlparse(url).hostname or "").lower()
    c = spec.discovery.constraints
    if any(host == d.lower() or host.endswith("." + d.lower()) for d in c.exclude_domains):
        return False
    if c.include_domains:
        return any(host == d.lower() or host.endswith("." + d.lower()) for d in c.include_domains)
    return True


def score_candidate(
    *,
    shape_match: float,
    quality: float,
    est_yield: int,
    channel: SourceChannel,
    license_ok: bool,
    freshness_ok: bool,
    config: DiscoveryConfig,
) -> float:
    """Aggregate ranking score: weighted assessment + channel bonus - policy penalties."""
    yield_norm = min(est_yield / 50.0, 1.0)
    base = config.w_shape * shape_match + config.w_quality * quality + config.w_yield * yield_norm
    if channel == SourceChannel.DATASETS:
        base += config.channel_bonus_datasets
    if not license_ok:
        base -= config.license_penalty
    if not freshness_ok:
        base -= config.freshness_penalty
    return max(base, 0.0)


def dedupe_and_rank(sources: list[RankedSource]) -> list[RankedSource]:
    """Best evaluation per locator, sorted best-first."""
    best: dict[str, RankedSource] = {}
    for s in sources:
        key = s.candidate.locator
        if key not in best or _rank_key(s) > _rank_key(best[key]):
            best[key] = s
    return sorted(best.values(), key=_rank_key, reverse=True)


def _rank_key(s: RankedSource) -> tuple[float, float, float, int]:
    """Score first; ties (e.g. several clamped to 0.0 by penalties) by assessment."""
    e = s.evaluation
    return (e.score, e.shape_match, e.quality, e.estimated_yield)


def fixed_plan(spec: JobSpec, job_id: str, notes: list[str]) -> FetchPlan:
    """Degenerate mode: the user gave exact sources — just wrap them as a plan."""
    ranked: list[RankedSource] = []
    for i, seed in enumerate(spec.discovery.seeds):
        if seed.startswith("hf://"):
            channel = SourceChannel.DATASETS
        elif seed.startswith(("pexels://", "media://")):
            channel = SourceChannel.MEDIA
        else:
            channel = SourceChannel.WEB
        cand = CandidateSource(
            source_id=f"fixed:{i}",
            channel=channel,
            locator=seed,
            title=seed,
            aspect_id="fixed",
            discovered_via="fixed-seed",
        )
        evaluation = SourceEvaluation(
            source_id=cand.source_id,
            shape_match=1.0,
            quality=1.0,
            license_ok=True,
            freshness_ok=True,
            estimated_yield=0,
            score=1.0,
            notes="user-supplied fixed source",
        )
        ranked.append(RankedSource(candidate=cand, evaluation=evaluation))
    notes.append(f"fixed mode: {len(ranked)} user-supplied source(s)")
    return FetchPlan(job_id=job_id, sources=tuple(ranked), notes=notes)
