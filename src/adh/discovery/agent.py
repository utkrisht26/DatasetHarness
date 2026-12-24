"""The Source Discovery Agent — the intelligent core (OUTLINE §1.0).

Given only a goal + record shape (NO sources), answer "where does this data live?"
as a research loop over the search and registry ports:

    1. Decompose the goal into aspects.
    2. Generate and persist the complete, channel-scoped search plan.
    3. Route each aspect and execute the planned queries: datasets > web > synthesis.
       Searches run side by side; what is repeated, junk, or under a licence the job does
       not allow is dropped before anyone judges it; a topic with enough good sources is
       not searched again.
    4. Evaluate each candidate against the spec (shape / quality / license / freshness / yield).
    5. Rank + dedupe -> a FetchPlan, with the yield of every search in its notes.

Modes: ``auto`` (goal only), ``seeded`` (expand from hints), ``fixed`` (exact sources).
The approval gate and coverage-gap re-discovery live in sibling modules.
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from itertools import chain, count, zip_longest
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
from adh.net import SourceExhaustedError
from adh.search import (
    DatasetHit,
    DatasetRegistry,
    InMemoryDatasetRegistry,
    InMemorySearchProvider,
    JsonCache,
    SearchProvider,
    WebSearch,
    search_for_job,
    site_license,
    url_key,
)
from adh.telemetry import current_telemetry

from .models import Aspect, CandidateSource, FetchPlan, RankedSource, SourceEvaluation

if TYPE_CHECKING:
    from adh.channels.media import MediaProvider


logger = logging.getLogger(__name__)

# Search answers and planner replies of a run, inside its work dir.
RESEARCH_CACHE = Path("research") / "cache"
_SEARCHES_AT_ONCE = 4
_GOOD_SHAPE = 0.7  # a source this well matched counts towards "enough"
_MIN_CARD_CHARS = 80  # a dataset listing shorter than this does not describe the dataset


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
    # Ask a topic's queries one at a time and stop at this many good sources. Only for a
    # provider whose verdicts can be trusted that far; None asks every query first.
    enough_sources: int | None = None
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


@runtime_checkable
class _KeepsReplies(Protocol):
    """A provider that can keep its model's replies on disk."""

    cache: JsonCache | None


@dataclass
class _WebStage:
    """One pass of web searching: what was seen so far, and what came of it."""

    search: WebSearch
    exclude: set[str]
    seen: set[str] = field(default_factory=set)
    asked: int = 0
    judged: int = 0
    skipped: Counter[str] = field(default_factory=Counter)

    def __post_init__(self) -> None:
        self.exclude = {url_key(url) for url in self.exclude}

    def report(self, *, worth_reading: int) -> list[str]:
        """The yield in plain words, and any engine that did not answer."""
        notes = [f"{name} search failed: {why}" for name, why in self.search.problems.items()]
        if not self.search.engines:
            return [
                "no web search engine fits this job's language and licences; set "
                "TAVILY_API_KEY, or ADH_SEARXNG_URL for your own SearXNG"
            ]
        found = self.judged + sum(self.skipped.values())
        skipped = ", ".join(f"{n} {why}" for why, n in self.skipped.most_common())
        return [
            *notes,
            f"web search: {self.asked} queries found {found} pages; "
            + (f"skipped {skipped}; " if skipped else "")
            + f"judged {self.judged}, {worth_reading} worth reading",
        ]


def _dataset_queries(aspect: Aspect) -> tuple[str, ...]:
    return (aspect.name,) if aspect.name else aspect.queries


def _n_good(sources: list[RankedSource]) -> int:
    return sum(s.evaluation.shape_match >= _GOOD_SHAPE for s in sources)


def _is_ruled_out(license_: str, spec: JobSpec) -> bool:
    """A licence that is known, and that the job does not allow. Unknown is not "no"."""
    return normalize_license(license_) != "unknown" and not license_ok(license_, spec)


def _draft(aspect: Aspect) -> AspectDraft:
    """The provider's view of a planned aspect."""
    return AspectDraft(aspect.topic, aspect.rationale, aspect.keywords)


Ask = tuple[Aspect, str]  # one query, asked for one topic


def _ask_all(
    search: Callable[[str], list], asks: Sequence[Ask]
) -> list[tuple[Aspect, str, object]]:
    """``(topic, query, hit)`` for every hit: each query's best first, topics together.

    A query two topics share is searched once.
    """
    queries = list(dict.fromkeys(query for _, query in asks))
    with ThreadPoolExecutor(_SEARCHES_AT_ONCE) as pool:
        answers = dict(zip(queries, pool.map(search, queries), strict=True))
    by_rank = zip_longest(*([(a, q, hit) for hit in answers[q]] for a, q in asks))
    hits = [found for found in chain.from_iterable(by_rank) if found is not None]
    order = {aspect.aspect_id: n for n, (aspect, _) in reversed(list(enumerate(asks)))}
    return sorted(hits, key=lambda found: order[found[0].aspect_id])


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
    _cache: JsonCache | None = field(default=None, init=False, repr=False)

    # ------------------------------------------------------------------ public
    def discover(self, spec: JobSpec, work_dir: Path) -> FetchPlan:
        """Produce a ranked, deduped fetch plan for ``spec``."""
        job_id = spec.job_id or spec.name
        notes: list[str] = []

        if spec.discovery.mode == DiscoveryMode.FIXED:
            return self._fixed_plan(spec, job_id, notes)

        self._cache = JsonCache(Path(work_dir) / RESEARCH_CACHE)
        if isinstance(self.llm, _KeepsReplies) and self.llm.cache is None:
            self.llm.cache = self._cache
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
                name=d.name,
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
        names = list(dict.fromkeys(chain.from_iterable(_dataset_queries(a) for a in aspects)))
        queries = {
            channel.value: (names if channel is SourceChannel.DATASETS else all_queries)
            if channel in searchable
            else []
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
        if SourceChannel.DATASETS in channels:
            sources, open_aspects = self._stage(
                open_aspects,
                spec,
                queries=_dataset_queries,
                find=lambda asks: self._dataset_hits(asks, spec, exclude, notes),
                threshold=self.config.dataset_shape_threshold,
            )
            found.extend(sources)
        if SourceChannel.WEB in channels and open_aspects:
            web = _WebStage(search_for_job(self.search, spec, cache=self._cache), exclude)
            sources, open_aspects = self._stage(
                open_aspects,
                spec,
                queries=lambda aspect: aspect.queries,
                find=lambda asks: self._web_hits(asks, spec, web, notes),
                threshold=self.config.web_shape_threshold,
            )
            found.extend(sources)
            notes.extend(web.report(worth_reading=len(sources)))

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
        busy: SourceExhaustedError | None = None
        for aspect in aspects:
            try:
                media = (
                    self._media_for(aspect, spec, exclude, aspect.queries)
                    if self.media_provider is not None
                    else []
                )
            except SourceExhaustedError as exc:
                busy = exc
                notes.append(f"aspect {aspect.aspect_id!r}: nothing found while busy: {exc}")
                continue
            passing = [
                s for s in media if s.evaluation.shape_match >= self.config.media_shape_threshold
            ]
            found.extend(self._rank_and_limit(passing))
            if not passing:
                notes.append(
                    f"aspect {aspect.aspect_id!r} routed to MEDIA but produced no sources "
                    "(no media provider configured, or no clips passed evaluation) — coverage gap"
                )
        if busy and not found:
            raise busy  # nothing to go on, and nothing learned about the topics either
        return found

    def _stage(
        self,
        aspects: list[Aspect],
        spec: JobSpec,
        *,
        queries: Callable[[Aspect], tuple[str, ...]],
        find: Callable[[list[Ask]], list[_Unjudged]],
        threshold: float,
    ) -> tuple[list[RankedSource], list[Aspect]]:
        """Search and judge until every topic has enough sources or no queries are left.

        Returns the sources and the topics that got none.
        """
        passing: dict[str, list[RankedSource]] = {a.aspect_id: [] for a in aspects}
        for asks in self._rounds(aspects, queries, passing):
            for source in self._judge(find(asks), aspects, spec):
                if source.evaluation.shape_match >= threshold:
                    passing[source.candidate.aspect_id].append(source)
        return (
            [s for a in aspects for s in self._rank_and_limit(passing[a.aspect_id])],
            [a for a in aspects if not passing[a.aspect_id]],
        )

    def _rounds(
        self,
        aspects: list[Aspect],
        queries: Callable[[Aspect], tuple[str, ...]],
        passing: dict[str, list[RankedSource]],
    ) -> Iterator[list[Ask]]:
        """What to search next. ``passing`` fills up between rounds."""
        enough = self.config.enough_sources
        if enough is None:
            yield [(aspect, query) for aspect in aspects for query in queries(aspect)]
            return
        for turn in count():
            if all(turn >= len(queries(aspect)) for aspect in aspects):
                return
            yield [
                (aspect, queries(aspect)[turn])
                for aspect in aspects
                if turn < len(queries(aspect)) and _n_good(passing[aspect.aspect_id]) < enough
            ]

    def _dataset_hits(
        self, asks: list[Ask], spec: JobSpec, exclude: set[str], notes: list[str]
    ) -> list[_Unjudged]:
        def search(query: str) -> list[DatasetHit]:
            try:
                return self.registry.search(query, limit=self.config.max_candidates_per_aspect)
            except Exception as exc:  # noqa: BLE001 - the web can still answer
                logger.warning("dataset search failed for %r: %s", query, exc)
                notes.append(f"dataset search failed for {query!r}: {exc}")
                return []

        out: dict[tuple[str, str], _Unjudged] = {}
        for aspect, query, hit in _ask_all(search, asks):
            if hit.locator in exclude or (aspect.aspect_id, hit.locator) in out:
                continue
            if hit.license and _is_ruled_out(hit.license, spec):
                note = f"skip {hit.locator}: the job refuses {normalize_license(hit.license)}"
                if note not in notes:
                    notes.append(note)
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
            text = hit.description
            if len(text) < _MIN_CARD_CHARS:  # reading the card takes a download per dataset
                text = self.registry.sample(hit.dataset_id) or text
            out[aspect.aspect_id, hit.locator] = _Unjudged(cand, text)
        return list(out.values())

    def _web_hits(
        self, asks: list[Ask], spec: JobSpec, web: _WebStage, notes: list[str]
    ) -> list[_Unjudged]:
        """Search results still worth judging: new, allowed, and not junk."""
        out: list[_Unjudged] = []
        web.asked += len({query for _, query in asks})
        found = _ask_all(
            lambda q: web.search.search(q, limit=self.config.max_candidates_per_aspect), asks
        )
        for aspect, query, hit in found:
            page = url_key(hit.url)
            # With enough_sources set a page belongs to the first topic that finds it, so
            # that the next topic goes on looking for one of its own.
            key = page if self.config.enough_sources is not None else f"{aspect.aspect_id} {page}"
            if key in web.seen or page in web.exclude:
                web.skipped["repeats"] += 1
                continue
            web.seen.add(key)
            if not self._domain_allowed(hit.url, spec):
                web.skipped["on excluded domains"] += 1
                continue
            junk = is_junk_source(
                hit.url, title=hit.title, snippet=hit.snippet, spec=spec, aspect=aspect
            )
            if junk:
                web.skipped["junk"] += 1
                note = f"skip {hit.url}: junk source ({junk.reason})"
                if note not in notes:
                    notes.append(note)
                continue
            license_ = hit.license_hint or site_license(hit.url)
            if license_ and _is_ruled_out(license_, spec):
                web.skipped[f"under {normalize_license(license_)}, which the job refuses"] += 1
                continue
            cand = CandidateSource(
                source_id=f"{aspect.aspect_id}:web:{hit.url}",
                channel=SourceChannel.WEB,
                locator=hit.url,
                title=hit.title,
                aspect_id=aspect.aspect_id,
                snippet=hit.snippet,
                license=license_,
                published=hit.published,
                discovered_via=query,
            )
            out.append(_Unjudged(cand, hit.snippet))
        web.judged += len(out)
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
        busy: SourceExhaustedError | None = None
        for query in dict.fromkeys(q.strip() for q in queries if q.strip()):
            source_id = f"{aspect.aspect_id}:media:{'-'.join(query.lower().split())}"
            if query in exclude:
                continue
            try:
                hits = provider.search(
                    query,
                    limit=self.config.max_media_hits_per_query,
                    media_types=tuple(sorted(wanted)),
                )
            except SourceExhaustedError as exc:
                # One source is out and the others have nothing on this. They may on the next
                # query, and a source that is out is not asked again.
                logger.info("%r: nothing found, and a source is busy: %s", query, exc)
                busy = exc
                continue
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
        if busy and not out:
            raise busy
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
