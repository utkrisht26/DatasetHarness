"""Live-stack wiring shared by the CLI and the gateway service.

One place answers "what does this machine actually have?" — the optional extras
(Tavily meta-search, HF dataset registry, Crawl4AI web channel), provider keys
from the environment, and the discovery stack. ``adh run`` and ``POST /api/runs``
compose these same helpers, so both entrypoints behave identically: model-planned
discovery over live ports when a discovery model is configured, the deterministic
heuristic when it is turned off, and every LLM call metered into the run's
:class:`UsageTracker`.
"""

from __future__ import annotations

import logging
import sys
from collections.abc import Callable, Collection
from typing import TYPE_CHECKING

from adh.settings import get_settings

if TYPE_CHECKING:
    from adh.contract import JobSpec, SourceChannel

logger = logging.getLogger(__name__)


def channels_for(spec: JobSpec) -> frozenset[SourceChannel]:
    """The channels a job can use, so that nothing is set up, or reported missing, for others."""
    from adh.contract import SourceChannel, is_media_modality

    media = {SourceChannel.MEDIA} if is_media_modality(spec.modality) else set()
    return frozenset(spec.discovery.channels) | media


def live_ports(wanted: Collection[SourceChannel] | None = None) -> tuple:
    """Live search and dataset-registry ports; an in-memory registry stub without its extra,
    or when ``wanted`` leaves out existing datasets."""
    from adh.contract import SourceChannel
    from adh.search import InMemoryDatasetRegistry

    use_registry = wanted is None or SourceChannel.DATASETS in wanted
    return _live_search(), (_live_registry() if use_registry else None) or InMemoryDatasetRegistry()


def _live_search():
    """Web search with whatever this host has.

    A general search engine the user configured is used alone: Tavily (``TAVILY_API_KEY``)
    and/or their own SearXNG (``ADH_SEARXNG_URL``). Without one, web search still works
    with no account, over Wikipedia and Hacker News.
    """
    from adh.search import (
        HackerNewsSearch,
        SearxngSearch,
        WebSearch,
        WikipediaSearch,
    )

    settings = get_settings()
    engines: list = []
    if settings.tavily_api_key_value:
        try:
            from adh.search.tavily_provider import TavilySearchProvider

            engines.append(TavilySearchProvider(api_key=settings.tavily_api_key_value))
        except Exception as exc:  # pragma: no cover - needs the search extra
            logger.warning("Tavily search unavailable (%s); searching without a key", exc)
    if settings.searxng_url:
        engines.append(SearxngSearch(settings.searxng_url))
    engines = engines or [WikipediaSearch(), HackerNewsSearch()]
    return engines[0] if len(engines) == 1 else WebSearch(engines)


def _live_registry():
    """The Hugging Face Hub, or ``None`` when a dataset found there could not be loaded.

    Loading takes the ``datasets`` library. Finding datasets without it is worse than not
    looking: the plan would count a topic as covered and acquisition would fail on it.
    """
    missing = [name for name in ("huggingface_hub", "datasets") if not _find_module(name)]
    if missing:
        logger.warning(
            "existing datasets are not searched: %s not installed", " and ".join(missing)
        )
        return None
    from adh.search.hf_registry import HfDatasetRegistry

    return HfDatasetRegistry()


def _find_module(name: str) -> bool:
    """Importability probe without importing — optional extras stay optional."""
    from importlib.util import find_spec

    try:
        return find_spec(name) is not None
    except (ImportError, ValueError):  # pragma: no cover - defensive
        return False


def _live_media_providers() -> tuple[list, list[str]]:
    """Every media backend this host can serve, in composite priority order.

    Open Images (keyless, no quota, labels checked by people) → Internet Archive (keyless
    video) → Wikimedia Commons (keyless, but turns shared addresses away much of the time) →
    Openverse (keyless, tiny quota) → Pexels (``PEXELS_API_KEY``) → direct-web harvest over
    the live search port → yt-dlp (``webvideo`` extra) → Open Images again, now accepting
    partial matches. Each absence becomes a loud gap entry, never an exception: a partial
    stack beats none.
    """
    providers: list = []
    gaps: list[str] = []
    last_resort: list = []
    try:
        from adh.channels.media.openimages import OpenImagesProvider

        if not _find_module("httpx"):
            raise ImportError("install the media extra (`uv sync --extra media`)")
        providers.append(OpenImagesProvider())
        last_resort.append(OpenImagesProvider(loose=True))
    except Exception as exc:
        gaps.append(f"media/open-images unavailable: {exc}")
    try:
        from adh.channels.media.internet_archive import InternetArchiveProvider

        if not _find_module("httpx"):
            raise ImportError("install the media extra (`uv sync --extra media`)")
        providers.append(InternetArchiveProvider())
    except Exception as exc:
        gaps.append(f"media/internet-archive unavailable: {exc}")
    try:
        from adh.channels.media.commons import CommonsMediaProvider

        if not _find_module("httpx"):
            raise ImportError("install the media extra (`uv sync --extra media`)")
        providers.append(CommonsMediaProvider())
    except Exception as exc:
        gaps.append(f"media/commons unavailable: {exc}")
    try:
        from adh.channels.media.openverse import OpenverseImageProvider

        providers.append(OpenverseImageProvider.from_env())
    except Exception as exc:
        gaps.append(f"media/openverse unavailable: {exc}")
    try:
        from adh.channels.media.pexels import PexelsMediaProvider

        providers.append(PexelsMediaProvider.from_env())
    except Exception as exc:
        gaps.append(f"media/pexels unavailable: {exc}")
    try:
        from adh.channels.media.direct_web import DirectWebMediaProvider
        from adh.net.httpfetch import PoliteFetcher

        providers.append(
            DirectWebMediaProvider(search_provider=_live_search(), fetcher=PoliteFetcher())
        )
    except Exception as exc:
        gaps.append(f"media/direct-web unavailable: {exc}")
    try:
        if not _find_module("yt_dlp"):
            raise ImportError("install the webvideo extra (`uv sync --extra webvideo`)")
        from adh.channels.media.ytdlp import YtDlpMediaProvider

        providers.append(YtDlpMediaProvider())
    except Exception as exc:
        gaps.append(f"media/yt-dlp unavailable: {exc}")
    return [*providers, *last_resort], gaps


def live_media_provider():
    """All media backends as one provider, or ``None`` when there is none."""
    from adh.channels.media import CompositeMediaProvider

    providers, _gaps = _live_media_providers()
    return CompositeMediaProvider(providers) if providers else None


# Followed-page gates for live crawls, calibrated on live run rust-async-50 (pages
# the generator skipped as non-substantive vs pages that produced records, judged
# against the aspect's topic + keywords): BM25 >= 0.35 plus >= 200 tokens kept 11/11
# productive followed pages and dropped 50/60 skipped ones. Seeds are not judged off topic.
LIVE_CONTENT_THRESHOLD = 0.35
LIVE_MIN_CONTENT_TOKENS = 200
LIVE_FETCH_HEADROOM = 3  # pages loaded per page wanted, at most


def _live_web_fetcher():
    from adh.channels.web import Crawl4AIContentFetcher
    from adh.channels.web.internal.service import ServiceConfig

    steering = {
        "config": ServiceConfig(http_first=True, host_interval_s=0.5),
        "min_content_tokens": LIVE_MIN_CONTENT_TOKENS,
        "topic_links_first": True,
        "fetch_headroom": LIVE_FETCH_HEADROOM,
    }
    try:
        import rank_bm25  # noqa: F401 - the BM25 judge's backend (the `web` extra)
    except ImportError:
        print(
            "[adh] rank_bm25 missing: followed pages are not relevance-judged",
            file=sys.stderr,
        )
        return Crawl4AIContentFetcher(**steering)
    from adh.channels.web.internal.relevance import Bm25RelevanceJudge

    return Crawl4AIContentFetcher(
        judge=Bm25RelevanceJudge(), content_threshold=LIVE_CONTENT_THRESHOLD, **steering
    )


def live_channels(wanted: Collection[SourceChannel] | None = None) -> dict:
    """Wire real acquisition channels when their extras are importable; only ``wanted`` ones."""
    from adh.contract import SourceChannel

    channels: dict = {}
    wanted = frozenset(SourceChannel) if wanted is None else frozenset(wanted)
    if SourceChannel.WEB in wanted:
        _wire_web(channels)
    if SourceChannel.DATASETS in wanted:
        _wire_datasets(channels)
    if SourceChannel.MEDIA in wanted:
        _wire_media(channels)
    return channels


def close_channels(channels: dict) -> None:
    """Close what :func:`live_channels` opened (the web channel owns a browser)."""
    for channel in channels.values():
        if callable(close := getattr(channel, "close", None)):
            close()


def _wire_web(channels: dict) -> None:
    from adh.contract import SourceChannel

    try:
        from adh.channels import WebChannel

        channels[SourceChannel.WEB] = WebChannel(fetcher=_live_web_fetcher())
    except Exception as exc:  # pragma: no cover - needs the web extra
        print(f"[adh] web channel unavailable: {exc}", file=sys.stderr)


def _wire_datasets(channels: dict) -> None:
    from adh.contract import SourceChannel

    try:
        from adh.channels import DatasetsChannel, HfDatasetLoader

        channels[SourceChannel.DATASETS] = DatasetsChannel(loader=HfDatasetLoader())
    except Exception as exc:  # pragma: no cover - needs the datasets extra
        print(f"[adh] datasets channel unavailable: {exc}", file=sys.stderr)


def _wire_media(channels: dict) -> None:
    from adh.contract import SourceChannel

    try:
        # Media-agnostic by construction: whatever backends this host has compose
        # into ONE provider behind the MEDIA channel (open-web included).
        from adh.channels.media import CompositeMediaProvider, MediaChannel

        providers, gaps = _live_media_providers()
        for note in gaps:
            print(f"[adh] {note}", file=sys.stderr)
        if providers:
            channels[SourceChannel.MEDIA] = MediaChannel(provider=CompositeMediaProvider(providers))
        else:
            print("[adh] media channel unavailable: no backends installed", file=sys.stderr)
    except Exception as exc:
        # Loud, not fatal: media jobs degrade to a coverage-gap note rather than
        # a text-about-media crawl.
        print(f"[adh] media channel unavailable: {exc}", file=sys.stderr)


# How a planner's judgement is used. A topic per two target records, from two to six: with
# more records to a topic, a small model starts repeating itself. Stop
# searching a topic at four pages the model calls good; and reuse a dataset only on a "good",
# because a "maybe" would stop the search for pages on that topic.
PLANNED_DISCOVERY = {
    "records_per_aspect": 2,
    "enough_sources": 4,
    "dataset_shape_threshold": 0.6,
}


def live_agent_factory(
    discovery_model: str | None, *, channels: Collection[SourceChannel] | None = None
) -> Callable:
    """Discovery over live ports, planned by ``discovery_model``; heuristic without one.

    The model plans and judges in a handful of calls (:class:`ModelPlanner`).
    ``ADH_DISCOVERY_AGENT=deep`` hands the whole search to a deepagents loop instead, with
    the planner as its safety net. Neither falls back to the heuristic: a model that is
    configured but cannot be used is an outage, and is raised as one.

    The returned factory receives the run's :class:`UsageTracker` so every model call is
    metered into that run's metrics (decision 4). ``channels`` are the ones the job uses,
    all of them when it is not known yet.
    """
    from adh.contract import SourceChannel
    from adh.discovery import (
        DeepAgentDiscoveryAgent,
        DiscoveryConfig,
        FallbackDiscoveryAgent,
        ModelPlanner,
        SourceDiscoveryAgent,
    )

    search, registry = live_ports(channels)
    use_media = channels is None or SourceChannel.MEDIA in channels

    def factory(usage):
        media = live_media_provider() if use_media else None
        if discovery_model is None:
            return SourceDiscoveryAgent(search=search, registry=registry, media_provider=media)
        planned = SourceDiscoveryAgent(
            llm=ModelPlanner(discovery_model, usage=usage),
            search=search,
            registry=registry,
            media_provider=media,
            config=DiscoveryConfig(**PLANNED_DISCOVERY),
        )
        if get_settings().discovery_agent != "deep":
            return planned
        return FallbackDiscoveryAgent(
            primary=DeepAgentDiscoveryAgent(
                model=discovery_model, search=search, registry=registry, usage=usage
            ),
            fallback=planned,
            fallback_name="planner",
        )

    return factory
