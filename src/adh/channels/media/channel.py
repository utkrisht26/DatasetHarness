"""The MEDIA channel — acquire licensed media assets into content-addressed staging.

Unlike the text channels, assets never enter the corpus store: each hit streams
through :class:`MediaStagingStore` (budgeted, atomic, sha256-addressed) and the
:class:`CorpusChunk` points at the staged file with its metadata in a sidecar.
Gates enforced here per spec: asset-type match, the spec's allowed licenses (with the
two-layer ``allow_unknown_licenses`` opt-in), temporal bounds on temporal types
only, orientation, and the storage budget; saturation stays with the governor.

``max_items_per_source`` counts assets **new to the run**. Hits the run already has are
passed over without a download, so topping up a job with the same query digs deeper into
the results instead of returning the same pictures.

What a source says about size, length and format is a hint for filtering before the
download. Once the file is on disk they are read from it, and the filters apply again.
"""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass, replace
from urllib.parse import urlsplit

from adh.channels.base import FetchContext, make_chunk_id
from adh.contract import DiscoveryConstraints, SourceChannel, resolved_media_types
from adh.contract.licenses import normalize_license
from adh.corpus.models import CorpusChunk
from adh.corpus.store import PREVIEW_CHARS
from adh.discovery.agent import license_ok
from adh.discovery.models import RankedSource
from adh.llm import Outage, classify_outage
from adh.media.probe import MediaProbeError, MediaProbeResult, probe_media
from adh.net import SourceExhaustedError
from adh.provenance import approx_token_count

from .composite import provider_for
from .provider import MediaHit, MediaProvider
from .staging import MediaStagingStore, StagedClip, StorageBudgetExceeded

logger = logging.getLogger(__name__)

# fixed-plan seeds name the source scheme explicitly; auto discovery sets
# locator = search query directly.
_LOCATOR_PREFIXES = ("pexels://", "media://")

# Staged file extension + declared format per hit media type. Video is mp4 unless its
# link, or the file once it is here, says WebM.
_EXT_FOR_TYPE: dict[str, str] = {
    "video": "mp4",
    "gif": "gif",
    "jpeg": "jpg",
    "png": "png",
    "webp": "webp",
}

# Rendition URL suffixes trusted for coarse "image" hits whose media_type does
# not name the container; anything else (extensionless CDN links) lands on jpg.
_IMAGE_URL_EXTS = frozenset({"jpg", "jpeg", "png", "webp"})


# Hits asked for per asset wanted: licences, orientation and dead links use some up.
_SEARCH_MARGIN = 3
_MAX_SEARCH = 1000


def _ext_for(hit: MediaHit) -> str:
    """Staged extension + declared format for one hit."""
    path = urlsplit(hit.download_url.strip()).path.rsplit("/", 1)[-1]
    if hit.media_type == "video":
        return "webm" if path.lower().endswith(".webm") else "mp4"
    if hit.media_type != "image":
        return _EXT_FOR_TYPE.get(hit.media_type, "bin")
    if "." in path and path.rsplit(".", 1)[1].lower() in _IMAGE_URL_EXTS:
        return path.rsplit(".", 1)[1].lower()
    return "jpg"


def _is_temporal(hit: MediaHit) -> bool:
    """Duration-style bounds are meaningful only for temporal media."""
    return hit.media_type == "video" or (hit.duration_s or 0.0) > 0


@dataclass
class MediaChannel:
    """Turn one ranked MEDIA source into staged assets + provenance chunks."""

    provider: MediaProvider
    name: SourceChannel = SourceChannel.MEDIA

    def fetch(self, source: RankedSource, ctx: FetchContext) -> list[CorpusChunk]:
        if ctx.staging_root is None:
            logger.warning(
                "media channel skipped %s: no staging_root in FetchContext",
                source.source_id,
            )
            return []

        query = _query_of(source.candidate.locator)
        aspect_id = source.candidate.aspect_id
        constraints = ctx.spec.discovery.constraints
        wanted = resolved_media_types(ctx.spec.modality, constraints=constraints)
        staging = MediaStagingStore(
            ctx.staging_root, max_bytes=ctx.spec.limits.max_storage_mb * 1024 * 1024
        )
        refused: Counter[str] = Counter()
        unreachable: Exception | None = None

        chunks: list[CorpusChunk] = []
        seen_shas: set[str] = set(ctx.acquired)
        on_disk = staging.staged_by_media_id(ctx.job_id)
        depth = min(ctx.max_items_per_source * _SEARCH_MARGIN + len(ctx.acquired), _MAX_SEARCH)
        provider = provider_for(self.provider, ctx.spec)
        for hit in provider.search(query, limit=depth, media_types=tuple(sorted(wanted))):
            if len(chunks) >= ctx.max_items_per_source:
                break
            if ctx.governor.should_stop(aspect_id):  # flush the frontier mid-source
                logger.info("aspect %r saturated; flushing media frontier", aspect_id)
                break
            if wanted and hit.media_type not in wanted:
                logger.warning(
                    "skipping %s %s: media_type %r not wanted for modality %r (wanted %s)",
                    hit.media_type,
                    hit.media_id,
                    hit.media_type,
                    ctx.spec.modality,
                    sorted(wanted),
                )
                continue
            if not _passes_filters(hit, constraints):
                continue
            if not license_ok(hit.license, ctx.spec):
                refused[normalize_license(hit.license)] += 1
                continue

            clip = on_disk.get(hit.media_id)
            if clip is not None and clip.sha256 in seen_shas:
                continue  # already in this run

            ext = _ext_for(hit)
            meta = {
                "media_id": hit.media_id,
                "title": hit.title,
                "tags": list(hit.tags),
                "license": normalize_license(hit.license),
                "url": hit.page_url,
                "attribution": hit.attribution,
                "media_type": hit.media_type,
                **_measured_meta(hit, ext),
            }
            # download sits inside the guard too: streaming providers raise
            # during acquisition (hotlink 403s), not only during staging.
            try:
                if clip is None:
                    data = hit.content if hit.content is not None else provider.download(hit)
                    clip = staging.stage(ctx.job_id, data, ext=ext)
            except StorageBudgetExceeded as exc:
                logger.warning("media storage budget reached for job %s: %s", ctx.job_id, exc)
                ctx.limits_hit.add("max_storage_mb")
                break
            except Exception as exc:  # noqa: BLE001 - one dead asset ≠ dead acquisition
                # Hotlink 403s, DRM refusals, expired rendition links: loud skip.
                logger.warning("skipping media %s: acquisition failed (%s)", hit.media_id, exc)
                if classify_outage(exc) is Outage.TRANSIENT:
                    unreachable = exc
                continue

            if clip.sha256 in seen_shas:  # identical bytes re-surfaced: keep one chunk
                continue
            seen_shas.add(clip.sha256)
            staging.write_meta(clip, meta)  # not before: the file may be another hit's

            measured = _measure(clip)
            if measured is not None:
                hit = replace(
                    hit,
                    width=measured.width or 0,
                    height=measured.height or 0,
                    duration_s=measured.duration_s or 0.0,
                )
                is_video = measured.media_type == "video"
                ext = measured.container if is_video else _EXT_FOR_TYPE[measured.media_type]
                staging.write_meta(clip, meta | _measured_meta(hit, ext))
                if not _passes_filters(hit, constraints):
                    continue

            preview = _preview(hit)
            chunks.append(
                CorpusChunk(
                    chunk_id=make_chunk_id(ctx.job_id, aspect_id, clip.sha256),
                    job_id=ctx.job_id,
                    aspect_id=aspect_id,
                    source_channel=self.name,
                    source_url=hit.page_url or None,
                    source_license=hit.license,
                    source_sha256=clip.sha256,
                    content_uri=str(clip.path),
                    text_preview=preview,
                    n_tokens=approx_token_count(preview),
                    fetched_at=ctx.clock(),
                    discovered_via=source.candidate.discovered_via,
                    media_format=ext,
                    duration_s=hit.duration_s if _is_temporal(hit) else None,
                    width=hit.width or None,
                    height=hit.height or None,
                    n_bytes=clip.bytes,
                )
            )
            # Every asset is new by construction. Its title says nothing about that: untitled
            # or same-titled photos would look "saturated" after three.
            ctx.governor.observe(aspect_id, clip.sha256)
        if refused:
            logger.warning(
                "%r: passed over %s; the spec allows %s%s",
                query,
                ", ".join(f"{n} under licence {name}" for name, n in refused.most_common()),
                ", ".join(ctx.spec.allowed_licenses),
                "" if "unknown" not in refused else " (allow_unknown_licenses is off)",
            )
        if unreachable is not None and not chunks and not ctx.acquired:
            # One dead link is skipped, but this looks like the network: ask again later
            # instead of recording that the source has nothing.
            raise SourceExhaustedError(f"no file could be downloaded: {unreachable}")
        return chunks


def _measure(clip: StagedClip) -> MediaProbeResult | None:
    try:
        return probe_media(clip.path)
    except (MediaProbeError, OSError) as exc:
        # Not dropped here: the record schema's media probe is the judge of that, and it
        # leaves a counted, explained rejection.
        logger.warning("cannot read %s as media: %s", clip.path.name, exc)
        return None


def _measured_meta(hit: MediaHit, ext: str) -> dict:
    return {
        "duration_s": hit.duration_s if _is_temporal(hit) else None,
        "width": hit.width or None,
        "height": hit.height or None,
        "format": ext,
    }


def _query_of(locator: str) -> str:
    for prefix in _LOCATOR_PREFIXES:
        if locator.startswith(prefix):
            return locator[len(prefix) :].strip()
    return locator.strip()


def _preview(hit: MediaHit) -> str:
    parts = [part for part in (hit.title, ", ".join(hit.tags)) if part]
    return ", ".join(parts)[:PREVIEW_CHARS]


def _passes_filters(hit: MediaHit, c: DiscoveryConstraints) -> bool:
    if _is_temporal(hit):
        if c.media_min_duration_s is not None and hit.duration_s < c.media_min_duration_s:
            return False
        if c.media_max_duration_s is not None and hit.duration_s > c.media_max_duration_s:
            return False
    if c.media_orientation and hit.width and hit.height:
        if _orientation(hit.width, hit.height) != c.media_orientation:
            return False
    return True


def _orientation(width: int, height: int) -> str:
    if width == height:
        return "square"
    return "landscape" if width > height else "portrait"
