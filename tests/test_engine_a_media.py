"""Engine A acquiring media: how much, in what order it is recorded, and topping up."""

from __future__ import annotations

import json

import pytest

from adh.channels.media import (
    CompositeMediaProvider,
    InMemoryMediaProvider,
    MediaChannel,
    MediaHit,
)
from adh.channels.media.composite import provider_for
from adh.contract import JobSpec, SourceChannel
from adh.discovery.approval import ApprovalDecision
from adh.discovery.models import CandidateSource, FetchPlan, RankedSource, SourceEvaluation
from adh.orchestration import plan_run, resume_run


def _png(n: int) -> bytes:
    size = (100 + n).to_bytes(4, "big") + (50).to_bytes(4, "big")
    return b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" + size + b"\x08\x02\x00\x00\x00"


def _images(word: str, n: int, *, start: int) -> list[MediaHit]:
    return [
        MediaHit(
            media_id=f"{word}-{i}",
            page_url=f"https://x.example/{word}/{i}",
            download_url=f"https://x.example/{word}/{i}.png",
            title=word,
            license="CC-BY-2.0",
            attribution="A. Person",
            media_type="image",
            content=_png(start + i),
        )
        for i in range(n)
    ]


def _spec(records: int | None = 2, **over) -> JobSpec:
    return JobSpec(
        **{
            "name": "pets",
            "description": "pictures of pets",
            "motivation": "captioning",
            "intended_uses": ["fine-tuning"],
            "verifiability_tier": 3,
            "task_categories": ["image-captioning"],
            "languages": ["en"],
            "modality": "image",
            "target_size": {"records": records} if records else {"tokens": 1000},
            "record_schema_ref": "./schemas/image_caption_record.schema.json",
            "allowed_licenses": ["CC-BY-2.0"],
            "output_license": "CC-BY-4.0",
            "generator_models": [],
            "judge_config": {"models": ["a:a", "b:b"], "min_score": 3.5},
            "splits": {"train": 1.0},
            "discovery": {"channels": ["media"]},
            "delivery_layout": "hf",
            **over,
        }
    )


class _Plan:
    """A discovery agent that already knows its queries."""

    def __init__(self, *queries: str):
        self.queries = queries

    def discover(self, spec, work_dir):
        def source(query):
            candidate = CandidateSource(
                source_id=f"a0:media:{query}",
                channel=SourceChannel.MEDIA,
                locator=query,
                title=query,
                aspect_id="a0",
            )
            return RankedSource(
                candidate, SourceEvaluation(candidate.source_id, 1, 1, True, True, 1, 1)
            )

        return FetchPlan(job_id=spec.name, sources=tuple(source(q) for q in self.queries))


def _acquire(tmp_path, hits, *queries, spec=None, **kwargs):
    if not (tmp_path / "plan.json").exists():
        plan_run(spec or _spec(), work_dir=tmp_path, agent=_Plan(*queries))
    everything = ApprovalDecision(frozenset(f"a0:media:{q}" for q in queries))
    provider = InMemoryMediaProvider(hits=hits, supported_media_types=frozenset({"image"}))
    channel = kwargs.pop("channel", None) or MediaChannel(provider=provider)
    return resume_run(tmp_path, everything, channels={SourceChannel.MEDIA: channel}, **kwargs)


def _titles(result) -> list[str]:
    return [c.source_url.split("/")[-2] for c in result.chunks]


def test_a_small_dataset_downloads_a_small_number_of_assets(tmp_path):
    hits = _images("cat", 40, start=0) + _images("dog", 40, start=100)

    result = _acquire(tmp_path, hits, "cat", "dog")

    assert _titles(result) == ["cat"] * 3 + ["dog"] * 3  # 2 records x 3, over 2 queries


def test_later_queries_make_up_for_a_poor_one(tmp_path):
    hits = _images("cat", 1, start=0) + _images("dog", 40, start=100)

    result = _acquire(tmp_path, hits, "cat", "dog")

    assert _titles(result) == ["cat"] + ["dog"] * 5


def test_a_token_target_still_acquires(tmp_path):
    result = _acquire(tmp_path, _images("cat", 60, start=0), "cat", spec=_spec(None))

    assert result.n_chunks == 50


def test_topping_up_adds_new_assets_only(tmp_path):
    hits = _images("cat", 40, start=0) + _images("dog", 40, start=100)
    first = _acquire(tmp_path, hits, "cat", "dog")

    more = _acquire(tmp_path, hits, "cat", "dog", media_extra=4)

    ids = [c.chunk_id for c in more.chunks]
    assert ids[: first.n_chunks] == [c.chunk_id for c in first.chunks]
    assert len(ids) == first.n_chunks + 4 == len(set(ids))


def test_a_kill_keeps_every_finished_source(tmp_path):
    hits = _images("cat", 40, start=0) + _images("dog", 40, start=100)
    provider = InMemoryMediaProvider(hits=hits, supported_media_types=frozenset({"image"}))

    class Killed(MediaChannel):
        def fetch(self, source, ctx):
            if source.candidate.locator == "dog":
                raise KeyboardInterrupt
            return super().fetch(source, ctx)

    with pytest.raises(KeyboardInterrupt):
        _acquire(tmp_path, hits, "cat", "dog", channel=Killed(provider=provider))

    resumed = _acquire(tmp_path, hits, "cat", "dog")

    assert _titles(resumed) == ["cat"] * 3 + ["dog"] * 3
    rows = (tmp_path / "manifest.jsonl").read_text().splitlines()
    assert len([r for r in rows if json.loads(r).get("source_channel") == "media"]) == 6


def test_backends_without_licences_are_not_searched_for_a_spec_that_refuses_them():
    class OpenWeb(InMemoryMediaProvider):
        states_licenses = False

        def search(self, query, **kwargs):
            raise AssertionError("crawled the web for assets the spec cannot use")

    kinds = frozenset({"image"})
    stated = InMemoryMediaProvider(hits=_images("cat", 1, start=0), supported_media_types=kinds)
    composite = CompositeMediaProvider([stated, OpenWeb(supported_media_types=kinds)])

    assert len(provider_for(composite, _spec()).search("cat", limit=5)) == 1
    opted_in = _spec(discovery={"channels": ["media"], "allow_unknown_licenses": True})
    assert provider_for(composite, opted_in).providers == composite.providers
