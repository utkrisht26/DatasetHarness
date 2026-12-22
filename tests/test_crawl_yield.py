"""Few pages, chosen well: link order, page budget, text quota, and the yield report."""

from __future__ import annotations

import copy
from collections import Counter
from dataclasses import replace

import pytest

from adh.channels.web.channel import Crawl4AIContentFetcher, WebChannel
from adh.channels.web.internal.contracts import CrawlRequest, Outlink
from adh.channels.web.internal.policy import assemble_policy
from adh.channels.web.internal.router import CrawlRouter
from adh.channels.web.internal.scoring import TopicLinkScorer
from adh.contract import JobSpec, SourceChannel
from adh.corpus import CorpusChunk
from adh.discovery import (
    ApprovalDecision,
    Aspect,
    CandidateSource,
    FetchPlan,
    RankedSource,
    SourceEvaluation,
)
from adh.orchestration import plan_run, resume_run
from adh.orchestration.run_store import save_plan
from adh.orchestration.state import load_state

from .test_crawl_router import _SyncFakeService

BODY = " ".join(f"word{i}" for i in range(300))


# ------------------------------------------------------------------ link order
def _scores(links: dict[str, str], *keywords: str) -> dict[str, float]:
    scorer = TopicLinkScorer.from_seed("https://docs.rs/book/", keywords)
    outlinks = [Outlink(url, text) for url, text in links.items()]
    return dict(zip(links, scorer.score_page(outlinks), strict=True))


def test_links_that_name_the_topic_come_first():
    scores = _scores(
        {
            "https://docs.rs/rust/install": "Install Rust",
            "https://docs.rs/rust/macros": "Procedural macros in Rust",
            "https://docs.rs/rust/ch-19": "Next chapter",
            "https://blog.dev/rust-macro-hygiene": "Macro hygiene",
            "https://ads.example/buy": "Our sponsor",
        },
        "rust procedural macro",
    )

    ranked = sorted(scores, key=scores.get, reverse=True)
    assert ranked[0] == "https://docs.rs/rust/macros"
    assert ranked[1] == "https://blog.dev/rust-macro-hygiene"
    # "rust" is in every link of the site, so it says little about any of them
    assert scores["https://docs.rs/rust/install"] < scores["https://docs.rs/rust/macros"] / 2
    # an unhelpful label on the same site is a last resort; off the site it is not followed
    assert 0 < scores["https://docs.rs/rust/ch-19"] <= scores["https://docs.rs/rust/install"]
    assert scores["https://ads.example/buy"] == 0


def test_the_menu_does_not_use_up_the_page_budget():
    menu = [f"https://docs.rs/about-{i}" for i in range(20)]
    service = _SyncFakeService(
        {
            "https://docs.rs/": (BODY, [*menu, "https://docs.rs/macro-hygiene"]),
            "https://docs.rs/macro-hygiene": (BODY + " macro hygiene", []),
            **{url: (BODY, []) for url in menu},
        }
    )
    seed = CrawlRequest(url="https://docs.rs/", max_pages=2, keywords=("macro hygiene",))

    pages = CrawlRouter(service, workers=4).run_job(
        seed, max_pages=2, policy=assemble_policy(seed, topic_links_first=True)
    )

    assert [p.url for p in pages] == ["https://docs.rs/", "https://docs.rs/macro-hygiene"]
    assert service.crawled == [p.url for p in pages]  # and nothing was loaded for nothing


def test_a_site_of_thin_pages_is_given_up_on():
    urls = [f"https://docs.rs/tag/{i}" for i in range(50)]
    service = _SyncFakeService(
        {"https://docs.rs/": ("index", urls), **{url: ("tag", []) for url in urls}}
    )
    fetcher = Crawl4AIContentFetcher(min_content_tokens=200, fetch_headroom=3)
    fetcher._router = CrawlRouter(service)

    assert fetcher.fetch_source(CrawlRequest(url="https://docs.rs/", max_pages=2)) == []
    assert len(service.crawled) == 6


# ------------------------------------------------------------------ text quota
def _spec(minimal_spec_dict, records: int | None) -> JobSpec:
    d = copy.deepcopy(minimal_spec_dict)
    d["target_size"] = {"records": records} if records else {"tokens": 100_000}
    return JobSpec.model_validate(d)


def _source(n: int, aspect: str = "a0") -> RankedSource:
    url = f"https://site{n}.dev/{aspect}"
    candidate = CandidateSource(
        source_id=f"{aspect}:web:{url}",
        channel=SourceChannel.WEB,
        locator=url,
        title=url,
        aspect_id=aspect,
        discovered_via="q",
    )
    evaluation = SourceEvaluation(
        source_id=candidate.source_id,
        shape_match=0.8,
        quality=0.8,
        license_ok=True,
        freshness_ok=True,
        estimated_yield=10,
        score=0.8,
    )
    return RankedSource(candidate=candidate, evaluation=evaluation)


class _Agent:
    def __init__(self, plan: FetchPlan) -> None:
        self.plan = plan

    def discover(self, spec, work_dir):
        return self.plan


class _Pages:
    """A web channel whose sources give ``per_page`` passages for every page asked for."""

    name = SourceChannel.WEB

    def __init__(self, per_page: int = 3, broken: tuple[str, ...] = ()) -> None:
        self.per_page = per_page
        self.broken = broken
        self.asked: list[tuple[str, int]] = []

    def fetch(self, source, ctx):
        url = source.candidate.locator
        self.asked.append((url, ctx.max_items_per_source))
        if url in self.broken:
            ctx.page_tally.update(loaded=1, failed=1)
            return []
        ctx.page_tally.update(loaded=ctx.max_items_per_source, kept=ctx.max_items_per_source)
        return [
            CorpusChunk(
                chunk_id=f"{url}/{page}#{i}",
                job_id=ctx.job_id,
                aspect_id=source.candidate.aspect_id,
                source_channel=SourceChannel.WEB,
                content_uri=f"{url}/{page}#{i}",
                source_url=f"{url}/{page}",
                source_license="MIT",
                source_sha256=f"{url}/{page}#{i}",
                fetched_at=ctx.clock(),
                n_tokens=10,
                text_preview=f"{url} {page} {i}",
            )
            for page in range(ctx.max_items_per_source)
            for i in range(self.per_page)
        ]


def _run(spec, work, sources, channel):
    aspects = tuple(
        Aspect(aspect_id=a, topic=a, rationale="", keywords=(a,))
        for a in dict.fromkeys(s.candidate.aspect_id for s in sources)
    )
    plan = FetchPlan(job_id=spec.job_id or spec.name, aspects=aspects, sources=tuple(sources))
    if not (work / "plan.json").exists():
        plan_run(spec, work_dir=work, agent=_Agent(plan))
    else:
        save_plan(work, plan)
    decision = ApprovalDecision(frozenset(s.source_id for s in sources), False)
    return resume_run(work, decision, channels={SourceChannel.WEB: channel})


def test_a_small_dataset_reads_few_pages(minimal_spec_dict, tmp_path):
    # 2 records need about 6 passages: two pages. All of the 60 allowed used to be read.
    channel = _Pages()

    result = _run(_spec(minimal_spec_dict, 2), tmp_path, [_source(n) for n in range(5)], channel)

    assert channel.asked == [("https://site0.dev/a0", 1), ("https://site1.dev/a0", 1)]
    assert result.n_chunks == 6
    assert result.metrics.pages_scraped == 2  # pages, not passages
    assert "3 source(s) not needed: their topics already have enough material" in result.notes
    assert "web pages: 2 loaded, 2 kept (100%)" in result.notes


def test_every_topic_gets_its_share(minimal_spec_dict, tmp_path):
    channel = _Pages()
    sources = [_source(n, a) for a in ("a0", "a1") for n in range(3)]

    result = _run(_spec(minimal_spec_dict, 4), tmp_path, sources, channel)

    assert Counter(c.aspect_id for c in result.chunks) == {"a0": 6, "a1": 6}


def test_later_sources_make_up_for_poor_ones(minimal_spec_dict, tmp_path):
    channel = _Pages(broken=("https://site0.dev/a0", "https://site1.dev/a0"))

    result = _run(_spec(minimal_spec_dict, 4), tmp_path, [_source(n) for n in range(3)], channel)

    assert channel.asked[-1] == ("https://site2.dev/a0", 4)
    assert result.n_chunks == 12


def test_a_token_target_sets_no_quota(minimal_spec_dict, tmp_path):
    channel = _Pages()
    _run(_spec(minimal_spec_dict, None), tmp_path, [_source(n) for n in range(3)], channel)
    assert len(channel.asked) == 3


def test_new_sources_for_a_thin_topic_are_read(minimal_spec_dict, tmp_path):
    # The coverage loop finds more sources for a topic whose passages gave too few records.
    # Having passages already must not keep the new ones from being read.
    spec = _spec(minimal_spec_dict, 2)
    first = [_source(n) for n in range(3)]
    _run(spec, tmp_path, first, _Pages())

    again = _Pages()
    result = _run(spec, tmp_path, [*first, _source(7), _source(8)], again)

    assert "https://site7.dev/a0" in [url for url, _ in again.asked]
    assert result.n_chunks == 12


def test_repeating_a_finished_run_reads_nothing(minimal_spec_dict, tmp_path):
    spec = _spec(minimal_spec_dict, 2)
    sources = [_source(n) for n in range(5)]
    _run(spec, tmp_path, sources, _Pages())

    again = _Pages()
    _run(spec, tmp_path, sources, again)

    assert again.asked == []


def test_a_larger_target_reads_the_sources_left_over(minimal_spec_dict, tmp_path):
    from adh.orchestration.run_store import save_spec

    sources = [_source(n) for n in range(5)]
    _run(_spec(minimal_spec_dict, 2), tmp_path, sources, _Pages())
    save_spec(tmp_path, _spec(minimal_spec_dict, 4))

    more = _Pages()
    result = _run(_spec(minimal_spec_dict, 4), tmp_path, sources, more)

    assert more.asked and result.n_chunks == 12


# ------------------------------------------------------------------ bad sources
def test_one_failing_source_does_not_end_the_run(minimal_spec_dict, tmp_path):
    class _OneRaises(_Pages):
        def fetch(self, source, ctx):
            if "site0" in source.candidate.locator:
                raise RuntimeError("bad certificate")
            return super().fetch(source, ctx)

    sources = [_source(n) for n in range(3)]
    result = _run(_spec(minimal_spec_dict, 2), tmp_path, sources, _OneRaises())

    assert result.exit_reason == "completed" and result.n_chunks == 6
    assert any("site0.dev" in n and "bad certificate" in n for n in result.notes)
    assert not load_state(tmp_path, result.job_id).is_done(sources[0].source_id)


def test_an_outage_is_not_a_finished_run_and_is_retried(minimal_spec_dict, tmp_path):
    # Every source used to be marked done with nothing to show, so a rerun did nothing.
    spec = _spec(minimal_spec_dict, 2)
    sources = [_source(n) for n in range(2)]
    down = _Pages(broken=tuple(s.candidate.locator for s in sources))

    result = _run(spec, tmp_path, sources, down)
    assert result.exit_reason == "sources_unreachable"
    assert "web pages: 2 loaded, 0 kept (0%); 2 failed" in result.notes

    assert _run(spec, tmp_path, sources, _Pages()).n_chunks == 6


# ------------------------------------------------------------------ the channel
def test_a_page_becomes_passages_and_every_outcome_is_counted(minimal_spec_dict, tmp_path):
    from .test_crawl_router import _ctx, _ranked

    pytest.importorskip("crawl4ai")
    part = "Macro hygiene keeps names apart, because every identifier has a context. " * 30
    article = "\n\n".join(["# Macros", *(f"## Part {i}\n\n{part}" for i in range(4))])
    service = _SyncFakeService(
        {
            "https://docs.rs/": ("index", ["https://docs.rs/a", "https://docs.rs/gone"]),
            "https://docs.rs/a": (article, []),
        }
    )
    fetcher = Crawl4AIContentFetcher(min_content_tokens=50)
    fetcher._router = CrawlRouter(service)
    ctx = replace(_ctx(minimal_spec_dict, tmp_path), aspect_terms={"a0": ("macro hygiene",)})

    chunks = WebChannel(fetcher=fetcher).fetch(_ranked("https://docs.rs/", license_="MIT"), ctx)

    assert len(chunks) == 4 and {c.source_url for c in chunks} == {"https://docs.rs/a"}
    assert all(ctx.store.get(c.content_uri).startswith("# Macros") for c in chunks)
    assert ctx.page_tally == {"loaded": 3, "kept": 1, "too short": 1, "failed": 1}
