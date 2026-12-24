"""What finding and reading web sources costs, and what it yields. Needs no model.

    python eval/bench_discovery.py plan  JOB.json --web DIR   # find sources
    python eval/bench_discovery.py crawl JOB.json --web DIR   # read them

Every web reply comes from ``DIR``, after the delay it had when it was recorded, so two
versions of the code see the same web. ``--record`` gets the replies that are missing.
``plan`` runs discovery with the model's replies scripted in the job file and saves the
sources it settles on; ``crawl`` reads those sources and also runs on older versions
(``PYTHONPATH=<old checkout>/src``), which holds discovery constant.

"Useful" is a rule, not a judgement: at least 100 words, in paragraphs that contain one of
the job's marker words. For a chunk only the first 4,000 characters count, because that is
what a record is written from.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import tempfile
import threading
import time
import urllib.robotparser
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit

import httpx

from adh.channels import WebChannel
from adh.channels.web import Crawl4AIContentFetcher
from adh.channels.web.internal import service as crawl_service
from adh.contract import JobSpec, SourceChannel, load_job_spec
from adh.corpus import LocalCorpusStore
from adh.discovery import (
    ApprovalDecision,
    Aspect,
    CandidateSource,
    FetchPlan,
    RankedSource,
    SourceEvaluation,
)
from adh.llm import UsageTracker
from adh.orchestration import plan_run, resume_run
from adh.provenance import approx_token_count

READ_CHARS = 4_000
USER_AGENT = "adh-dataset-harness/0.1 (research tool)"


class RecordedWeb(httpx.BaseTransport):
    """Serves recorded replies; with ``record``, gets and keeps the ones it lacks."""

    def __init__(self, root: Path, *, record: bool = False) -> None:
        self.root = root
        self.record = record
        self.requests: Counter[str] = Counter()
        self.missing: dict[str, None] = {}  # in the order asked for
        self._lock = threading.Lock()
        self._recording = threading.Lock()
        self._robots: dict[str, urllib.robotparser.RobotFileParser] = {}

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        path = self.path(url)
        with self._lock:
            self.requests[url] += 1
        if path.exists():
            kept = json.loads(path.read_text(encoding="utf-8"))
            time.sleep(kept["seconds"])
        elif self.record:
            kept = self._get(request)
            if kept["status"] == 429:  # it said how long to wait, and that is over
                kept = self._get(request)
            if kept["status"] not in (429, 503):  # "later", which says nothing about the page
                self.keep(url, kept)
        else:
            self.missing[url] = None
            kept = {"status": 504, "headers": {}, "body": "not recorded"}
        return httpx.Response(kept["status"], headers=kept["headers"], text=kept["body"])

    def path(self, url: str) -> Path:
        return self.root / "web" / f"{hashlib.sha256(url.encode()).hexdigest()[:24]}.json"

    def keep(self, url: str, reply: dict) -> None:
        self.path(url).parent.mkdir(parents=True, exist_ok=True)
        self.path(url).write_text(json.dumps(reply), encoding="utf-8")

    def _get(self, request: httpx.Request) -> dict:
        """The live reply: one request at a time, a second apart, and only if allowed."""
        agent = request.headers["User-Agent"]
        with self._recording, httpx.Client(headers={"User-Agent": agent}, timeout=30.0) as client:
            started = time.monotonic()
            try:
                if not self._allowed(client, request.url):
                    return {"status": 403, "headers": {}, "body": "robots.txt", "seconds": 0.0}
                started = time.monotonic()
                answer = client.get(request.url)
            except httpx.HTTPError as exc:
                return {"status": 502, "headers": {}, "body": str(exc), "seconds": 0.0}
            seconds = round(time.monotonic() - started, 3)
            wait = answer.headers.get("retry-after", "") if answer.status_code == 429 else "1"
            time.sleep(min(int(wait) if wait.isdigit() else 5, 60))
        names = ("content-type", "location", "retry-after")
        return {
            "url": str(request.url),
            "status": answer.status_code,
            "headers": {k: answer.headers[k] for k in names if k in answer.headers},
            "body": answer.text,
            "seconds": seconds,
        }

    def _allowed(self, client: httpx.Client, url: httpx.URL) -> bool:
        if url.host not in self._robots:
            answer = client.get(url.join("/robots.txt"), follow_redirects=True)
            rules = urllib.robotparser.RobotFileParser()
            rules.parse(answer.text.splitlines() if answer.status_code == 200 else [])
            self._robots[url.host] = rules
        return self._robots[url.host].can_fetch(USER_AGENT, str(url))

    def status(self, url: str) -> int:
        path = self.path(url)
        return json.loads(path.read_text(encoding="utf-8"))["status"] if path.exists() else 504

    def client(self, **kwargs) -> httpx.Client:
        return httpx.Client(transport=self, **kwargs)


def _spec(job: dict) -> JobSpec:
    """The job's spec file, relative to the repository, with its overrides."""
    spec = load_job_spec(Path(__file__).parents[1] / job["spec"]).model_dump(mode="json")
    return JobSpec.model_validate({**spec, **job["overrides"]})


# --------------------------------------------------------------------- finding sources
class ScriptedModel:
    """Plans with the job's scripted reply and calls the pages listed there good."""

    def __init__(self, job: dict) -> None:
        self.job = job
        self.calls: list[str] = []
        self.judged: list[str] = []  # to write the job's list of good pages from

    def invoke(self, messages, **_kwargs):
        prompt = messages[0].content
        reply = self.job["plan"]
        if "topics" not in self.calls:
            self.calls.append("topics")
        else:
            self.calls.append("judging")
            numbered = re.findall(r"^(\d+)\. (.*)$", prompt, flags=re.MULTILINE)
            self.judged += [line for _, line in numbered]
            good = [int(n) for n, line in numbered if any(g in line for g in self.job["good"])]
            reply = {"good": good, "maybe": []}
        text = json.dumps(reply)
        usage = {
            "input_tokens": approx_token_count(prompt),
            "output_tokens": approx_token_count(text),
        }
        return SimpleNamespace(content=text, usage_metadata=usage)


def plan(job: dict, web: RecordedWeb, out: Path) -> None:
    from adh.discovery import DiscoveryConfig, ModelPlanner, SourceDiscoveryAgent
    from adh.net import PoliteFetcher
    from adh.runtime import PLANNED_DISCOVERY
    from adh.search import HackerNewsSearch, InMemoryDatasetRegistry, WebSearch, WikipediaSearch

    spec, usage, model = _spec(job), UsageTracker(), ScriptedModel(job)
    polite = PoliteFetcher(client_factory=web.client)
    agent = SourceDiscoveryAgent(
        llm=ModelPlanner("scripted:model", usage=usage, model=model),
        search=WebSearch([WikipediaSearch(fetcher=polite), HackerNewsSearch(fetcher=polite)]),
        registry=InMemoryDatasetRegistry(),
        config=DiscoveryConfig(**PLANNED_DISCOVERY),
    )
    with tempfile.TemporaryDirectory() as work:
        for attempt in ("first run", "same run again"):
            before = (len(model.calls), usage.total.total_tokens, web.requests.total())
            started = time.monotonic()
            found = plan_run(spec, work_dir=work, agent=agent, usage=usage, resume=True).plan
            print(
                f"{attempt}: {len(model.calls) - before[0]} model calls, "
                f"{usage.total.total_tokens - before[1]} tokens, "
                f"{web.requests.total() - before[2]} search requests, "
                f"{time.monotonic() - started:.1f} s without the model"
            )
    print("notes:", *found.notes, sep="\n  ")
    sources = [
        {
            "aspect_id": s.candidate.aspect_id,
            "url": s.candidate.locator,
            "title": s.candidate.title,
            "license": s.candidate.license,
        }
        for s in found.sources
    ]
    aspects = [{"id": a.aspect_id, "topic": a.topic, "words": a.keywords} for a in found.aspects]
    out.write_text(json.dumps({"aspects": aspects, "sources": sources}, indent=1))
    print("judged:", *model.judged, sep="\n  ")
    print("chosen:", *(f"{s['aspect_id']} {s['url']}" for s in sources), sep="\n  ")


# --------------------------------------------------------------------- reading them
class RecordedBrowser:
    """The crawler of versions that load every page in Chrome: same page, recorded reply."""

    def __init__(self, web: RecordedWeb) -> None:
        self.web = web

    async def start(self) -> None:
        from crawl4ai import AsyncWebCrawler
        from crawl4ai.async_crawler_strategy import AsyncHTTPCrawlerStrategy

        self.crawler = AsyncWebCrawler(crawler_strategy=AsyncHTTPCrawlerStrategy())
        await self.crawler.start()

    async def close(self) -> None:
        await self.crawler.close()

    async def arun(self, url: str, config=None):
        import asyncio

        def load() -> httpx.Response:
            agent = {"User-Agent": USER_AGENT}
            with self.web.client(follow_redirects=True, headers=agent) as client:
                return client.get(url)

        page = await asyncio.to_thread(load)
        if page.status_code >= 400:
            return SimpleNamespace(
                success=False, error_message=f"HTTP {page.status_code}", url=url, status_code=None
            )
        result = await self.crawler.arun(
            url="raw:" + page.text, config=config.clone(base_url=str(page.url))
        )
        result.url = result.redirected_url = str(page.url)
        result.status_code = page.status_code
        return result


def _fetcher(web: RecordedWeb) -> Crawl4AIContentFetcher:
    """The live fetcher as ``runtime`` builds it, over the recorded web."""
    from adh.runtime import _live_web_fetcher

    async def resolver(_host: str) -> list[str]:
        return ["93.184.216.34"]

    kwargs = {"crawler_factory": lambda: RecordedBrowser(web), "host_resolver": resolver}
    fetcher = _live_web_fetcher()
    config = getattr(fetcher, "config", None) or crawl_service.ServiceConfig()
    if getattr(config, "http_first", False):
        from adh.net import PoliteFetcher

        kwargs["fetcher"] = PoliteFetcher(
            client_factory=web.client,
            min_interval_s=config.host_interval_s,
            robots_loader=lambda _host: "User-agent: *",
        )
    from adh.channels.web.internal.router import CrawlRouter

    fetcher._router = CrawlRouter(crawl_service.CrawlService(config, **kwargs))
    return fetcher


def crawl(job: dict, web: RecordedWeb, found: dict) -> dict[str, float]:
    spec = _spec(job)
    approved = FetchPlan(
        job_id=spec.job_id or spec.name,
        aspects=tuple(
            Aspect(a["id"], a["topic"], rationale="", keywords=tuple(a["words"]))
            for a in found["aspects"]
        ),
        sources=tuple(_ranked(s) for s in found["sources"]),
    )
    channel = WebChannel(fetcher=_fetcher(web))
    with tempfile.TemporaryDirectory() as work:
        plan_run(spec, work_dir=work, agent=SimpleNamespace(discover=lambda *_, **__: approved))
        started = time.monotonic()
        result = resume_run(
            work,
            ApprovalDecision(frozenset(s.source_id for s in approved.sources), False),
            channels={SourceChannel.WEB: channel},
        )
        seconds = time.monotonic() - started
        store = LocalCorpusStore(Path(work) / "corpus")
        texts = [(c.source_url, _text(store, Path(work), c)) for c in result.chunks]
    markers = re.compile(job["markers"], re.IGNORECASE)
    loads = Counter(
        url for url in web.requests.elements() if not urlsplit(url).path == "/robots.txt"
    )
    pages = {url: "\n\n".join(t for u, t in texts if u == url) for url, _ in texts}
    useful_pages = sum(_is_useful(text, markers) for text in pages.values())
    read = [text[:READ_CHARS] for _, text in texts]
    useful = {t for t in read if _is_useful(t, markers)}
    print("failed:", *(u for u in loads if web.status(u) >= 400), sep="\n  ")
    print("notes:", *getattr(result, "notes", []), sep="\n  ")
    return {
        "requests": loads.total(),
        "not recorded": len(web.missing),
        "pages kept": len(pages),
        "useful pages": useful_pages,
        "useful pages per request": useful_pages / loads.total(),
        "chunks": len(texts),
        "useful chunks, distinct as read": len(useful),
        "useful chunks per request": len(useful) / loads.total(),
        "corpus characters": sum(len(t) for _, t in texts),
        "seconds": seconds,
    }


def _text(store: LocalCorpusStore, work: Path, chunk) -> str:
    if store.exists(chunk.content_uri):
        return store.get(chunk.content_uri)
    return next(work.rglob(Path(chunk.content_uri).name)).read_text(encoding="utf-8")


def _is_useful(text: str, markers: re.Pattern[str]) -> bool:
    return sum(len(p.split()) for p in re.split(r"\n\s*\n", text) if markers.search(p)) >= 100


def _ranked(source: dict) -> RankedSource:
    candidate = CandidateSource(
        source_id=f"{source['aspect_id']}:web:{source['url']}",
        channel=SourceChannel.WEB,
        locator=source["url"],
        title=source["title"],
        aspect_id=source["aspect_id"],
        license=source["license"],
        discovered_via="recorded",
    )
    evaluation = SourceEvaluation(candidate.source_id, 0.8, 0.8, True, True, 10, 0.8)
    return RankedSource(candidate=candidate, evaluation=evaluation)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("step", choices=("plan", "crawl"))
    parser.add_argument("job", type=Path)
    parser.add_argument("--web", type=Path, required=True)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--runs", type=int, default=1, help="crawls race; report the middle one")
    args = parser.parse_args()
    args.web.mkdir(parents=True, exist_ok=True)
    job = json.loads(args.job.read_text(encoding="utf-8"))
    web = RecordedWeb(args.web, record=args.record)
    sources = args.web / f"{args.job.stem}-sources.json"
    if args.step == "plan":
        return plan(job, web, sources)
    found = json.loads(sources.read_text(encoding="utf-8"))
    runs = [crawl(job, RecordedWeb(args.web, record=args.record), found) for _ in range(args.runs)]
    print(f"\n{'median of ' + str(args.runs):34}{'median':>10}{'lowest':>10}{'highest':>10}")
    for name in runs[0]:
        values = [run[name] for run in runs]
        row = (statistics.median(values), min(values), max(values))
        print(f"{name:34}" + "".join(f"{v:>10,.2f}".replace(".00", "   ") for v in row))


if __name__ == "__main__":
    main()
