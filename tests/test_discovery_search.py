"""How discovery spends its searches: rounds, repeats, licences, outages, restarts.

A scripted planner stands in for the model; the search engines count what they are asked.
"""

from __future__ import annotations

import threading

from adh.contract import SourceChannel
from adh.discovery import DiscoveryConfig, SourceDiscoveryAgent
from adh.orchestration.engine_a import plan_run
from adh.search import DatasetHit, InMemoryDatasetRegistry, SearchHit, WebSearch

from .test_planner import _aspect, _planner, _spec

ENOUGH = DiscoveryConfig(enough_sources=2)
NOTHING = {"good": [], "maybe": []}


class _Engine:
    """Answers from a table; every other query finds nothing."""

    name = "stub"

    def __init__(self, table: dict[str, list[SearchHit]] | None = None, error=None):
        self.table, self.error, self.asked = table or {}, error, []

    def search(self, query, *, limit=10):
        self.asked.append(query)
        if self.error:
            raise self.error
        return self.table.get(query, [])[:limit]


def _hits(*urls: str, **over) -> list[SearchHit]:
    return [SearchHit(url=u, title=f"about {u}", snippet="macros", **over) for u in urls]


def _discover(spec_dict, tmp_path, planner, engine, **spec_over):
    spec = _spec(spec_dict, discovery={"channels": ["web"]}, **spec_over)
    agent = SourceDiscoveryAgent(llm=planner, search=WebSearch([engine]), config=ENOUGH)
    return agent.discover(spec, tmp_path)


def test_a_topic_with_enough_good_sources_is_not_searched_again(minimal_spec_dict, tmp_path):
    planner = _planner(
        {"subject": "", "aspects": [_aspect("hygiene"), _aspect("parsing")]},
        {"good": [1, 2], "maybe": [3]},  # hygiene has two good pages, parsing none
        {"good": [1], "maybe": []},
    )
    engine = _Engine(
        {
            "hygiene explained": _hits("https://a.test/1", "https://a.test/2"),
            "parsing explained": _hits("https://b.test/1"),
            "why does parsing fail to compile?": _hits("https://b.test/2"),
        }
    )
    plan = _discover(minimal_spec_dict, tmp_path, planner, engine)

    assert sorted(engine.asked) == [
        "hygiene explained",
        "parsing explained",
        "why does parsing fail to compile?",
    ]
    assert planner.usage.calls == 3
    assert {s.candidate.locator for s in plan.sources} == {
        "https://a.test/1",
        "https://a.test/2",
        "https://b.test/1",
        "https://b.test/2",
    }


def test_a_page_is_judged_once_and_belongs_to_one_topic(minimal_spec_dict, tmp_path):
    planner = _planner(
        {"subject": "", "aspects": [_aspect("hygiene"), _aspect("parsing")]},
        {"good": [1, 2], "maybe": []},
        NOTHING,
        NOTHING,
    )
    shared = "https://a.test/book"
    engine = _Engine(
        {
            "hygiene explained": _hits(shared, "https://a.test/1"),
            "parsing explained": _hits("https://www.a.test/book/#top"),
        }
    )
    plan = _discover(minimal_spec_dict, tmp_path, planner, engine)

    assert planner.model.prompts[1].count("a.test/book") == 2  # its title and its address
    assert [s.candidate.aspect_id for s in plan.sources if s.candidate.locator == shared] == ["a0"]
    assert "skipped 1 repeats" in plan.notes[0]


def test_pages_the_job_may_not_use_are_never_judged(minimal_spec_dict, tmp_path):
    planner = _planner({"subject": "", "aspects": [_aspect("hygiene")]}, {"good": [1], "maybe": []})
    engine = _Engine(
        {
            "hygiene explained": [
                *_hits("https://en.wikipedia.org/wiki/Hygienic_macro"),  # known by its site
                *_hits("https://nc.test/x", license_hint="CC-BY-NC-4.0"),
                *_hits("https://ok.test/x", license_hint="MIT"),
                *_hits("https://who-knows.test/x"),  # unknown is penalised, not refused
            ]
        }
    )
    plan = _discover(minimal_spec_dict, tmp_path, planner, engine)

    judged = planner.model.prompts[1]
    assert "wikipedia" not in judged and "nc.test" not in judged
    assert "ok.test" in judged and "who-knows.test" in judged
    assert "1 under CC-BY-SA-4.0, which the job refuses" in " ".join(plan.notes)


def test_a_search_outage_is_reported_as_one(minimal_spec_dict, tmp_path):
    planner = _planner({"subject": "", "aspects": [_aspect("hygiene")]})
    plan = _discover(minimal_spec_dict, tmp_path, planner, _Engine(error=OSError("HTTP 429")))

    assert "stub search failed: HTTP 429" in plan.notes
    assert planner.usage.calls == 1  # nothing to judge, so nothing was asked


def test_a_job_no_engine_can_serve_says_what_to_configure(minimal_spec_dict, tmp_path):
    from adh.search import WikipediaSearch

    planner = _planner({"subject": "", "aspects": [_aspect("hygiene")]})
    plan = _discover(minimal_spec_dict, tmp_path, planner, WikipediaSearch())  # MIT-only job

    assert any("ADH_SEARXNG_URL" in note for note in plan.notes)


def test_searches_run_side_by_side(minimal_spec_dict, tmp_path):
    both_running = threading.Barrier(2, timeout=5)

    class _Waits(_Engine):
        def search(self, query, *, limit=10):
            both_running.wait()  # passes only while another search is under way
            return super().search(query, limit=limit)

    planner = _planner({"subject": "", "aspects": [_aspect("hygiene"), _aspect("parsing")]})
    engine = _Waits()
    _discover(minimal_spec_dict, tmp_path, planner, engine)
    assert len(engine.asked) == 4 and not both_running.broken


# ------------------------------------------------------------------- restarts
def test_a_restarted_run_pays_for_nothing_twice(minimal_spec_dict, tmp_path):
    spec = _spec(minimal_spec_dict, discovery={"channels": ["web"]})
    engine = _Engine({"hygiene explained": _hits("https://a.test/1", "https://a.test/2")})
    script = ({"subject": "", "aspects": [_aspect("hygiene")]}, {"good": [1, 2], "maybe": []})

    def run(resume: bool):
        planner = _planner(*script)
        agent = SourceDiscoveryAgent(llm=planner, search=WebSearch([engine]), config=ENOUGH)
        planned = plan_run(spec, work_dir=tmp_path, agent=agent, resume=resume)
        return planner.usage.calls, len(engine.asked), planned.plan.sources

    first = run(resume=True)
    assert first[:2] == (2, 1)
    assert run(resume=True) == (0, 1, first[2])
    assert run(resume=False)[:2] == (2, 2)  # asked to start over


# ------------------------------------------------------------------- datasets
class _Registry(InMemoryDatasetRegistry):
    def __init__(self, *datasets, error=None):
        super().__init__(datasets=list(datasets))
        self.error, self.asked, self.sampled = error, [], []

    def search(self, query, *, limit=10):
        self.asked.append(query)
        if self.error:
            raise self.error
        return self.datasets[:limit]

    def sample(self, dataset_id, *, max_chars=2000):
        self.sampled.append(dataset_id)
        return "card text"


def _dataset(name: str, description: str, license_: str | None = "mit") -> DatasetHit:
    return DatasetHit(name, f"https://hf.test/{name}", name, description, license=license_)


def test_registries_are_asked_for_the_topics_name(minimal_spec_dict, tmp_path):
    described = _dataset("org/macros", "Questions and answers about Rust macros. " * 3)
    bare = _dataset("org/macros-2", "macros")
    refused = _dataset("org/macros-nc", "Questions about macros. " * 9, "cc-by-nc-4.0")
    registry = _Registry(described, bare, refused)
    planner = _planner(
        {"subject": "", "aspects": [_aspect("macro hygiene", keyword="rust macros")]},
        {"good": [1], "maybe": []},
    )
    agent = SourceDiscoveryAgent(llm=planner, registry=registry, config=ENOUGH)

    plan = agent.discover(_spec(minimal_spec_dict), tmp_path)

    assert registry.asked == ["rust macros"]  # it matches names, so sentences find nothing
    assert registry.sampled == ["org/macros-2"]  # a card is downloaded only when needed
    assert [s.channel for s in plan.sources] == [SourceChannel.DATASETS]
    assert any("org/macros-nc" in n and "CC-BY-NC-4.0" in n for n in plan.notes)


def test_a_registry_outage_leaves_the_web(minimal_spec_dict, tmp_path):
    planner = _planner(
        {"subject": "", "aspects": [_aspect("hygiene")]}, {"good": [1], "maybe": []}, NOTHING
    )
    engine = _Engine({"hygiene explained": _hits("https://a.test/1")})
    agent = SourceDiscoveryAgent(
        llm=planner,
        search=WebSearch([engine]),
        registry=_Registry(error=OSError("no route")),
        config=ENOUGH,
    )
    plan = agent.discover(_spec(minimal_spec_dict), tmp_path)

    assert [s.candidate.locator for s in plan.sources] == ["https://a.test/1"]
    assert "dataset search failed for 'macros': no route" in plan.notes


def test_datasets_are_not_searched_when_they_could_not_be_loaded(monkeypatch, real_live_ports):
    # adh[all] installs the Hub client but not the library that loads a dataset: every
    # dataset discovery picked used to fail the run at acquisition.
    monkeypatch.setattr("adh.runtime._find_module", lambda name: name != "datasets")
    assert isinstance(real_live_ports()[1], InMemoryDatasetRegistry)
    monkeypatch.setattr("adh.runtime._find_module", lambda _name: True)
    assert type(real_live_ports()[1]).__name__ == "HfDatasetRegistry"
