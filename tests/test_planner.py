"""The model-backed discovery planner: few calls, honest failures, text and media plans."""

from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import pytest

from adh.contract import JobSpec, SourceChannel
from adh.discovery import (
    DiscoveryConfig,
    FallbackDiscoveryAgent,
    ModelPlanner,
    PlanningError,
    SourceDiscoveryAgent,
)
from adh.discovery.models import FetchPlan
from adh.llm import AspectDraft, CandidateText, ModelUnavailableError, Outage, UsageTracker
from adh.orchestration.engine_a import plan_run
from adh.orchestration.run_store import RunStatus, load_record
from adh.search import InMemoryDatasetRegistry, InMemorySearchProvider, SearchHit

GOAL = "Q/A pairs on Rust async macros. SFT data"


class ScriptedModel:
    """Replies in order; keeps every prompt. An exception in the script is raised."""

    def __init__(self, *replies) -> None:
        self.replies = list(replies)
        self.prompts: list[str] = []

    def invoke(self, messages, **_kwargs):
        self.prompts.append(messages[0].content)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        text = reply if isinstance(reply, str) else json.dumps(reply)
        return SimpleNamespace(
            content=text, usage_metadata={"input_tokens": 10, "output_tokens": 5}
        )


def _aspect(topic: str, **over) -> dict:
    return {
        "topic": topic,
        "keyword": "macros",
        "query": f"{topic} explained",
        "question": f"why does {topic} fail to compile?",
        **over,
    }


def _planner(*replies) -> ModelPlanner:
    return ModelPlanner("fake:model", usage=UsageTracker(), model=ScriptedModel(*replies))


def _spec(base: dict, **over) -> JobSpec:
    data = copy.deepcopy(base)
    data.update({"description": "Q/A pairs on Rust async macros", "motivation": "SFT data"})
    data.update(over)
    return JobSpec.model_validate(data)


def _pages(n: int) -> InMemorySearchProvider:
    return InMemorySearchProvider(
        pages=[
            SearchHit(f"https://docs.example.test/{i}", f"macro page {i}", "macros explained")
            for i in range(n)
        ]
    )


# ------------------------------------------------------------------- planning
def test_one_call_plans_topics_with_their_queries():
    planner = _planner(
        {"subject": "", "aspects": [_aspect("macro hygiene"), _aspect("async traits")]}
    )

    drafts = planner.decompose(GOAL, max_aspects=2)

    assert [d.topic for d in drafts] == ["macro hygiene", "async traits"]
    assert drafts[0].queries == (
        "macro hygiene explained",
        "why does macro hygiene fail to compile?",
    )
    assert {"macro", "hygiene", "macros"} <= set(drafts[0].keywords)
    assert planner.usage.calls == 1
    assert GOAL in planner.model.prompts[0]


def test_every_query_names_the_subject_of_the_job():
    # A live plan for a Rust job searched "how to write declarative async" and "when should I
    # use declarative macros?", which found articles about writing.
    planner = _planner(
        {
            "subject": "Rust macros",
            "aspects": [
                {
                    "topic": "declarative async macro",
                    "keyword": "macro_rules",
                    "query": "how to write declarative async",
                    "question": "When should I use Rust's macros?",
                }
            ],
        }
    )
    draft = planner.decompose(GOAL)[0]

    assert draft.topic == "Rust: declarative async macro"
    assert draft.queries == (
        "Rust macros how to write declarative async",
        "Rust When should I use Rust's macros?",
    )
    assert "beekeeping" in planner.model.prompts[0]


def test_a_subject_that_the_goal_does_not_name_is_not_spread_over_the_topics():
    planner = _planner(
        {"subject": "list operations", "aspects": [_aspect("list append"), _aspect("dict hashing")]}
    )

    drafts = planner.decompose("How Python data structures work: lists, dicts and sets.")

    assert [d.topic for d in drafts] == ["list append", "dict hashing"]


def test_media_job_plans_things_a_camera_can_show():
    planner = _planner(
        {"aspects": [{"topic": "city trams", "queries": ["city tram", "tram stop"]}]}
    )

    drafts = planner.decompose("street scenes", max_aspects=3, modality="image")

    assert drafts[0].queries == ("city tram", "tram stop")
    assert "camera can show" in planner.model.prompts[0]
    assert "an image dataset" in planner.model.prompts[0]


def test_over_long_plan_is_clipped_instead_of_rejected():
    planner = _planner({"subject": "", "aspects": [_aspect(f"topic {i}") for i in range(9)]})

    assert len(planner.decompose(GOAL, max_aspects=3)) == 3
    assert planner.usage.calls == 1


def test_repeated_topics_are_planned_once():
    planner = _planner(
        {"subject": "", "aspects": [_aspect("Macro hygiene"), _aspect("macro hygiene.")]}
    )

    assert len(planner.decompose(GOAL, max_aspects=4)) == 1


def test_two_topics_with_one_name_are_both_kept():
    # A live plan for a job on aqueducts called both of its topics "Roman aqueducts".
    building = _aspect("Roman aqueducts", query="Roman aqueducts engineering principles")
    repair = _aspect("Roman aqueducts", query="Roman aqueducts maintenance techniques")
    planner = _planner({"subject": "Roman aqueducts", "aspects": [building, repair]})

    drafts = planner.decompose("How Roman aqueducts were built and maintained")

    assert [d.topic for d in drafts] == [
        "Roman aqueducts",
        "Roman aqueducts maintenance techniques",
    ]


def test_unusable_plan_is_an_error_not_a_word_split():
    planner = _planner("no idea", "still no idea")

    with pytest.raises(PlanningError, match="no usable research plan"):
        planner.decompose(GOAL)


def test_fresh_queries_leave_out_the_ones_already_tried():
    planner = _planner({"queries": ["Macro Hygiene explained", "def_site spans"]})
    aspect = AspectDraft("macro hygiene", "", ("macro",))

    fresh = planner.queries(aspect, tried=("macro hygiene explained",))

    assert fresh == ["def_site spans"]
    assert "- macro hygiene explained" in planner.model.prompts[0]


# ------------------------------------------------------------------- judging
def _candidates(n: int) -> list[CandidateText]:
    aspect = AspectDraft("macro hygiene", "", ("macro",))
    return [CandidateText(aspect, f"page {i}", f"https://x.test/{i}", "text") for i in range(n)]


def test_candidates_are_judged_as_a_list():
    planner = _planner({"good": [1], "maybe": [3, 99]})

    verdicts = planner.assess_candidates(_candidates(3), goal=GOAL, target_shape="qa")

    assert planner.usage.calls == 1
    assert [v.notes for v in verdicts] == ["model: good", "model: left out", "model: maybe"]
    assert verdicts[0].shape_match > verdicts[2].shape_match > verdicts[1].shape_match == 0


def test_long_lists_are_judged_in_batches_and_keep_their_order():
    planner = _planner({"good": [12], "maybe": []}, {"good": [1], "maybe": []})

    verdicts = planner.assess_candidates(_candidates(14), goal=GOAL, target_shape="qa")

    assert planner.usage.calls == 2
    assert [i for i, v in enumerate(verdicts) if v.shape_match > 0] == [11, 12]


def test_unjudged_batch_falls_back_to_word_overlap_and_says_so():
    planner = _planner("?", "?")

    verdicts = planner.assess_candidates(_candidates(2), goal=GOAL, target_shape="qa")

    assert len(verdicts) == 2
    assert all(v.notes.startswith("not judged by the model") for v in verdicts)


# ------------------------------------------------------------------- the whole job
def test_discovery_with_a_model_takes_a_handful_of_calls(minimal_spec_dict, tmp_path):
    planner = _planner(
        {
            "subject": "",
            "aspects": [_aspect("macro hygiene"), _aspect("macro parsing"), _aspect("macro spans")],
        },
        {"good": [1, 2], "maybe": []},
        *[{"good": [1], "maybe": []}] * 4,
    )
    agent = SourceDiscoveryAgent(llm=planner, search=_pages(8), registry=InMemoryDatasetRegistry())

    plan = agent.discover(_spec(minimal_spec_dict), tmp_path)

    assert plan.sources and all(s.channel == SourceChannel.WEB for s in plan.sources)
    assert planner.usage.calls <= 6
    assert plan.aspects[0].queries  # the plan records what was searched
    assert FetchPlan.from_dict(plan.to_dict()) == plan


def test_small_jobs_plan_fewer_topics(minimal_spec_dict, tmp_path):
    planner = _planner({"subject": "", "aspects": [_aspect("macro hygiene")]})
    agent = SourceDiscoveryAgent(llm=planner, config=DiscoveryConfig(records_per_aspect=5))

    agent.discover(_spec(minimal_spec_dict, target_size={"records": 8}), tmp_path)

    assert "into 2 topics" in planner.model.prompts[0]


def test_rediscovery_searches_with_new_queries_and_remembers_them(minimal_spec_dict, tmp_path):
    spec = _spec(minimal_spec_dict, discovery={"channels": ["web"]})
    planner = _planner(
        {"subject": "", "aspects": [_aspect("macro hygiene")]},
        {"queries": ["procedural spans"]},
        {"good": [1], "maybe": []},
    )
    search = InMemorySearchProvider()
    agent = SourceDiscoveryAgent(llm=planner, search=search)
    plan = agent.discover(spec, tmp_path)
    assert not plan.sources
    search.pages.append(SearchHit("https://new.test/spans", "procedural spans", "text"))

    merged = agent.rediscover(spec, plan.aspects[0], existing=plan)

    assert [s.candidate.locator for s in merged.sources] == ["https://new.test/spans"]
    assert merged.aspects[0].queries == (*plan.aspects[0].queries, "procedural spans")


# ------------------------------------------------------------------- outages
def test_model_outage_during_planning_is_reported_as_one(minimal_spec_dict, tmp_path):
    planner = _planner(ConnectionError("connection refused"))
    agent = SourceDiscoveryAgent(llm=planner, search=_pages(3))

    with pytest.raises(ModelUnavailableError, match="connection refused") as caught:
        plan_run(_spec(minimal_spec_dict), work_dir=tmp_path, agent=agent)

    assert caught.value.kind is Outage.TRANSIENT
    record = load_record(tmp_path)
    assert record.status is RunStatus.FAILED
    assert record.exit_reason == "discovery_error"
    assert "connection refused" in record.error
    assert not (tmp_path / "plan.json").exists()


def test_model_that_cannot_be_built_names_the_remedies():
    planner = ModelPlanner("nosuchprovider:model")

    with pytest.raises(ModelUnavailableError, match="ADH_DISCOVERY_MODEL.*--no-llm") as caught:
        planner.decompose(GOAL)

    assert caught.value.kind is Outage.PERMANENT


# ------------------------------------------------------------------- wiring
def test_a_configured_model_selects_the_planner(monkeypatch):
    from adh.runtime import live_agent_factory

    usage = UsageTracker()
    agent = live_agent_factory("ollama:some-model")(usage)

    assert isinstance(agent, SourceDiscoveryAgent)
    assert isinstance(agent.llm, ModelPlanner)
    assert agent.llm.model_id == "ollama:some-model" and agent.llm.usage is usage
    assert not isinstance(live_agent_factory(None)(usage).llm, ModelPlanner)


def test_the_deep_agent_is_opt_in_and_backed_by_the_planner(monkeypatch):
    from adh.runtime import live_agent_factory

    monkeypatch.setenv("ADH_DISCOVERY_AGENT", "deep")
    agent = live_agent_factory("ollama:some-model")(UsageTracker())

    assert isinstance(agent, FallbackDiscoveryAgent)
    assert isinstance(agent.fallback.llm, ModelPlanner)


def test_unknown_discovery_agent_is_rejected(monkeypatch):
    from adh.settings import get_settings

    monkeypatch.setenv("ADH_DISCOVERY_AGENT", "shallow")
    with pytest.raises(ValueError, match="ADH_DISCOVERY_AGENT must be one of: deep, planner"):
        get_settings()
