"""``adh make``: from a spec to the number of records asked for, or an honest stop."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from adh.channels.media import InMemoryMediaProvider, MediaChannel, MediaHit
from adh.contract import JobSpecError, SourceChannel, spec_base_dir
from adh.discovery.models import FetchPlan
from adh.net import SourceExhaustedError
from adh.orchestration import make_dataset
from tests.test_caption_pipeline import (
    COLOURS,
    REPO,
    Down,
    _Agent,
    _colour,
    _picture,
    _spec,
    eyes,  # noqa: F401 - the scripted vision models, as a fixture
)


class Library(InMemoryMediaProvider):
    """Six pictures found by "wall"; two more only by a query nobody planned."""

    def __init__(self, colours=COLOURS):
        super().__init__(
            hits=[
                MediaHit(
                    media_id=colour,
                    page_url=f"https://x.example/{colour}",
                    download_url=f"https://x.example/{colour}.png",
                    title="wall",
                    license="CC-BY-2.0",
                    attribution="A. Person",
                    media_type="image",
                    content=_picture(colour),
                )
                for colour in colours
            ],
            supported_media_types=frozenset({"image"}),
        )


class Agent(_Agent):
    def __init__(self):
        self.discovered = self.rediscovered = 0

    def discover(self, spec, work_dir):
        self.discovered += 1
        return super().discover(spec, work_dir)

    def rediscover(self, spec, aspect, *, existing):
        self.rediscovered += 1
        return existing


def _make(tmp_path, records, *, agent=None, library=None, **kwargs):
    channel = MediaChannel(provider=library or Library())
    spec = kwargs.pop("spec", None) or _spec(records)
    return make_dataset(
        spec,
        work_dir=tmp_path,
        agent=agent or Agent(),
        channels={SourceChannel.MEDIA: channel},
        schema_base_dir=REPO,
        **kwargs,
    )


def test_a_clean_run_delivers_the_target_exactly(eyes, tmp_path):  # noqa: F811
    result = _make(tmp_path, 2)

    assert (result.outcome, result.records, result.rounds) == ("complete", 2, 0)
    assert len(list((tmp_path / "dataset" / "media").glob("*.png"))) == 2


def test_rejections_are_made_up_for_with_further_pictures(eyes, tmp_path):  # noqa: F811
    eyes.off_topic = {"red", "green"}
    eyes.lies = {"blue": "black"}  # the first three pictures all fail

    result = _make(tmp_path, 1)

    assert result.outcome == "complete" and result.rounds >= 1
    assert _colour(result.build.records[0]) not in {"red", "green", "black"}


def test_pictures_found_unfit_are_not_captioned_again(eyes, tmp_path):  # noqa: F811
    """When all of the first batch was off topic, every round began with it once more."""
    eyes.off_topic = set(COLOURS[:3])

    result = _make(tmp_path, 1)

    assert result.outcome == "complete" and result.rounds >= 1
    assert len(eyes.captioned) == len(set(eyes.captioned))


def test_records_lost_to_the_privacy_policy_are_made_up_for(eyes, tmp_path):  # noqa: F811
    """They counted towards the target, so the pictures still at hand were left alone."""
    caption = eyes.caption

    def signed(colour):
        reply = caption(colour)
        if colour == "red":
            said = json.loads(reply.content)
            said["caption"] += " Write to bob.smith@example.com."
            reply.content = json.dumps(said)
        return reply

    eyes.caption = signed
    spec = _spec(3).model_copy(update={"pii_policy": "drop"})

    result = _make(tmp_path, 3, spec=spec)

    assert (result.outcome, result.records) == ("complete", 3)
    assert result.build.counts["pii_dropped"] == 1


def test_running_out_of_pictures_is_reported_as_short(eyes, tmp_path):  # noqa: F811
    eyes.off_topic = set(COLOURS[:4])
    agent = Agent()

    result = _make(tmp_path, 4, agent=agent)

    assert (result.outcome, result.records) == ("short", 2)
    assert "no further assets" in result.reason
    assert agent.rediscovered == 1  # it did try other searches first


def test_an_outage_pauses_and_the_same_command_finishes(eyes, tmp_path):  # noqa: F811
    eyes.captioner_down_after = 1
    agent = Agent()
    paused = _make(tmp_path, 3, agent=agent)
    assert (paused.outcome, paused.records) == ("paused", 1)

    eyes.captioner_down_after = None
    done = _make(tmp_path, 3, agent=agent)

    assert (done.outcome, done.records) == ("complete", 3)
    assert agent.discovered == 1  # the plan was kept
    assert len(eyes.captioned) == 3  # and so was the finished caption


def test_a_picture_no_model_looked_at_is_not_used_up(eyes, tmp_path):  # noqa: F811
    """After a hiccup between two pictures that worked, the run ended as short of pictures."""
    caption, asked = eyes.caption, []

    def hiccup(colour):
        asked.append(colour)
        if colour == "blue" and asked.count(colour) <= 3:  # every attempt at one seed
            raise Down("overloaded")
        return caption(colour)

    eyes.caption = hiccup
    result = _make(tmp_path, 3, library=Library(COLOURS[:3]))

    assert asked.index("blue") < asked.index("green")
    assert (result.outcome, result.records) == ("complete", 3)


def test_a_kill_while_a_record_is_saved_costs_that_record_only(eyes, tmp_path):  # noqa: F811
    """Half a line in the file of verified records used to break every later run."""
    eyes.captioner_down_after = 2
    assert _make(tmp_path, 3).outcome == "paused"
    verified, state = tmp_path / "engine_b_verified.jsonl", tmp_path / "engine_b_state.json"
    verified.write_text(verified.read_text()[:-40])
    done = json.loads(state.read_text())
    done["completed_seed_ids"].pop()  # it is marked done after the record is written
    state.write_text(json.dumps(done))

    eyes.captioner_down_after = None
    result = _make(tmp_path, 3)

    assert (result.outcome, result.records) == ("complete", 3)
    assert len([json.loads(line) for line in verified.read_text().splitlines()]) == 3


def test_pictures_out_of_reach_are_not_crossed_off(eyes, tmp_path, monkeypatch):  # noqa: F811
    """One rerun from another folder used to leave the run short of pictures for good."""
    monkeypatch.chdir(tmp_path)
    eyes.captioner_down_after = 1
    assert _make(Path("run"), 3, library=Library(COLOURS[:3])).outcome == "paused"
    eyes.captioner_down_after = None

    with monkeypatch.context() as elsewhere:
        elsewhere.chdir("run")
        with pytest.raises(FileNotFoundError, match="run from the folder"):
            _make(tmp_path / "run", 3, library=Library(COLOURS[:3]))

    assert _make(Path("run"), 3, library=Library(COLOURS[:3])).outcome == "complete"


class BusyLibrary(Library):
    """Serves ``serves`` searches, then turns everybody away."""

    def __init__(self, serves, colours=COLOURS):
        super().__init__(colours)
        self.serves = serves

    def search(self, query, **kwargs):
        if self.serves == 0:
            raise SourceExhaustedError("busy or rate limited; asks to wait 46 s")
        self.serves -= 1
        return super().search(query, **kwargs)


@pytest.mark.parametrize("serves", [0, 1])  # busy from the start, or when more are needed
def test_a_busy_source_pauses_the_run(eyes, tmp_path, serves):  # noqa: F811
    """It used to end as "no source could be fetched", without the reason."""
    eyes.off_topic = {"red", "green"}
    eyes.lies = {"blue": "black"}  # so that the first batch, of three, is not enough
    paused = _make(tmp_path, 1, library=BusyLibrary(serves))
    assert (paused.outcome, paused.records) == ("paused", 0)
    assert "sources_unreachable" in paused.reason
    assert any("asks to wait 46 s" in note for note in paused.notes)

    done = _make(tmp_path, 1)

    assert (done.outcome, done.records) == ("complete", 1)


def test_new_searches_that_are_turned_away_are_not_an_answer(eyes, tmp_path):  # noqa: F811
    """The old search was exhausted and the new ones met a busy library: that was "short"."""

    class Resourceful(Agent):
        def rediscover(self, spec, aspect, *, existing):
            wall = existing.sources[0]
            garden = replace(wall.candidate, source_id="a0:media:garden", locator="garden")
            return replace(existing, sources=(wall, replace(wall, candidate=garden)))

    only_red = BusyLibrary(serves=2, colours=("red",))
    paused = _make(tmp_path, 2, agent=Resourceful(), library=only_red)
    assert (paused.outcome, paused.records) == ("paused", 1)
    assert "sources_unreachable" in paused.reason

    assert _make(tmp_path, 2, agent=Resourceful()).outcome == "complete"


class OfflineLibrary(Library):
    """Every file has to be downloaded, and the network can be down for it."""

    def __init__(self, *, searches: bool):
        super().__init__()
        self.hits = [replace(hit, content=None) for hit in self.hits]
        self.searches, self.online = searches, False

    def search(self, query, **kwargs):  # what the composite returns when every source fails
        return super().search(query, **kwargs) if self.online or self.searches else []

    def download(self, hit):
        if not self.online:
            raise ConnectionError("network is unreachable")
        yield _picture(hit.media_id)


@pytest.mark.parametrize(
    ("searches", "outcome", "said"),
    [(True, "paused", "network is unreachable"), (False, "no_sources", "")],
)
def test_the_same_command_recovers_from_a_lost_network(eyes, tmp_path, searches, outcome, said):  # noqa: F811
    """The source was marked as read, so every later run found nothing without looking."""
    library = OfflineLibrary(searches=searches)
    lost = _make(tmp_path, 1, library=library)
    assert lost.outcome == outcome and said in " ".join(lost.notes)

    library.online = True

    assert _make(tmp_path, 1, library=library).outcome == "complete"


def test_a_larger_target_continues_the_same_run(eyes, tmp_path):  # noqa: F811
    _make(tmp_path, 1)

    result = _make(tmp_path, 4)

    assert (result.outcome, result.records) == ("complete", 4)
    assert len(eyes.captioned) == 4


def test_changed_judge_settings_do_not_go_unmentioned(eyes, tmp_path):  # noqa: F811
    _make(tmp_path, 1)
    spec = _spec(2)
    judges = spec.judge_config.model_copy(update={"min_score": 4.5})
    stricter = spec.model_copy(update={"judge_config": judges})

    result = _make(tmp_path, 2, spec=stricter)

    assert result.records == 2
    assert any("judge_config has changed" in note for note in result.notes)


def test_a_different_question_needs_a_fresh_start(eyes, tmp_path):  # noqa: F811
    _make(tmp_path, 1)
    other = _spec(1).model_copy(update={"description": "pictures of boats"})

    with pytest.raises(JobSpecError, match="different description.*--fresh"):
        _make(tmp_path, 1, spec=other)
    assert _make(tmp_path, 1, spec=other, fresh=True).outcome == "complete"


def test_a_fresh_start_forgets_the_old_records(eyes, tmp_path):  # noqa: F811
    """The new dataset was made of the old one's records, and called complete."""
    before = _make(tmp_path, 2)
    boats = _spec(2).model_copy(update={"description": "pictures of boats"})
    eyes.off_topic = set(map(_colour, before.build.records))

    after = _make(tmp_path, 2, spec=boats, fresh=True)

    assert after.outcome == "complete"
    assert not eyes.off_topic & set(map(_colour, after.build.records))


def test_a_fresh_start_stays_fresh_when_it_is_interrupted(eyes, tmp_path):  # noqa: F811
    _make(tmp_path, 1)
    boats = _spec(1).model_copy(update={"description": "pictures of boats"})

    class Interrupted(Agent):
        def discover(self, spec, work_dir):
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        _make(tmp_path, 1, spec=boats, fresh=True, agent=Interrupted())
    agent = Agent()

    assert _make(tmp_path, 1, spec=boats, agent=agent).outcome == "complete"
    assert agent.discovered == 1  # the old plan was not taken for the new job's
    assert len(eyes.captioned) == 2


def test_declined_sources_stay_declined_after_a_restart(eyes, tmp_path):  # noqa: F811
    from adh.discovery.approval import ApprovalDecision, CallbackApprover

    asked: list[FetchPlan] = []

    def decline(plan):
        asked.append(plan)
        return ApprovalDecision(frozenset(), approve_synthesis=False)

    for _ in range(2):
        result = _make(tmp_path, 1, approver=CallbackApprover(decline))
        assert result.outcome == "no_sources"
    assert len(asked) == 1


def test_nothing_found_is_not_a_dataset(eyes, tmp_path):  # noqa: F811
    class Lost(Agent):
        def discover(self, spec, work_dir):
            return replace(super().discover(spec, work_dir), sources=())

    result = _make(tmp_path, 1, agent=Lost())

    assert (result.outcome, result.records) == ("no_sources", 0)


def test_spending_survives_a_resume(tmp_path):
    from adh.llm import TokenUsage, UsageTracker
    from adh.orchestration.engine_b import _BState, _load_bstate, _save_bstate

    shared = UsageTracker()
    shared.add(TokenUsage(100, 0))  # an earlier phase, counted elsewhere
    state = _BState("job")
    state.meter(shared)
    shared.add(TokenUsage(7, 3))
    _save_bstate(tmp_path, state)

    resumed = _load_bstate(tmp_path, "job", resume=True)
    resumed.meter(shared)
    shared.add(TokenUsage(5, 0))

    assert resumed.metrics.llm_tokens == 15


# ------------------------------------------------------------------- where paths start
def test_the_schema_is_found_from_any_depth(tmp_path):
    (tmp_path / "schemas").mkdir()
    (tmp_path / "schemas" / "image_caption_record.schema.json").write_text("{}")
    deep = tmp_path / "jobs" / "2026" / "may"
    deep.mkdir(parents=True)

    for folder in (tmp_path, tmp_path / "jobs", deep):
        assert spec_base_dir(folder / "spec.yaml", _spec(1)) == tmp_path


# ------------------------------------------------------------------- the command line
def _yaml(tmp_path, **over):
    data = _spec(2).model_dump(mode="json", exclude_none=True) | over
    data["record_schema_ref"] = str(REPO / "schemas" / "image_caption_record.schema.json")
    path = tmp_path / "spec.yaml"
    path.write_text(json.dumps(data))  # JSON is YAML
    return path


@pytest.fixture
def cli(monkeypatch, tmp_path):
    from adh import cli

    for name in ("ADH_GENERATOR_MODELS", "ADH_JUDGE_MODELS", "ADH_DISCOVERY_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(cli, "load_dotenv_file", lambda: False)
    monkeypatch.setattr(cli, "live_agent_factory", lambda model, channels: lambda usage: Agent())
    monkeypatch.setattr(
        cli,
        "live_channels",
        lambda wanted: {SourceChannel.MEDIA: MediaChannel(provider=Library())},
    )
    return cli


def _ready(monkeypatch, cli):
    monkeypatch.setattr(cli, "check_job", lambda spec, roles: [])


def test_exit_codes_tell_done_short_and_paused_apart(eyes, cli, monkeypatch, tmp_path):  # noqa: F811
    _ready(monkeypatch, cli)
    spec = str(_yaml(tmp_path))

    assert cli.main(["make", spec, "--yes", "--work-dir", str(tmp_path / "a")]) == 0
    eyes.off_topic = set(COLOURS[1:])
    assert cli.main(["make", spec, "--yes", "--work-dir", str(tmp_path / "b")]) == 3
    eyes.judge_down = True
    eyes.off_topic = set()
    assert cli.main(["make", spec, "--yes", "--work-dir", str(tmp_path / "c")]) == 4


@pytest.mark.parametrize("megabytes, records", [(0.6, 1), (1.5, 0)])
def test_no_room_for_pictures_is_not_no_pictures(eyes, tmp_path, megabytes, records):  # noqa: F811
    """It read "no further assets could be found", or without any "no source could be fetched"."""
    library = Library()
    padding = bytes(int(megabytes * 1024 * 1024))
    library.hits = [replace(hit, content=hit.content + padding) for hit in library.hits]
    spec = _spec(3)
    spec.limits.max_storage_mb = 1

    full = _make(tmp_path, 3, spec=spec, library=library)
    spec.limits.max_storage_mb = 50
    raised = _make(tmp_path, 3, spec=spec, library=library)

    assert (full.outcome, full.records) == ("paused", records)
    assert "raise limits.max_storage_mb" in full.reason
    assert raised.outcome == "complete"


def test_a_used_up_limit_says_that_it_has_to_be_raised(eyes, tmp_path):  # noqa: F811
    """Only "run it again" was said, and that stopped at once, however often it was done."""
    caption = eyes.caption

    def metered(colour):
        reply = caption(colour)
        reply.usage_metadata = {"input_tokens": 90, "output_tokens": 10, "total_tokens": 100}
        return reply

    eyes.caption = metered
    spec = _spec(3)
    spec.limits.max_llm_tokens = 50

    for _ in range(2):
        paused = _make(tmp_path, 3, spec=spec)
        assert (paused.outcome, paused.records) == ("paused", 1)
        assert "raise limits.max_llm_tokens" in paused.reason
    spec.limits.max_llm_tokens = 5000
    assert _make(tmp_path, 3, spec=spec).outcome == "complete"


def test_continuing_after_fresh_means_without_it(eyes, cli, monkeypatch, tmp_path, capsys):  # noqa: F811
    """ "The same command" starts over, and lost the work it was promised to keep."""
    _ready(monkeypatch, cli)
    command = ["make", str(_yaml(tmp_path)), "--yes", "--work-dir", str(tmp_path / "w")]
    eyes.captioner_down_after = 1

    assert cli.main([*command, "--fresh"]) == 4
    assert "again without --fresh to continue" in capsys.readouterr().out
    eyes.captioner_down_after = None
    assert cli.main(command) == 0
    assert "--fresh" not in capsys.readouterr().out
    assert len(eyes.captioned) == 2


def test_nothing_starts_when_a_model_is_missing(cli, monkeypatch, tmp_path, capsys):
    from adh.preflight import Check

    monkeypatch.setattr(
        cli,
        "check_job",
        lambda spec, roles: [
            Check("ollama:x", False, "not downloaded", "ollama pull x"),
        ],
    )

    spec = str(_yaml(tmp_path))
    assert cli.main(["make", spec, "--yes", "--work-dir", str(tmp_path / "w")]) == 1
    assert "ollama pull x" in capsys.readouterr().err
    assert not (tmp_path / "w").exists()


def test_approval_is_not_assumed_without_a_terminal(cli, monkeypatch, tmp_path, capsys):
    _ready(monkeypatch, cli)
    monkeypatch.setattr("sys.stdin", open("/dev/null"))

    assert cli.main(["make", str(_yaml(tmp_path)), "--work-dir", str(tmp_path / "w")]) == 1
    assert "--yes" in capsys.readouterr().err


def test_a_broken_spec_is_explained_without_a_traceback(cli, tmp_path, capsys):
    path = _yaml(tmp_path, verifiability_tier=9)

    assert cli.main(["make", str(path)]) == 1
    assert "verifiability_tier" in capsys.readouterr().err


def test_local_points_every_role_at_this_machine(monkeypatch):
    from adh.settings import get_settings, use_local_models

    monkeypatch.setenv("ADH_GENERATOR_MODELS", "ollama:llava:13b")  # a local choice stays
    monkeypatch.setenv("ADH_JUDGE_MODELS", "openai:gpt-5-mini")
    monkeypatch.setenv("ADH_DISCOVERY_MODEL", "")
    use_local_models()

    settings = get_settings()
    assert settings.generator_models == ("ollama:llava:13b",)
    assert all(m.startswith("ollama:") for m in settings.judge_models)
    assert settings.discovery_model.startswith("ollama:")


# ------------------------------------------------------------------------- preflight
@pytest.fixture
def ollama_server(monkeypatch):
    """An Ollama with a model that sees and one that does not."""
    from types import SimpleNamespace

    import ollama

    class Client:
        def __init__(self, **_):
            pass

        def list(self):
            names = ("sees:4b", "blind:latest")
            return SimpleNamespace(models=[SimpleNamespace(model=n, size=10**9) for n in names])

        def show(self, name):
            sees = ["completion", "vision"] if name.startswith("sees") else ["completion"]
            return SimpleNamespace(capabilities=sees)

    monkeypatch.setattr(ollama, "Client", Client)
    return Client


def _checks(planner, writers, judges, *, media):
    from adh.preflight import ModelRoles, check_models

    found = check_models(ModelRoles(planner, writers, judges), media=media)
    return {c.name: c for c in found}


def test_preflight_names_the_download_command(ollama_server):
    checks = _checks(None, ("ollama:absent:4b",), (), media=False)

    assert checks["ollama:absent:4b"].remedy == "ollama pull absent:4b"


def test_preflight_wants_eyes_only_where_they_are_needed(ollama_server):
    as_judge = _checks(None, ("ollama:sees:4b",), ("ollama:blind",), media=True)
    as_planner = _checks("ollama:blind", ("ollama:sees:4b",), (), media=True)

    assert not as_judge["ollama:blind"].ok and "images" in as_judge["ollama:blind"].detail
    assert as_planner["ollama:blind"].ok
    assert _checks(None, ("ollama:blind",), (), media=False)["ollama:blind"].ok


def test_preflight_says_when_the_server_is_down(ollama_server, monkeypatch):
    def refuse(self):
        raise ConnectionError("refused")

    monkeypatch.setattr(ollama_server, "list", refuse)

    [check] = [c for c in _checks(None, ("ollama:sees:4b",), (), media=False).values()]
    assert not check.ok and "ollama serve" in check.remedy


def test_a_text_job_without_a_writer_is_refused():
    from adh.preflight import ModelRoles, check_job

    spec = _spec(1).model_copy(update={"modality": "text"})

    fatal = [c for c in check_job(spec, ModelRoles(None, (), ())) if c.fatal and not c.ok]
    assert [c.name for c in fatal] == ["writer model"]
    assert "--local" in fatal[0].remedy


# ---------------------------------------------------------------------------- doctor
def _doctor(cli, monkeypatch, *, checks, answers=None):
    monkeypatch.setattr(cli, "check_job", lambda spec, roles: checks)
    asked = []

    def ask(model_id, *, show_picture):
        asked.append((model_id, show_picture))
        return answers[model_id]

    monkeypatch.setattr(cli, "ask_model", ask)
    return asked


def test_doctor_asks_every_model_and_shows_pictures_only_to_those_that_need_eyes(
    cli, monkeypatch, tmp_path
):
    from adh.preflight import Check

    monkeypatch.setenv("ADH_DISCOVERY_MODEL", "ollama:planner")
    spec = str(_yaml(tmp_path))
    models = ("ollama:qwen-cap", "ollama:gemma-a", "ollama:qwen-b")
    answers = {m: Check(m, True, "answers") for m in (*models, "ollama:planner")}
    asked = _doctor(cli, monkeypatch, checks=[], answers=answers)

    assert cli.main(["doctor", spec]) == 0
    assert dict(asked) == {"ollama:planner": False} | dict.fromkeys(models, True)


def test_doctor_fails_when_a_model_does_not_answer(cli, monkeypatch, tmp_path, capsys):
    from collections import defaultdict

    from adh.preflight import Check

    silent = Check("m", False, "no answer", "ollama ps")
    _doctor(cli, monkeypatch, checks=[], answers=defaultdict(lambda: silent))

    assert cli.main(["doctor", str(_yaml(tmp_path))]) == 1
    assert "Not ready" in capsys.readouterr().out


def test_doctor_does_not_wait_for_models_that_are_not_there(cli, monkeypatch, tmp_path, capsys):
    from adh.preflight import Check

    missing = Check("ollama:x", False, "not downloaded", "ollama pull x")
    asked = _doctor(cli, monkeypatch, checks=[missing])

    assert cli.main(["doctor", str(_yaml(tmp_path))]) == 1
    assert asked == [] and "ollama pull x" in capsys.readouterr().out
