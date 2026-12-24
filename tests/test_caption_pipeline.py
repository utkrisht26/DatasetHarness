"""Image jobs through Engine B with a vision captioner and a panel that sees the picture.

The models are scripted, everything else is real: staged files, manifest, seeds, probing,
verification, resume and the dataset on disk.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage

from adh.channels.media import InMemoryMediaProvider, MediaChannel, MediaHit
from adh.contract import JobSpec, SourceChannel
from adh.discovery.approval import ApprovalDecision
from adh.discovery.models import (
    Aspect,
    CandidateSource,
    FetchPlan,
    RankedSource,
    SourceEvaluation,
)
from adh.orchestration import plan_run, resume_run, run_engine_b
from adh.verification import jury

REPO = Path(__file__).resolve().parent.parent
CAPTIONER, JUDGE_A, JUDGE_B = "ollama:qwen-cap", "ollama:gemma-a", "ollama:qwen-b"
COLOURS = ["red", "green", "blue", "yellow", "purple", "orange"]


def _picture(colour: str) -> bytes:
    from PIL import Image

    out = io.BytesIO()
    Image.new("RGB", (640, 512), colour).save(out, "PNG")
    return out.getvalue()


def _spec(records: int) -> JobSpec:
    return JobSpec(
        name="swatches",
        description="pictures of coloured walls",
        motivation="captioning",
        intended_uses=["fine-tuning"],
        verifiability_tier=3,
        task_categories=["image-captioning"],
        languages=["en"],
        modality="image",
        target_size={"records": records},
        record_schema_ref="./schemas/image_caption_record.schema.json",
        allowed_licenses=["CC-BY-2.0"],
        output_license="CC-BY-4.0",
        generator_models=[CAPTIONER],
        judge_config={"models": [JUDGE_A, JUDGE_B], "min_score": 3.5},
        splits={"train": 1.0},
        discovery={"channels": ["media"]},
        delivery_layout="hf",
    )


class Down(Exception):
    status_code = 503


class Eyes:
    """Stands in for every model; "sees" a picture by the colour of its pixels."""

    def __init__(self):
        self.captioned: list[str] = []
        self.off_topic: set[str] = set()
        self.lies: dict[str, str] = {}
        self.captioner_down_after: int | None = None
        self.hangs_on: set[str] = set()
        self.judge_down = False

    def model(self, model_id, **_):
        eyes = self

        class Model:
            def invoke(self, messages, **kwargs):
                parts = messages[0].content
                colour = eyes.look(parts[0])
                if model_id == CAPTIONER:
                    return eyes.caption(colour)
                return eyes.judge(colour, parts[-1]["text"])

        return Model()

    @staticmethod
    def look(part) -> str:
        import base64

        from PIL import Image, ImageColor

        data = base64.b64decode(part["image_url"]["url"].split(",", 1)[1])
        pixel = Image.open(io.BytesIO(data)).getpixel((9, 9))
        return min(
            COLOURS,
            key=lambda c: sum(abs(a - b) for a, b in zip(ImageColor.getrgb(c), pixel)),
        )

    def caption(self, colour):
        if self.captioner_down_after is not None and (
            len(self.captioned) >= self.captioner_down_after
        ):
            raise Down("overloaded")
        if colour in self.hangs_on:
            raise TimeoutError("timed out")
        self.captioned.append(colour)
        said = self.lies.get(colour, colour)
        return AIMessage(
            content=json.dumps(
                {
                    "caption": f"A plain wall painted entirely in {said}, evenly lit.",
                    "on_topic": colour not in self.off_topic,
                    "usable": True,
                }
            )
        )

    def judge(self, colour, prompt):
        if self.judge_down:
            raise Down("overloaded")
        true = f"in {colour}," in prompt
        return AIMessage(
            content=json.dumps(
                {
                    "errors": "none" if true else f"the wall is {colour}",
                    "correctness": 5 if true else 1,
                    "completeness": 5,
                    "clarity": 5,
                }
            )
        )


@pytest.fixture
def eyes(monkeypatch):
    eyes = Eyes()
    monkeypatch.setattr("adh.llm.build_chat_model", eyes.model)
    monkeypatch.setattr(jury, "_sleep", lambda s: None)
    monkeypatch.setattr("adh.generation.routing._sleep", lambda s: None)
    return eyes


class _Agent:
    def discover(self, spec, work_dir):
        candidate = CandidateSource(
            source_id="a0:media:wall",
            channel=SourceChannel.MEDIA,
            locator="wall",
            title="wall",
            aspect_id="a0",
        )
        evaluation = SourceEvaluation(candidate.source_id, 1, 1, True, True, 1, 1)
        return FetchPlan(
            job_id=spec.name,
            sources=(RankedSource(candidate, evaluation),),
            aspects=(Aspect("a0", "coloured walls", "", ("wall",)),),
        )


@pytest.fixture
def acquired(tmp_path):
    """A work dir holding six staged pictures, for a job of ``records``."""

    def acquire(records: int) -> tuple[JobSpec, Path]:
        spec = _spec(records)
        hits = [
            MediaHit(
                media_id=colour,
                page_url=f"https://x.example/{colour}",
                download_url=f"https://x.example/{colour}.png",
                title="IMG_0042 wall",  # says nothing useful, like most upload titles
                license="CC-BY-2.0",
                attribution="A. Person",
                media_type="image",
                content=_picture(colour),
            )
            for colour in COLOURS
        ]
        provider = InMemoryMediaProvider(hits=hits, supported_media_types=frozenset({"image"}))
        plan_run(spec, work_dir=tmp_path, agent=_Agent())
        resume_run(
            tmp_path,
            ApprovalDecision(frozenset({"a0:media:wall"})),
            channels={SourceChannel.MEDIA: MediaChannel(provider=provider)},
            media_extra=len(COLOURS),
        )
        return spec, tmp_path

    return acquire


def _build(spec, work):
    return run_engine_b(spec, work_dir=work, schema_base_dir=REPO)


def _colour(record) -> str:
    return record.output.split(" in ")[1].split(",")[0]


def test_captions_describe_the_pixels(eyes, acquired):
    result = _build(*acquired(3))

    assert result.exit_reason == "completed" and result.n_records == 3
    assert {r.model_id for r in result.records} == {CAPTIONER}
    assert all("IMG_0042" not in r.output for r in result.records)
    # stops at the target: the other pictures are not captioned for nothing
    assert sorted(map(_colour, result.records)) == sorted(eyes.captioned)


def test_a_false_caption_is_rejected_with_the_reason(eyes, acquired):
    eyes.lies = {c: "black" for c in COLOURS[:3]}
    spec, work = acquired(3)

    result = _build(spec, work)

    assert result.n_records == 3
    assert "black" not in set(map(_colour, result.records))
    assert result.counts["dropped_jury"] >= 1
    assert "the wall is" in (work / "engine_b_state.json").read_text()


def test_off_topic_pictures_are_passed_over(eyes, acquired):
    eyes.off_topic = set(COLOURS[:4])

    result = _build(*acquired(2))

    assert set(map(_colour, result.records)) == {"purple", "orange"}


def test_a_captioner_outage_pauses_the_build_and_loses_nothing(eyes, acquired):
    eyes.captioner_down_after = 1
    spec, work = acquired(3)

    paused = _build(spec, work)

    assert paused.exit_reason == "model_unavailable"
    assert paused.n_records == 1
    assert paused.counts["dropped_jury"] == paused.counts["generation_errors"] == 0

    eyes.captioner_down_after = None
    done = _build(spec, work)

    assert done.exit_reason == "completed" and done.n_records == 3
    assert len(eyes.captioned) == len(set(eyes.captioned)) == 3  # nothing captioned twice


def test_a_picture_that_always_hangs_the_model_does_not_keep_the_job_open(eyes, acquired):
    """As the last one open it read as an outage, on every run."""
    eyes.hangs_on = {COLOURS[0]}
    spec, work = acquired(len(COLOURS))

    first, second, third = [_build(spec, work) for _ in range(3)]

    assert first.left_open == second.left_open == 1
    assert second.exit_reason == "model_unavailable"  # the only one open: maybe an outage
    assert third.exit_reason != "model_unavailable" and third.left_open == 0
    assert third.n_records == len(COLOURS) - 1
    assert any("1 seed(s) given up" in note for note in third.notes)
    assert eyes.captioned.count(COLOURS[1]) == 1


def test_a_long_outage_gives_up_no_picture(eyes, acquired):
    eyes.captioner_down_after = 0
    spec, work = acquired(len(COLOURS))

    for _ in range(5):
        assert _build(spec, work).exit_reason == "model_unavailable"
    eyes.captioner_down_after = None

    assert _build(spec, work).n_records == len(COLOURS)


def test_a_judge_outage_is_not_a_rejection(eyes, acquired):
    eyes.judge_down = True
    spec, work = acquired(3)

    paused = _build(spec, work)

    assert paused.exit_reason == "model_unavailable"
    assert paused.counts["dropped_jury"] == 0

    eyes.judge_down = False
    assert _build(spec, work).n_records == 3


def test_the_media_folder_pairs_every_file_with_its_caption(eyes, acquired):
    """What Hugging Face's imagefolder loader and most trainers read."""
    result = _build(*acquired(3))

    media = result.dataset_dir / "media"
    rows = [json.loads(line) for line in (media / "metadata.jsonl").read_text().splitlines()]
    assert {r["text"] for r in rows} == {r.output for r in result.records}
    assert all((media / r["file_name"]).is_file() for r in rows)
    assert {r["license"] for r in rows} == {"CC-BY-2.0"}
    card = (result.dataset_dir / "README.md").read_text()
    assert 'load_dataset("imagefolder", data_dir="media")' in card
    assert "license: cc-by-4.0" in card  # the captions
    assert "media files:** CC-BY-2.0 (3)" in card


def test_publishing_includes_the_captions_file(eyes, acquired):
    from adh.delivery.publish import publish_dataset

    result = _build(*acquired(2))

    planned = publish_dataset(
        result.dataset_dir, repo_id="me/x", license="CC-BY-4.0", private=True, dry_run=True
    )
    assert "media/metadata.jsonl" in {f.repo_path for f in planned.uploads}
