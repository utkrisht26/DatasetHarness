"""Models that run locally or fail remotely: ids, replies, pictures, and outages.

No server is contacted; ``tests/`` holds only what can be checked without one.
"""

from __future__ import annotations

import json

import pytest
from langchain_core.messages import AIMessage
from pydantic import BaseModel

from adh.contract.families import distinct_families, model_family
from adh.llm import (
    BadReplyError,
    ModelUnavailableError,
    Outage,
    ask_structured,
    as_unavailable,
    build_chat_model,
    classify_outage,
    is_refused_request,
)
from adh.llm.prompts import CAPTION_DIMENSIONS
from adh.llm.prompts import render_caption_prompt
from adh.llm.vision import (
    FRAME_COUNT,
    FRAME_MAX_SIDE,
    IMAGE_MAX_SIDE,
    UnreadableMediaError,
    look_at,
)
from adh.verification import jury
from adh.verification.jury import LlmJuryPanel


class ProviderError(Exception):
    def __init__(self, message="refused", status_code=None):
        super().__init__(message)
        if status_code is not None:
            self.status_code = status_code


class Scripted:
    """A chat model that plays back replies; an exception in the list is raised."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls: list[tuple[list, dict]] = []

    def invoke(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply if isinstance(reply, AIMessage) else AIMessage(content=reply)


# -------------------------------------------------------------------- outages
@pytest.mark.parametrize(
    ("exc", "kind"),
    [
        (ProviderError(status_code=401), Outage.PERMANENT),
        (ProviderError(status_code=404), Outage.PERMANENT),
        (ProviderError(status_code=429), Outage.TRANSIENT),
        (ProviderError(status_code=503), Outage.TRANSIENT),
        (ProviderError("unexpected EOF", status_code=-1), Outage.TRANSIENT),
        (ConnectionRefusedError(), Outage.TRANSIENT),
        (TimeoutError(), Outage.TRANSIENT),
        (ProviderError(status_code=400), None),
        (ValueError("a bug of ours"), None),
    ],
)
def test_outages_are_told_apart_from_other_failures(exc, kind):
    assert classify_outage(exc) is kind


def test_only_a_4xx_about_the_request_is_a_refusal():
    assert is_refused_request(ProviderError(status_code=400))
    assert not is_refused_request(ProviderError(status_code=429))
    assert not is_refused_request(ValueError())


def test_a_wrapped_outage_is_still_an_outage():
    try:
        try:
            raise ConnectionRefusedError
        except ConnectionRefusedError as inner:
            raise RuntimeError("sdk wrapper") from inner
    except RuntimeError as exc:
        assert classify_outage(exc) is Outage.TRANSIENT


def test_a_missing_local_model_comes_with_the_command_that_fixes_it():
    error = as_unavailable(ProviderError("not found", status_code=404), "ollama:gemma3:4b")

    assert "ollama pull gemma3:4b" in str(error)


# ------------------------------------------------------------------- the adapter
def test_local_models_get_a_context_window_and_per_call_options(monkeypatch):
    monkeypatch.setenv("ADH_OLLAMA_NUM_CTX", "4096")
    model = build_chat_model("ollama:gemma3:4b", temperature=0.0)

    params = model._chat_params([], max_tokens=99_999, temperature=0.4, format={"type": "object"})

    assert params["model"] == "gemma3:4b"
    assert params["options"]["num_ctx"] == 4096  # not Ollama's silent default
    assert params["options"]["num_predict"] == 2048  # half the window stays for the prompt
    assert params["options"]["temperature"] == 0.4
    assert params["format"] == {"type": "object"}
    assert "max_tokens" not in params


# --------------------------------------------------------------- typed answers
class Answer(BaseModel):
    colour: str


def test_an_invalid_reply_gets_one_correction():
    model = Scripted("blue, I think", '```json\n{"colour": "blue"}\n```')

    answer, _ = ask_structured(model, ["q"], Answer, max_tokens=50)

    assert answer.colour == "blue"
    assert "not a JSON object" in model.calls[1][0][-1].content


def test_a_reply_cut_short_gets_more_room_not_a_correction():
    cut = AIMessage(content='{"colour": "bl', response_metadata={"done_reason": "length"})
    model = Scripted(cut, '{"colour": "blue"}')

    ask_structured(model, ["q"], Answer, max_tokens=50)

    (first, first_kwargs), (second, second_kwargs) = model.calls
    assert second == first
    assert second_kwargs["max_tokens"] == 3 * first_kwargs["max_tokens"]


def test_two_bad_replies_raise_instead_of_guessing():
    with pytest.raises(BadReplyError, match="colour"):
        ask_structured(Scripted("{}", '{"color": "x"}'), ["q"], Answer, max_tokens=50)


# --------------------------------------------------------------- model families
@pytest.mark.parametrize(
    ("model_id", "family"),
    [
        ("ollama:gemma3:4b", "google"),
        ("ollama:qwen3-vl:4b-instruct", "qwen"),
        ("openai:qwen/qwen3-32b", "qwen"),
        ("openai:gpt-5-mini", "openai"),
        ("openai:somelab/their-model", "somelab"),
        ("ollama:something-new", "ollama"),
    ],
)
def test_family_is_who_trained_the_model(model_id, family):
    assert model_family(model_id) == family


def test_two_local_models_can_form_a_panel():
    assert len(distinct_families(["ollama:gemma3:4b", "ollama:qwen3-vl:4b"])) == 2
    assert len(distinct_families(["ollama:qwen3:8b", "openai:qwen/qwen3-32b"])) == 1


# --------------------------------------------------------------------- pictures
def _decode(part: dict):
    import base64
    import io

    from PIL import Image

    data = part["image_url"]["url"].split(",", 1)[1]
    return Image.open(io.BytesIO(base64.b64decode(data)))


def test_large_and_transparent_images_become_small_opaque_ones(tmp_path):
    from PIL import Image

    path = tmp_path / "logo.png"
    Image.new("RGBA", (3000, 1500), (255, 0, 0, 0)).save(path)

    view = look_at(path)
    picture = _decode(view.parts[0])

    assert view.medium == "image" and len(view.parts) == 1
    assert picture.size == (IMAGE_MAX_SIDE, IMAGE_MAX_SIDE // 2)
    assert min(picture.getpixel((5, 5))) > 250  # white, not black


def _write_clip(path):
    """Four seconds that brighten steadily."""
    import av
    from PIL import Image

    with av.open(str(path), "w") as out:
        stream = out.add_stream("mpeg4", rate=10)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        for i in range(40):
            shade = Image.new("RGB", (64, 48), (i * 6,) * 3)
            for packet in stream.encode(av.VideoFrame.from_image(shade)):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)


def test_a_clip_is_seen_as_frames_in_order(tmp_path):
    path = tmp_path / "clip.mp4"
    _write_clip(path)

    view = look_at(path)
    [part] = view.parts  # one picture: a local model needs a minute for each, however small
    sheet = _decode(part).convert("L")
    width, height = sheet.size
    corners = [(width // 4, height // 4), (width * 3 // 4, height // 4)]
    corners += [(x, height * 3 // 4) for x, _ in corners]
    brightness = [sheet.getpixel(corner) for corner in corners]

    assert (view.medium, view.frames) == ("video", FRAME_COUNT) and width < 2 * FRAME_MAX_SIDE + 9
    assert brightness == sorted(brightness) and brightness[-1] - brightness[0] > 100


def test_a_clip_filmed_upright_is_seen_upright(tmp_path, monkeypatch):
    """Phones store the frames lying down and by how much to turn them."""
    from PIL import Image

    from adh.llm import vision

    lying = Image.new("RGB", (64, 32), "black")
    lying.paste("white", (0, 0, 8, 32))  # the left edge; turned a quarter left, the bottom one

    class Frame:
        rotation = 90
        time = 0.0

        def to_image(self):
            return lying

    path = tmp_path / "phone.mp4"
    _write_clip(path)
    monkeypatch.setattr(vision, "_frame_at", lambda *_: Frame())

    [first, *_] = vision._video_frames(path)

    assert first.size == (32, 64)
    assert first.getpixel((16, 62)) == (255, 255, 255) and first.getpixel((16, 2)) == (0, 0, 0)


def test_the_prompt_says_that_a_sheet_of_frames_is_no_collage():
    """The rules call a collage unusable, and a clip is shown as one picture of four frames."""
    asked = dict(medium="video", topic="waves", language="en")

    assert "not a collage" in render_caption_prompt(**asked, frames=4)
    assert "not a collage" not in render_caption_prompt(**asked)


def test_a_file_that_is_not_media_is_unreadable(tmp_path):
    path = tmp_path / "x.png"
    path.write_bytes(b"<html>404</html>")

    with pytest.raises(UnreadableMediaError):
        look_at(path)


def test_a_picture_too_large_to_open_is_unreadable(tmp_path, monkeypatch):
    """Pillow's refusal is an error of its own, and ended the build when a judge met it."""
    from PIL import Image

    path = tmp_path / "panorama.png"
    Image.new("RGB", (640, 480)).save(path)
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 1000)

    with pytest.raises(UnreadableMediaError, match="decompression bomb"):
        look_at(path)


# ------------------------------------------------------------------ caption jury
@pytest.fixture
def photo(tmp_path):
    from PIL import Image

    path = tmp_path / "photo.png"
    Image.new("RGB", (32, 32), "green").save(path)
    return str(path)


def _panel(monkeypatch, **judges) -> LlmJuryPanel:
    monkeypatch.setattr("adh.llm.build_chat_model", lambda model_id, **_: judges[model_id])
    monkeypatch.setattr(jury, "_sleep", lambda seconds: None)
    return LlmJuryPanel(models=tuple(judges))


def _check(panel, photo):
    return panel.evaluate(
        input="Describe this image.",
        output="A green square.",
        rubric="",
        dimensions=CAPTION_DIMENSIONS,
        media_path=photo,
    )


def _verdict(correctness, errors="none") -> str:
    return json.dumps(
        {"errors": errors, "correctness": correctness, "completeness": 5, "clarity": 5}
    )


def test_the_judge_is_shown_the_picture(monkeypatch, photo):
    judge = Scripted(_verdict(5))

    _check(_panel(monkeypatch, a=judge), photo)

    [message] = judge.calls[0][0]
    assert message.content[0]["type"] == "image_url"
    assert "A green square." in message.content[-1]["text"]


def test_one_judge_seeing_a_wrong_detail_vetoes_the_caption(monkeypatch, photo):
    panel = _panel(
        monkeypatch, a=Scripted(_verdict(5)), b=Scripted(_verdict(2, "the square is red"))
    )

    result = _check(panel, photo)

    assert result.overall > 3.5  # the average alone would have let it through
    assert "the square is red" in result.objections[0]


def test_a_crashed_model_process_is_retried_not_scored_zero(monkeypatch, photo):
    judge = Scripted(ProviderError("unexpected EOF", status_code=-1), _verdict(5))

    result = _check(_panel(monkeypatch, a=judge), photo)

    assert result.scores["correctness"] == 5


def test_a_record_is_not_decided_by_part_of_the_panel(monkeypatch, photo):
    down = Scripted(*[ProviderError(status_code=503)] * 3)

    with pytest.raises(ModelUnavailableError):
        _check(_panel(monkeypatch, a=Scripted(_verdict(5)), b=down), photo)


def test_calls_that_never_reach_a_judge_are_not_a_rejection(monkeypatch, photo):
    broken = Scripted(TypeError("bad adapter"))

    with pytest.raises(ModelUnavailableError, match="bad adapter"):
        _check(_panel(monkeypatch, a=broken), photo)


def test_a_judge_that_only_babbles_does_reject(monkeypatch, photo):
    result = _check(_panel(monkeypatch, a=Scripted(*["lovely picture"] * 2)), photo)

    assert result.overall == 0


def test_one_judge_cannot_approve_alone(monkeypatch, photo):
    """It could, when the other one's reply was cut off."""
    cut_off = Scripted(*['{"errors": "none", "corr'] * 2)

    result = _check(_panel(monkeypatch, a=Scripted(_verdict(5)), b=cut_off), photo)

    assert result.objections == ("b gave no usable verdict",)


def test_a_judge_is_asked_again_for_a_usable_reply(monkeypatch, photo):
    judge = Scripted("lovely picture", _verdict(5))

    assert _check(_panel(monkeypatch, a=judge), photo).objections == ()


# --------------------------------------------------------------------- text jury
QUESTION = "What does list.sort() return?"


def _ask(panel, dimensions=("helpfulness", "truthfulness"), **evidence):
    return panel.evaluate(
        input=QUESTION,
        output="A new sorted list.",
        rubric="",
        dimensions=dimensions,
        **evidence,
    )


def _grades(*wrong: str, **scores) -> str:
    """A judge's reply that marks one statement right and those in ``wrong`` wrong."""
    checks = [{"claim": "It sorts.", "fact": "It does.", "verdict": "right"}]
    checks += [{"claim": claim, "fact": "It returns None.", "verdict": "wrong"} for claim in wrong]
    return json.dumps({"checks": checks, **scores})


def _prompts(judge) -> list[str]:
    return [messages[-1].content for messages, *_ in judge.calls]


def test_a_well_written_wrong_answer_is_rejected(monkeypatch):
    """Even by a judge that marks a statement wrong and then scores as if it had not."""
    panel = _panel(
        monkeypatch,
        a=Scripted("It returns None.", _grades(helpfulness=5, truthfulness=5)),
        b=Scripted("None.", _grades("Returns a new list", helpfulness=5, truthfulness=4)),
    )

    result = _ask(panel)

    assert result.overall > 3.5
    assert result.objections == ('b: "Returns a new list" is wrong: It returns None.',)


def test_a_rejected_record_costs_no_further_calls(monkeypatch):
    first = Scripted("None.", _grades("Returns a new list", helpfulness=5, truthfulness=4))
    second = Scripted()

    result = _ask(_panel(monkeypatch, a=first, b=second))

    assert result.objections and result.models == ("a",) and not second.calls
    # nor is it read again in the other order
    judge = Scripted("None.", _grades("Returns a new list", helpfulness=5, truthfulness=4))
    assert _ask(jury.SwapConsistencyPanel(_panel(monkeypatch, a=judge))).objections
    assert len(judge.calls) == 2


def test_a_low_accuracy_score_is_enough_to_reject(monkeypatch):
    judge = Scripted("None.", _grades(helpfulness=5, truthfulness=3))

    result = _ask(_panel(monkeypatch, a=judge))

    assert result.objections == ("a scored truthfulness 3: no reason given",)


def test_the_judge_checks_statements_only_where_accuracy_is_graded(monkeypatch):
    """A story may state what is not true."""
    judge = Scripted("None.", _grades(truthfulness=5), _grades("Dragons fly", vividness=5))
    panel = _panel(monkeypatch, a=judge)

    _ask(panel, dimensions=("truthfulness",))
    story = _ask(panel, dimensions=("vividness",))

    _own, factual, vivid = _prompts(judge)
    assert "statement by statement" in factual and "statement by statement" not in vivid
    assert story.objections == ()


def test_a_judge_answers_before_it_sees_the_response(monkeypatch):
    """Shown a false answer first, a small judge adopts it (measured on gemma3:4b)."""
    judge = Scripted("It returns None.", _grades(helpfulness=5, truthfulness=5))

    _ask(_panel(monkeypatch, a=judge))

    alone, graded = _prompts(judge)
    assert QUESTION in alone and "A new sorted list." not in alone
    assert "<own_answer>\nIt returns None.\n</own_answer>" in graded


@pytest.mark.parametrize("evidence", [{"source": "sort() sorts in place."}, {"reference": "None"}])
def test_evidence_takes_the_place_of_the_judges_memory(monkeypatch, evidence):
    judge = Scripted(_grades(helpfulness=5, truthfulness=5))

    _ask(_panel(monkeypatch, a=judge), **evidence)

    first = _prompts(judge)[0]  # the grading itself; nothing was asked before it
    assert next(iter(evidence.values())) in first and "Grade the RESPONSE" in first


DATASET = "Questions and answers about how Roman aqueducts were built."
OFF_TOPIC = json.dumps({"about": "aqueducts in Costa Rica", "belongs": "no"})
ON_TOPIC = json.dumps({"about": "the Aqua Appia", "belongs": "yes"})


@pytest.mark.parametrize(
    "a, b, expected",
    [
        (ON_TOPIC, ON_TOPIC, None),
        (ON_TOPIC, OFF_TOPIC, "b: off topic, about aqueducts in Costa Rica"),  # one is enough
        ("lovely question", ON_TOPIC, None),  # a reply that says nothing settles nothing
    ],
)
def test_judges_are_asked_whether_a_question_belongs(monkeypatch, a, b, expected):
    panel = _panel(monkeypatch, a=Scripted(a), b=Scripted(b))

    assert jury.SwapConsistencyPanel(panel).off_topic(DATASET, "How was it built?") == expected


EARLIER = ("How long was it?", "How did workers clean the deposits?")


@pytest.mark.parametrize(
    "reply, expected",
    [
        (
            '{"asks": "how deposits were removed", "same_as": 2}',
            f'b: asks the same as "{EARLIER[1]}"',
        ),
        ('{"asks": "who paid for it", "same_as": 0}', None),
        ('{"asks": "who paid for it", "same_as": 7}', None),
        ("lovely question", None),
    ],
)
def test_the_last_judge_is_asked_whether_a_question_was_asked_before(monkeypatch, reply, expected):
    first, last = Scripted("{}"), Scripted(reply)
    panel = jury.SwapConsistencyPanel(_panel(monkeypatch, a=first, b=last))

    assert panel.repeats("How were deposits removed?", EARLIER) == expected
    assert not _prompts(first) and "2. How did workers clean" in _prompts(last)[0]
    assert panel.repeats("How were deposits removed?", ()) is None
    assert len(_prompts(last)) == 1  # with nothing to compare, nothing is asked


def test_an_outage_does_not_make_a_question_fit(monkeypatch):
    panel = _panel(monkeypatch, a=Scripted(*[ConnectionError("refused")] * 3))

    with pytest.raises(ModelUnavailableError):
        panel.off_topic(DATASET, "How was it built?")


SOURCE = """The city's aqueducts and their dates of completion were:
  * 144-140 BC Aqua Marcia
  * 38-52 AD Aqua Claudia
At its tallest, the bridge of Segovia reaches a height of 28.5m (93ft 6in). The construction
used 20,400 blocks. By the early Imperial era, the aqueducts helped support a population of
over a million, and an extravagant water supply had become a fundamental part of Roman life."""


@pytest.mark.parametrize(
    "claim, quote",
    [
        # what gemma3:4b "quoted" from this source, word for word its own claim
        (
            "a channel that descended 35 meters over 180 meters using arches and siphons",
            "a channel that descended 35 meters over 180 meters using arches and siphons",
        ),
        ("It was praised for its elegance", "still admired for its durability and elegance"),
        ("It reaches 31 m", "At its tallest, the bridge of Segovia reaches a height"),
        ("It is a World Heritage Site", "not in the source"),
        ("It is a World Heritage Site", ""),
    ],
)
def test_support_that_the_source_does_not_contain_counts_as_none(monkeypatch, claim, quote):
    checks = [{"claim": claim, "fact": quote, "verdict": "right"}]
    judge = Scripted(
        json.dumps({"checks": checks, "helpfulness": 5, "truthfulness": 5}), _again("all of it")
    )

    result = _ask(_panel(monkeypatch, a=judge), source=SOURCE)

    assert result.objections == (f'a: "{claim}" is not in the source',)


@pytest.mark.parametrize("checks", [{}, {"checks": []}, {"checks": "all correct"}])
def test_top_marks_without_a_single_check_are_no_judgement(monkeypatch, checks):
    judge = Scripted(*[json.dumps({**checks, "helpfulness": 5, "truthfulness": 5})] * 2)

    result = _ask(_panel(monkeypatch, a=judge), source=SOURCE)

    assert (result.overall, result.models) == (0, ())


def test_a_statement_is_right_or_it_is_not(monkeypatch):
    checks = [{"claim": "It has 9 arches", "fact": "It has 167.", "verdict": "partly right"}]
    judge = Scripted("167.", json.dumps({"checks": checks, "helpfulness": 5, "truthfulness": 5}))

    [objection] = _ask(_panel(monkeypatch, a=judge)).objections

    assert "It has 167." in objection


def test_saying_that_there_is_no_quote_is_not_a_quote(monkeypatch):
    """It counted as one wherever the text happens to use the word "source"."""
    checks = [{"claim": "Nero built it", "fact": "Not in the source.", "verdict": "right"}]
    judge = Scripted(
        json.dumps({"checks": checks, "helpfulness": 5, "truthfulness": 5}),
        _again("all of it"),
    )

    result = _ask(_panel(monkeypatch, a=judge), source="Its source was a spring near Subiaco.")

    assert result.objections == ('a: "Nero built it" is not in the source',)


@pytest.mark.parametrize(
    "claim, quote",
    [
        ("It is 28.5 m high", "At its tallest, the bridge of Segovia reaches a height of 28.5m"),
        ("20400 blocks were used", "The construction used 20,400 blocks..."),
        # a slip in copying, and "1st" where the source has a word for it
        ("In the 1st century they fed a million", "aqueducts helped to support a population of"),
    ],
)
def test_support_copied_from_the_source_stands(monkeypatch, claim, quote):
    checks = [{"claim": claim, "fact": quote, "verdict": "right"}]
    judge = Scripted(json.dumps({"checks": checks, "helpfulness": 5, "truthfulness": 5}))

    assert _ask(_panel(monkeypatch, a=judge), source=SOURCE).objections == ()


CLAIM = "The bridge of Segovia is 28.5 m high"
DISPUTED = json.dumps(
    {
        "checks": [{"claim": CLAIM, "fact": "a height of 28.5m", "verdict": "wrong"}],
        "helpfulness": 5,
        "truthfulness": 2,
    }
)


def test_support_is_found_at_the_very_end_of_a_long_source(monkeypatch):
    source = "Water was scarce in the old town before anyone thought of building. " * 20
    checks = [{"claim": "It has 167 arches", "fact": "totalling 167 arches", "verdict": "right"}]
    judge = Scripted(json.dumps({"checks": checks, "helpfulness": 5, "truthfulness": 5}))

    result = _ask(_panel(monkeypatch, a=judge), source=source + "Totalling 167 arches.")

    assert result.objections == ()


def _again(missing: str = "nothing") -> str:
    """The reply when one disputed statement is looked at again."""
    return json.dumps({"missing": missing, "verdict": "right" if missing == "nothing" else "wrong"})


def test_an_objection_falls_when_another_judge_finds_the_words(monkeypatch):
    """gemma3:4b rejected true statements while quoting the sentence that proves them."""
    fine = {"claim": CLAIM, "fact": "reaches a height of 28.5m", "verdict": "right"}
    a = Scripted(DISPUTED)
    b = Scripted(
        _again(),
        json.dumps({"checks": [fine], "helpfulness": 5, "truthfulness": 5}),
    )

    result = _ask(_panel(monkeypatch, a=a, b=b), source=SOURCE)

    assert result.objections == () and result.models == ("a", "b")
    assert f"Statement: {CLAIM}" in _prompts(b)[0]


@pytest.mark.parametrize("on_second_thought, kept", [("nothing", True), ("the height", False)])
def test_the_last_judge_reviews_its_own_objections_too(monkeypatch, on_second_thought, kept):
    fine = {"claim": CLAIM, "fact": "reaches a height of 28.5m", "verdict": "right"}
    a = Scripted(json.dumps({"checks": [fine], "helpfulness": 5, "truthfulness": 5}))
    b = Scripted(DISPUTED, _again(on_second_thought))

    result = _ask(_panel(monkeypatch, a=a, b=b), source=SOURCE)

    assert (result.objections == ()) == kept and len(a.calls) == 1


@pytest.mark.parametrize(
    "second_opinion",
    [
        _again("that it is 28.5 m high"),
        "I agree with it.",
        json.dumps({"missing": "nothing"}),
        json.dumps({"checks": [{"n": 1, "fact": "a height of 28.5m", "verdict": "right"}]}),
    ],
)
def test_an_objection_stands_unless_it_is_clearly_taken_back(monkeypatch, second_opinion):
    panel = _panel(monkeypatch, a=Scripted(DISPUTED), b=Scripted(second_opinion))

    [objection] = _ask(panel, source=SOURCE).objections

    assert CLAIM in objection


def test_a_figure_that_the_source_does_not_give_is_not_in_it_after_all(monkeypatch):
    panel = _panel(monkeypatch, a=Scripted(*[_again()] * 2))
    said, not_said = "It used 20,400 blocks.", "It used 20,500 blocks."

    assert panel._upheld({said: "a", not_said: "b"}, SOURCE) == {not_said: "b"}


def test_each_disputed_statement_is_looked_at_alone_and_beside_what_is_nearest(monkeypatch):
    """Next to an invented statement a true one was called wrong, and in a long passage as well."""
    source = " ".join(
        [
            *(f"The city had a market in quarter {word}." for word in "abcdefgh"),
            "The groma, a simple tool, was later displaced by the dioptra.",
            *(f"The harbour had a tower on pier {word}." for word in "abcdefgh"),
        ]
    )
    true, invented = "The dioptra took the place of the groma.", "Nero invented the harbour tower."
    judge = Scripted(_again(), _again("that Nero did"))

    left = _panel(monkeypatch, a=judge)._upheld({true: "a", invented: "b"}, source)

    first, second = _prompts(judge)
    assert left == {invented: "b"}
    assert "displaced by the dioptra" in first and first.count(" had a ") == 4
    assert invented not in first and true not in second


@pytest.mark.parametrize("statement", ["渡槽把水引到城里。", "Something else entirely."])
def test_with_nothing_to_compare_the_whole_source_is_shown(statement):
    source = "\n".join(f"第{n}条渡槽很长。" for n in range(9))

    assert jury._nearest(source, statement) == source


HEIGHT = "The bridge of Segovia reaches a height of 28.5 m."
BLOCKS = "Nero mandated the use of 20,400 blocks for it."
SCORES = {"helpfulness": 5, "truthfulness": 5}


def _looked_up(*checks: tuple[str, str]) -> str:
    return json.dumps(
        {"checks": [{"n": n, "fact": f, "verdict": v} for n, (f, v) in enumerate(checks, 1)]}
    )


def _grade(panel, output=f"{HEIGHT} {BLOCKS}", **kwargs):
    return panel.evaluate(
        input="How tall is it?",
        output=output,
        rubric="",
        dimensions=tuple(SCORES),
        source=SOURCE,
        **kwargs,
    )


def test_a_sentence_the_source_does_not_say_ends_it_before_the_grading(monkeypatch):
    """Grading a whole answer, both judges passed "mandated" where the source had "were built"."""
    a = Scripted()
    b = Scripted(
        _looked_up(("used 20,400 blocks", "wrong"), ("reaches a height of 28.5m", "right")),
        _again("that Nero mandated it"),
    )

    result = _grade(_panel(monkeypatch, a=a, b=b), output=f"{BLOCKS} {HEIGHT}")

    assert result.objections == (f'b: "{BLOCKS}" is not in the source',)
    assert a.calls == [] and BLOCKS in _prompts(b)[1] and HEIGHT not in _prompts(b)[1]


def test_an_ending_without_support_is_cut_and_the_rest_graded(monkeypatch):
    """Small writers close with what it all meant; whole records were lost to that."""
    ending = "This showed the world the greatness of Rome."
    check = {"claim": "It is 28.5 m high", "fact": "a height of 28.5m", "verdict": "right"}
    a = Scripted(*[json.dumps({"checks": [check], **SCORES})] * 2)
    b = Scripted(
        _looked_up(
            ("reaches a height of 28.5m", "right"),
            ("used 20,400 blocks", "right"),
            ("not in the source", "wrong"),
        ),
        _again("that it showed the greatness of Rome"),
        *[json.dumps({"reasoning": "Clear.", **SCORES})] * 2,
    )
    panel = jury.SwapConsistencyPanel(_panel(monkeypatch, a=a, b=b))

    result = _grade(panel, output=f"{HEIGHT} {BLOCKS} {ending}")

    assert result.objections == () and result.models == ("a", "b")
    assert result.shortened == f"{HEIGHT} {BLOCKS}"
    graded = _prompts(a) + _prompts(b)[2:]
    assert len(graded) == 4 and not [p for p in graded if ending in p]


@pytest.mark.parametrize(
    "text, unsupported, rest",
    [
        (
            f"{HEIGHT}\n\n{BLOCKS} It was grand and famous.",
            ["It was grand and famous."],
            f"{HEIGHT}\n\n{BLOCKS}",
        ),
        (f"{HEIGHT} {BLOCKS}", [HEIGHT], None),  # what follows may lean on it
        (f"{HEIGHT} {BLOCKS}", [HEIGHT, BLOCKS], None),
        (f"It was high and wide. {HEIGHT} {BLOCKS}", [HEIGHT, BLOCKS], None),  # too little is left
        (f"{HEIGHT} {BLOCKS}\n```\nx = 1\n```", [BLOCKS], None),  # the code would go as well
    ],
)
def test_only_the_ending_of_an_answer_is_cut(text, unsupported, rest):
    assert jury._without_ending(text, unsupported) == rest


def test_checked_sentences_are_not_checked_again_while_grading(monkeypatch):
    both = _looked_up(("reaches a height of 28.5m", "right"), ("used 20,400 blocks", "right"))
    a_check = {"claim": "It is 28.5 m high", "fact": "a height of 28.5m", "verdict": "right"}
    a = Scripted(*[json.dumps({"checks": [a_check], **SCORES})] * 2)
    b = Scripted(both, *[json.dumps({"reasoning": "Clear.", **SCORES})] * 2)

    result = _grade(jury.SwapConsistencyPanel(_panel(monkeypatch, a=a, b=b)))

    assert result.objections == () and result.models == ("a", "b")
    assert len(b.calls) == 3 and "`checks`" not in _prompts(b)[1]  # looked up once, graded twice
    assert "`checks`" in _prompts(a)[0]


def test_without_an_answer_about_the_sentences_the_judge_checks_while_grading(monkeypatch):
    checks = [{"claim": "Nero did it", "fact": "not in the source", "verdict": "wrong"}]
    judge = Scripted("Hm.", json.dumps({"checks": checks, **SCORES}), "Hm.")

    result = _grade(_panel(monkeypatch, a=judge))

    assert "Nero did it" in result.objections[0]


@pytest.mark.parametrize(
    "text, expected",
    [
        (f"{HEIGHT} {BLOCKS}", [HEIGHT, BLOCKS]),
        (
            "The owner, M. Licinius Crassus, refused it. It left St. Peter c. 312 BC, near Rome.",
            [
                "The owner, M. Licinius Crassus, refused it.",
                "It left St. Peter c. 312 BC, near Rome.",
            ],
        ),
        ("## Steps\nThe water is led into a tank.", ["## Steps The water is led into a tank."]),
        ("Call the function like this.\n```python\nx = 1\n```", ["Call the function like this."]),
        ("```python\nx = build(1, 2, 3, 4)\n```", []),
        (
            "रोमन लोग पानी को नहरों से लाते थे। यह पानी शहर के फव्वारों में जाता था।",
            ["रोमन लोग पानी को नहरों से लाते थे।", "यह पानी शहर के फव्वारों में जाता था।"],
        ),
    ],
)
def test_an_answer_is_taken_apart_into_its_sentences(text, expected):
    assert jury._sentences(text) == expected


def test_a_long_answer_is_checked_to_its_end():
    sentences = jury._sentences(" ".join(f"This is the statement number {n}." for n in range(20)))

    assert len(sentences) == 8 and sentences[-1].endswith("number 19.")


def test_style_only_rubrics_need_no_answer_of_the_judges_own(monkeypatch):
    judge = Scripted(_grades(vividness=5))

    assert _ask(_panel(monkeypatch, a=judge), dimensions=("vividness",)).overall == 5


def test_judging_in_both_orders_asks_for_the_own_answer_once(monkeypatch):
    grades = _grades(helpfulness=5, truthfulness=5)
    judge = Scripted("It returns None.", grades, grades, "About tuples.", grades)
    panel = _panel(monkeypatch, a=judge)

    jury.SwapConsistencyPanel(panel).evaluate(
        input=QUESTION, output="None.", rubric="", dimensions=("helpfulness", "truthfulness")
    )
    panel.evaluate(input="And tuples?", output="x", rubric="", dimensions=("truthfulness",))

    assert len(judge.calls) == 5
    assert "About tuples." in _prompts(judge)[-1]
