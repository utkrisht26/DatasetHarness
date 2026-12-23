"""LLM-as-jury (OUTLINE §2.3 step 8) — the Tier-2/3 graded oracle.

Soft-verifiable quality has no deterministic oracle, so it is graded by a jury with
the bias mitigations the contract mandates: a **panel of disjoint model families**
(PoLL — cheaper *and* less biased than one big judge), **length-controlled** rubric
scoring (judges are told not to reward verbosity), **position-swap** scoring (every
item is graded in both presentation orders and averaged — RESEARCH.md measures GPT-4
at ~65% order-consistency), and reference-guided scoring where a gold exists. The
panel returns per-dimension scores; the router thresholds their mean against
``judge_config.min_score``.

Implementations, same seam as everywhere else: :class:`HeuristicJudge` scores
deterministically offline; :class:`LlmJuryPanel` runs the real models and meters
them; :class:`SwapConsistencyPanel` wraps any panel to cancel position bias.

A caption is graded against the asset itself: the judges are shown the picture, and one
judge that finds a false statement is enough to reject. Averaging would let a lenient
judge (often the model that wrote the caption) outvote the one that saw the mistake.

A judge that is *down* is not a judge that says no. When an outage leaves the panel
without a verdict, :class:`~adh.llm.ModelUnavailableError` is raised so the caller keeps
the record's seed for later instead of recording a rejection.
"""

from __future__ import annotations

import inspect
import json
import logging
import math
import re
import time
from collections import Counter
from collections.abc import Collection
from dataclasses import dataclass, field
from itertools import takewhile
from typing import Protocol, runtime_checkable

from adh.contract import is_media_modality
from adh.llm import (
    ModelUnavailableError,
    Outage,
    UsageTracker,
    as_unavailable,
    is_refused_request,
)
from adh.llm.prompts import (
    JUDGE_DEFAULT_RUBRIC,
    JUDGE_BELONGS,
    JUDGE_OWN_ANSWER,
    JUDGE_REPEATS,
    JUDGE_MISSING,
    JUDGE_SENTENCES,
    MAX_CHECKS,
    render_caption_check,
    render_judge_prompt,
    render_judge_system,
)
from adh.llm.structured import message_text, schema_kwargs

logger = logging.getLogger(__name__)

DEFAULT_DIMENSIONS = ("helpfulness", "correctness", "clarity")
DEFAULT_RUBRIC = JUDGE_DEFAULT_RUBRIC
_WORD_RE = re.compile(r"[a-z0-9]+")
# Not after "M." or "St.", and not where the text goes on in lower case or with a figure.
_SENTENCE_END_RE = re.compile(
    r"(?<=[.!?])(?<!\s[A-Z]\.)(?<!\s[A-Z][a-z]\.)\s+(?=[^\W\da-z_])|(?<=[。！？।])\s*|\n+"
)
_CODE_BLOCK_RE = re.compile(r"```.*?(?:```|$)", re.DOTALL)
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_MAX_TOKENS = 700
_MAX_SENTENCES = 8  # what a reply of that length can go through
_MIN_REST = 0.5  # of an answer, for it to be graded without its ending
_MIN_SENTENCE = 15  # letters and digits; a heading is read with what follows it
# Looking up what a judge quotes: words of four letters or more, most of them close together.
_QUOTE_WORD_RE = re.compile(r"[^\W\d_]{4,}")
_NO_QUOTE = "not in the source"  # what the prompts ask for where there is nothing to copy
_QUOTE_WINDOW = 100
_QUOTE_SHARE = 0.6
# The sentences of the source that a disputed statement is held against.
_NEAREST = 5
_NEAR_WORD_RE = re.compile(r"[^\W_]{3,}")
_ANY_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")
_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?(?!\d|st\b|nd\b|rd\b|th\b)")  # "1st" may be "first"
_THOUSANDS_RE = re.compile(r"(?<=\d),(?=\d{3}\b)")
# A judge that scores one of these dimensions below the floor, or calls a statement wrong,
# doubts something the record states, and one such judge is enough. The average would hide
# it: 2, 5, 5, 5 makes 4.25.
ACCURACY_DIMENSIONS = frozenset({"accuracy", "correctness", "factuality", "truthfulness"})
ACCURACY_FLOOR = 4.0
_OWN_ANSWER_TOKENS = 250
_SHORT_TOKENS = 80
_CALL_ATTEMPTS = 3
_REPLY_ATTEMPTS = 2
_RETRY_BACKOFF_SECONDS = (1.0, 4.0)
_sleep = time.sleep  # indirection so tests can fast-forward the backoff


@dataclass(frozen=True)
class PanelResult:
    scores: dict[str, float]  # per-dimension mean across the panel
    models: tuple[str, ...]
    # Reasons to reject whatever the mean says, e.g. a false statement one judge found.
    objections: tuple[str, ...] = ()
    # What was graded, when it is less than the output: its ending had no support in the source.
    shortened: str | None = None

    @property
    def overall(self) -> float:
        return round(sum(self.scores.values()) / len(self.scores), 3) if self.scores else 0.0


@runtime_checkable
class JudgePanel(Protocol):
    def evaluate(
        self,
        *,
        input: str,
        output: str,
        rubric: str,
        dimensions: tuple[str, ...],
        reference: str | None = None,
    ) -> PanelResult:
        """Score one input/output pair across ``dimensions`` on a 0–5 scale.

        ``reference`` is the gold answer when the candidate carries one — judges are
        expected to grade correctness against it rather than vibes; ``None`` (the
        default) keeps reference-free calls protocol-compatible.
        """
        ...


# --------------------------------------------------------------------- heuristic
@dataclass
class HeuristicJudge:
    """Deterministic offline jury — length-adequacy + input relevance + structure."""

    model_id: str = "heuristic:judge"

    def evaluate(
        self,
        *,
        input: str,
        output: str,
        rubric: str,
        dimensions: tuple[str, ...],
        reference: str | None = None,
    ) -> PanelResult:
        """Deterministically score the output; ``reference`` is accepted but unused.

        The heuristic scorer is slot- and reference-agnostic by design — no position
        bias to swap away and no ground truth to consult — so accepting the kwarg is
        pure protocol compatibility and the scoring behavior never changes.
        """
        in_words = set(_WORD_RE.findall(input.lower()))
        out_words = _WORD_RE.findall(output.lower())
        out_set = set(out_words)
        n = len(out_words)

        # relevance: how much of the input's vocabulary the answer engages with
        relevance = (len(in_words & out_set) / len(in_words)) if in_words else 0.5
        # length adequacy: a broad plateau (12–400 words), penalize extremes only
        if n < 4:
            length = 0.2
        elif n < 12:
            length = 0.6
        elif n <= 400:
            length = 1.0
        else:
            length = 0.7
        # clarity: lexical variety (not one word repeated)
        variety = (len(out_set) / n) if n else 0.0

        helpfulness = 5.0 * (0.6 * length + 0.4 * relevance)
        correctness = 5.0 * (0.5 * relevance + 0.5 * min(length + 0.2, 1.0))
        clarity = 5.0 * (0.5 * length + 0.5 * min(variety * 1.5, 1.0))
        raw = {"helpfulness": helpfulness, "correctness": correctness, "clarity": clarity}
        scores = {d: round(min(5.0, max(0.0, raw.get(d, helpfulness))), 3) for d in dimensions}
        return PanelResult(scores=scores, models=(self.model_id,))


# --------------------------------------------------------------------- llm panel
@dataclass
class LlmJuryPanel:
    """Live PoLL panel over ≥2 disjoint model families (the ``agents`` extra)."""

    models: tuple[str, ...]
    usage: UsageTracker | None = None
    _judges: dict = field(default_factory=dict, init=False)
    _own_answers: dict[tuple[str, str], str] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        from adh.llm import build_chat_model

        for model_id in self.models:
            self._judges[model_id] = build_chat_model(model_id, temperature=0.0)

    def evaluate(
        self,
        *,
        input: str,
        output: str,
        rubric: str,
        dimensions: tuple[str, ...],
        reference: str | None = None,
        response_first: bool = False,
        media_path: str | None = None,
        source: str | None = None,
    ) -> PanelResult:
        # A caption is checked against its picture and a grounded answer against its source.
        # With neither, each judge first answers the question without seeing the response.
        unaided = media_path is None and not reference and not source
        accuracy = not ACCURACY_DIMENSIONS.isdisjoint(dimensions)
        ask_first = unaided and accuracy
        checked: str | None = None  # the judge that has checked each sentence with the source
        shortened: str | None = None
        if source and accuracy and media_path is None:
            # Asked once, also when the grading is done twice.
            false = {} if response_first else self._unsupported(output, source)
            checked = self.models[-1] if false is not None else None
            if false:
                shortened = _without_ending(output, false.keys())
                if shortened is None:
                    return PanelResult(
                        scores={d: 0.0 for d in dimensions},
                        models=(checked,),
                        objections=tuple(f"{checked}: {why}" for why in false.values()),
                    )
                logger.info(
                    "%s cut the ending of an answer: %s", checked, "; ".join(false.values())
                )
                output = shortened
        if media_path is not None:
            messages = _caption_messages(output, dimensions, media_path)

        def messages_for(model_id: str, model) -> list:
            if media_path is not None:
                return messages
            prompt = render_judge_prompt(
                input,
                output,
                dimensions,
                reference=reference,
                source=source,
                own_answer=self._own_answer(model_id, model, input) if ask_first else None,
                response_first=response_first,
                check_statements=accuracy,
                sentences_checked=model_id == checked,
            )
            return _with_rules(rubric, prompt)

        def note_of(model_id: str) -> str:
            """What the judge writes before it scores, in the words of its prompt."""
            if media_path is not None:
                return "errors"
            return "checks" if accuracy and model_id != checked else "reasoning"

        per_dim: dict[str, list[float]] = {d: [] for d in dimensions}
        used: list[str] = []
        objections: list[str] = []
        for model_id, model in self._judges.items():
            note = note_of(model_id)
            reply = self._grades(model_id, model, messages_for(model_id, model), note, dimensions)
            if reply is None:
                # The panel exists because one model family alone is not trusted, so the
                # others cannot approve a record by themselves.
                objections.append(f"{model_id} gave no usable verdict")
                break
            scores, payload = reply
            used.append(model_id)
            for d in dimensions:
                per_dim[d].append(scores[d])
            wrong = _wrong_statements(payload, source) if accuracy else {}
            upheld = self._upheld(wrong, source) if wrong and source else wrong
            objections.extend(f"{model_id}: {objection}" for objection in upheld.values())
            objections.extend(
                f"{model_id} scored {d} {scores[d]:g}: {_reason(payload, note)}"
                for d in dimensions
                if d in ACCURACY_DIMENSIONS and scores[d] < ACCURACY_FLOOR and not wrong
            )
            if objections:
                break  # the record is out, whatever the others would say
        mean = {d: round(sum(v) / len(v), 3) if v else 0.0 for d, v in per_dim.items()}
        return PanelResult(
            scores=mean, models=tuple(used), objections=tuple(objections), shortened=shortened
        )

    def _grades(
        self, model_id: str, model, messages: list, note: str, dimensions: tuple[str, ...]
    ) -> tuple[dict[str, float], dict] | None:
        """One judge's scores and whole reply; ``None`` when it says nothing usable, twice.

        A judge that cannot be asked at all raises: the record is then judged later.
        """
        for _ in range(_REPLY_ATTEMPTS):
            try:
                response = self._call(
                    model_id,
                    model,
                    messages,
                    schema=_verdict_schema(note, dimensions),
                    max_tokens=_MAX_TOKENS,
                )
            except ModelUnavailableError:
                raise
            except Exception as exc:
                if not is_refused_request(exc):
                    raise ModelUnavailableError(f"{model_id} could not be asked: {exc}") from exc
                logger.warning("judge %s refused to look at a record: %s", model_id, exc)
                return None
            text = message_text(response)
            reply = _parse_reply(text, dimensions)
            # Marks for accuracy with no statement looked at are a failed reply as well.
            if reply is not None and (note != "checks" or _checks(reply[1])):
                return reply
            logger.warning(
                "judge %s: reply had no JSON object with all of %s; reply head: %.200r",
                model_id,
                [*(["checks"] if note == "checks" else []), *dimensions],
                text[:200],
            )
        return None

    def _unsupported(self, output: str, source: str) -> dict[str, str] | None:
        """Sentence -> objection, for those of ``output`` that the source does not say.

        ``None`` if that was not found out; the judge then checks while it grades, as others do.
        """
        sentences = _sentences(output)
        said = self._found_in(source, sentences) if sentences else None
        if said is None:
            return None
        doubtful = {
            s: f'"{s}" is not in the source' for n, s in enumerate(sentences) if n not in said
        }
        return self._upheld(doubtful, source) if doubtful else {}

    def _upheld(self, disputed: dict[str, str], source: str) -> dict[str, str]:
        """The objections that still stand when the source is read closely at that point.

        Each statement is looked at alone, with the few sentences of the source that are
        nearest to it: next to an invented one, a small judge called true ones wrong as well,
        and in a long passage it looked in the wrong place.
        """
        found = [claim for claim in disputed if self._says(_nearest(source, claim), claim)]
        found = [claim for claim in found if _figures_in(source, claim)]
        if found:
            logger.info("%s finds in the source after all: %s", self.models[-1], found)
        return {claim: why for claim, why in disputed.items() if claim not in found}

    def _says(self, source: str, statement: str) -> bool:
        """Whether the last judge finds nothing in ``statement`` that ``source`` does not say."""
        from langchain_core.messages import HumanMessage

        model_id, model = list(self._judges.items())[-1]
        prompt = JUDGE_MISSING.format(source=source, statement=statement)
        try:
            reply = self._call(
                model_id,
                model,
                [HumanMessage(content=prompt)],
                schema=_MISSING_SCHEMA,
                max_tokens=_MAX_TOKENS,
            )
        except ModelUnavailableError:
            raise
        except Exception as exc:  # noqa: BLE001 - the objection stands
            logger.warning("judge %s did not look at a statement again: %s", model_id, exc)
            return False
        return _verdict(_first_object(message_text(reply)) or {}) == "right"

    def _found_in(self, source: str, statements: list[str]) -> set[int] | None:
        """The positions of the statements that the source makes; ``None`` without an answer.

        The last judge looks for them, because judges differ. Asked about single statements,
        qwen3-vl:4b let none of ten invented ones through and found five of seven true ones;
        gemma3:4b let two invented ones of seven through.
        """
        from langchain_core.messages import HumanMessage

        model_id, model = list(self._judges.items())[-1]
        prompt = JUDGE_SENTENCES.format(
            source=source, statements="\n".join(f"{n}. {s}" for n, s in enumerate(statements, 1))
        )
        try:
            reply = self._call(
                model_id,
                model,
                [HumanMessage(content=prompt)],
                schema=_sentences_schema(len(statements)),
                max_tokens=_MAX_TOKENS,
            )
        except ModelUnavailableError:
            raise
        except Exception as exc:  # noqa: BLE001 - unanswered
            logger.warning("judge %s did not look up statements: %s", model_id, exc)
            return None
        checks = _checks(_first_object(message_text(reply)) or {})
        found = set()
        for check in checks:
            n = check.get("n")
            if isinstance(n, int) and 0 < n <= len(statements) and _verdict(check) == "right":
                if _backed_by(source, statements[n - 1], str(check.get("fact", ""))):
                    found.add(n - 1)
        return found if checks else None

    def off_topic(self, dataset: str, question: str) -> str | None:
        """Why ``question`` has no place in a dataset described as ``dataset``, if a judge says so.

        A reply that cannot be read settles nothing: the question then counts as fitting.
        """
        prompt = JUDGE_BELONGS.format(dataset=dataset, question=question)
        for model_id in self._judges:
            said = self._short_answer(model_id, prompt, _BELONGS_SCHEMA)
            if str(said.get("belongs")).strip().lower() == "no":
                return f"{model_id}: off topic, about {said.get('about') or 'something else'}"
        return None

    def repeats(self, question: str, earlier: tuple[str, ...]) -> str | None:
        """Which of the ``earlier`` questions asks the same as ``question``, if any does.

        Only the last judge is asked, as with the statements of an answer. A reply that cannot
        be read settles nothing.
        """
        if not earlier:
            return None
        model_id = self.models[-1]
        listed = "\n".join(f"{n}. {text}" for n, text in enumerate(earlier, 1))
        prompt = JUDGE_REPEATS.format(earlier=listed, question=question)
        said = self._short_answer(model_id, prompt, _repeats_schema(len(earlier)))
        n = said.get("same_as")
        if isinstance(n, int) and 1 <= n <= len(earlier):
            return f'{model_id}: asks the same as "{earlier[n - 1]}"'
        return None

    def _short_answer(self, model_id: str, prompt: str, schema: dict) -> dict:
        """One judge's reply to a question about a question; empty if it cannot be read."""
        from langchain_core.messages import HumanMessage

        try:
            reply = self._call(
                model_id,
                self._judges[model_id],
                [HumanMessage(content=prompt)],
                schema=schema,
                max_tokens=_SHORT_TOKENS,
            )
        except ModelUnavailableError:
            raise
        except Exception as exc:  # noqa: BLE001 - as in evaluate, a flaky judge is passed over
            logger.warning("judge %s did not answer about a question: %s", model_id, exc)
            return {}
        return _first_object(message_text(reply)) or {}

    def _own_answer(self, model_id: str, model, question: str) -> str:
        """What this judge says to the question, asked once per question."""
        from langchain_core.messages import HumanMessage

        key = (model_id, question)
        if key not in self._own_answers:
            messages = [HumanMessage(content=JUDGE_OWN_ANSWER.format(input=question))]
            reply = self._call(model_id, model, messages, max_tokens=_OWN_ANSWER_TOKENS)
            if self._own_answers.keys().isdisjoint((m, question) for m in self.models):
                self._own_answers.clear()  # only the record at hand is judged twice
            self._own_answers[key] = _THINK_RE.sub("", message_text(reply)).strip()
        return self._own_answers[key]

    def _call(self, model_id: str, model, messages: list, *, max_tokens: int, schema=None):
        """One judge call; a passing outage is retried, a lasting one raises."""
        kwargs = schema_kwargs(model, schema or {"type": "string"})
        if kwargs:  # local model: also bound the reply
            kwargs = {**(kwargs if schema else {}), "max_tokens": max_tokens}
        for attempt in range(_CALL_ATTEMPTS):
            try:
                response = model.invoke(messages, **kwargs)
                break
            except Exception as exc:
                unavailable = as_unavailable(exc, model_id)
                if unavailable is None:
                    raise
                if unavailable.kind is Outage.PERMANENT or attempt == _CALL_ATTEMPTS - 1:
                    raise unavailable from exc
                _sleep(_RETRY_BACKOFF_SECONDS[min(attempt, len(_RETRY_BACKOFF_SECONDS) - 1)])
        if self.usage is not None:
            self.usage.add_message(response)
        return response


def _with_rules(rubric: str, prompt: str) -> list:
    from langchain_core.messages import HumanMessage, SystemMessage

    return [SystemMessage(content=render_judge_system(rubric)), HumanMessage(content=prompt)]


def _caption_messages(caption: str, dimensions: tuple[str, ...], media_path: str) -> list:
    from langchain_core.messages import HumanMessage

    from adh.llm.vision import look_at

    view = look_at(media_path)
    prompt = render_caption_check(caption, dimensions, medium=view.medium, frames=view.frames)
    return [HumanMessage(content=[*view.parts, {"type": "text", "text": prompt}])]


_BELONGS_SCHEMA = {
    "type": "object",
    "properties": {
        "about": {"type": "string", "maxLength": 100},
        "belongs": {"type": "string", "enum": ["yes", "no"]},
    },
    "required": ["about", "belongs"],
    "additionalProperties": False,
}

_MISSING_SCHEMA = {
    "type": "object",
    "properties": {
        "missing": {"type": "string", "maxLength": 200},
        "verdict": {"type": "string", "enum": ["right", "wrong"]},
    },
    "required": ["missing", "verdict"],
    "additionalProperties": False,
}

_CHECKS_SCHEMA = {
    "type": "array",
    "minItems": 1,
    "maxItems": MAX_CHECKS,
    "items": {
        "type": "object",
        "properties": {
            "claim": {"type": "string", "maxLength": 120},
            "fact": {"type": "string", "maxLength": 160},
            "verdict": {"type": "string", "enum": ["right", "wrong"]},
        },
        "required": ["claim", "fact", "verdict"],
        "additionalProperties": False,
    },
}


def _repeats_schema(n: int) -> dict:
    return {
        "type": "object",
        "properties": {
            "asks": {"type": "string", "maxLength": 100},
            "same_as": {"type": "integer", "minimum": 0, "maximum": n},
        },
        "required": ["asks", "same_as"],
        "additionalProperties": False,
    }


def _sentences_schema(n: int) -> dict:
    """One check for each of ``n`` statements; none may be left out."""
    check = {
        "type": "object",
        "properties": {
            "n": {"type": "integer"},
            "fact": {"type": "string", "maxLength": 160},
            "verdict": {"type": "string", "enum": ["right", "wrong"]},
        },
        "required": ["n", "fact", "verdict"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {"checks": {"type": "array", "minItems": n, "maxItems": n, "items": check}},
        "required": ["checks"],
        "additionalProperties": False,
    }


def _sentences(text: str) -> list[str]:
    """What ``text`` says, sentence by sentence and without its code blocks.

    At most ``_MAX_SENTENCES``; the last one then holds the rest.
    """
    sentences: list[str] = []
    short = ""
    for part in _SENTENCE_END_RE.split(_CODE_BLOCK_RE.sub("\n", text)):
        short = f"{short} {part.strip()}".strip()
        if sum(c.isalnum() for c in short) >= _MIN_SENTENCE:
            sentences.append(short)
            short = ""
    if short and sentences:
        sentences[-1] += f" {short}"
    head, rest = sentences[: _MAX_SENTENCES - 1], sentences[_MAX_SENTENCES - 1 :]
    return [*head, " ".join(rest)] if rest else head


def _without_ending(text: str, unsupported: Collection[str]) -> str | None:
    """``text`` up to its ``unsupported`` ending, or ``None`` where that is no way out.

    Small writers like to close with what it all meant ("This ensured clean water for the
    city"), which the source does not say. Up to there each sentence has been found in it. An
    unsupported sentence further up stays a reason to reject, because the next may lean on it.
    """
    sentences = _sentences(text)
    kept = list(takewhile(lambda s: s not in unsupported, sentences))
    ending = sentences[len(kept) :]
    if not kept or not ending or any(s not in unsupported for s in ending):
        return None
    start = text.find(ending[0])
    rest = text[: max(start, 0)].rstrip()
    if len(rest) < len(text) * _MIN_REST or _CODE_BLOCK_RE.search(text, start):
        return None
    return rest


def _checks(payload: dict) -> list[dict]:
    checks = payload.get("checks")
    return [c for c in checks if isinstance(c, dict)] if isinstance(checks, list) else []


def _verdict(check: dict) -> str:
    return str(check.get("verdict")).strip().lower()


def _wrong_statements(payload: dict, source: str | None = None) -> dict[str, str]:
    """Statement -> objection: those the judge marked wrong, and those it called right with
    words that the source does not contain."""
    found = {}
    for check in _checks(payload):
        claim, fact = str(check.get("claim", "")), str(check.get("fact", ""))
        if _verdict(check) != "right":  # "partly", from a model no schema holds to two words
            found[claim] = f'"{claim}" is wrong: {fact}'
        elif source and not _backed_by(source, claim, fact):
            found[claim] = f'"{claim}" is not in the source'
    return found


def _backed_by(source: str, claim: str, quote: str) -> bool:
    """Whether ``quote`` comes from ``source``, and the figures of ``claim`` do too.

    Asked to copy the words that support a claim, a small judge may copy the claim. This
    looks up the quote; what it means is for the judge to say.
    """
    if quote.strip(" .\"'").lower().startswith(_NO_QUOTE):
        return False  # even if the text has the word "source" in it, as any on springs does
    if not _figures_in(source, f"{claim} {quote}"):
        return False
    words = set(_QUOTE_WORD_RE.findall(_plain(quote)))
    if not words:
        return False
    text = _QUOTE_WORD_RE.findall(_plain(source))
    starts = range(0, len(text), _QUOTE_WINDOW // 4)
    best = max((len(words.intersection(text[i : i + _QUOTE_WINDOW])) for i in starts), default=0)
    return best / len(words) >= _QUOTE_SHARE


def _figures_in(source: str, text: str) -> bool:
    return set(_numbers(text)) <= set(_ANY_NUMBER_RE.findall(_plain(source)))


def _nearest(source: str, statement: str) -> str:
    """The few sentences of ``source`` with most in common with ``statement``, in their order.

    Rare words count for more. Where no words can be compared, as in Chinese, it is all of it.
    """
    parts = [p for p in _SENTENCE_END_RE.split(source) if p and _NEAR_WORD_RE.search(p)]
    words = [set(_NEAR_WORD_RE.findall(p.lower())) for p in parts]
    seen_in = Counter(w for found in words for w in found)
    wanted = set(_NEAR_WORD_RE.findall(statement.lower()))
    shared = [sum(math.log(1 + len(parts) / seen_in[w]) for w in wanted & found) for found in words]
    if len(parts) <= _NEAREST or not any(shared):
        return source
    best = sorted(range(len(parts)), key=lambda n: -shared[n])[:_NEAREST]
    return "\n".join(parts[n].strip() for n in sorted(best))


def _numbers(text: str) -> list[str]:
    return _NUMBER_RE.findall(_plain(text))


def _plain(text: str) -> str:
    return _THOUSANDS_RE.sub("", text.lower())


def _reason(payload: dict, note: str) -> str:
    said = payload.get(note)
    return (said.strip()[:200] if isinstance(said, str) else "") or "no reason given"


def _verdict_schema(note: str, dimensions: tuple[str, ...]) -> dict:
    """Reply schema: the judge names problems first, then scores with them in view."""
    return {
        "type": "object",
        "properties": {
            note: _CHECKS_SCHEMA if note == "checks" else {"type": "string"},
            **{d: {"type": "integer", "enum": [0, 1, 2, 3, 4, 5]} for d in dimensions},
        },
        "required": [note, *dimensions],
        "additionalProperties": False,
    }


# ------------------------------------------------------------------ position-swap
@dataclass(frozen=True)
class SwapConsistencyPanel:
    """Position-bias mitigation (PHASE0-CONTRACT §0.2 "position-swapped pairwise").

    Wraps any :class:`JudgePanel` and scores every item twice — once with the INPUT
    block shown before the RESPONSE block and once with the RESPONSE shown first —
    then returns the per-dimension mean. The roles never change: the response is
    always graded as the answer to the input; only where each block sits in the
    prompt moves. Averaging cancels a judge's preference for a prompt slot.

    The second pass needs an inner panel whose ``evaluate`` accepts
    ``response_first``; an inner panel without it is called once, since there is no
    second presentation to ask for. A pass that abstains (empty ``models``)
    contributes nothing to the average; if both abstain the wrapper abstains too.
    The deterministic :class:`HeuristicJudge` has no slot preference, so
    ``build_judge`` never wraps it.
    """

    inner: JudgePanel

    def off_topic(self, dataset: str, question: str) -> str | None:
        ask = getattr(self.inner, "off_topic", None)
        return ask(dataset, question) if ask is not None else None

    def repeats(self, question: str, earlier: tuple[str, ...]) -> str | None:
        ask = getattr(self.inner, "repeats", None)
        return ask(question, earlier) if ask is not None else None

    def evaluate(
        self,
        *,
        input: str,
        output: str,
        rubric: str,
        dimensions: tuple[str, ...],
        reference: str | None = None,
        source: str | None = None,
    ) -> PanelResult:
        kwargs = dict(
            input=input, output=output, rubric=rubric, dimensions=dimensions, reference=reference
        )
        if source and accepts_argument(self.inner.evaluate, "source"):
            kwargs["source"] = source
        passes = [self.inner.evaluate(**kwargs)]
        shortened = passes[0].shortened
        if shortened:
            kwargs["output"] = shortened
        if not passes[0].objections and accepts_argument(self.inner.evaluate, "response_first"):
            passes.append(self.inner.evaluate(**kwargs, response_first=True))
        models: list[str] = []
        for p in passes:
            for m in p.models:
                if m not in models:
                    models.append(m)
        scored = [p for p in passes if p.models]
        if not scored:
            return PanelResult(scores={d: 0.0 for d in dimensions}, models=())
        mean = {
            d: round(sum(p.scores.get(d, 0.0) for p in scored) / len(scored), 3) for d in dimensions
        }
        objections = tuple(dict.fromkeys(o for p in scored for o in p.objections))
        return PanelResult(
            scores=mean, models=tuple(models), objections=objections, shortened=shortened
        )


def accepts_argument(function, name: str) -> bool:
    """Whether ``function`` takes keyword ``name`` (panels opt in to the extras)."""
    try:
        params = inspect.signature(function).parameters
    except (TypeError, ValueError):
        return False
    return name in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


def _first_object(text: str) -> dict | None:
    """The first JSON object in a reply, whatever it holds."""
    reply = _parse_reply(text, ())
    return reply[1] if reply else None


def _parse_reply(text: str, dimensions: tuple[str, ...]) -> tuple[dict[str, float], dict] | None:
    """Scores from the first JSON object in ``text`` that carries every dimension,
    with that whole object.

    ``<think>`` blocks are stripped first. ``None`` (the judge's vote is dropped)
    when no object has all dimensions as numbers — a missing dimension is a failed
    reply, not a zero.
    """
    cleaned = _THINK_RE.sub("", text or "")
    decoder = json.JSONDecoder()
    for start in (i for i, ch in enumerate(cleaned) if ch == "{"):
        try:
            obj, _ = decoder.raw_decode(cleaned, start)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict) or not all(d in obj for d in dimensions):
            continue
        out: dict[str, float] = {}
        try:
            for d in dimensions:
                value = obj[d]
                if isinstance(value, bool):
                    raise TypeError(d)
                out[d] = min(5.0, max(0.0, float(value)))
        except (TypeError, ValueError):
            continue
        return out, obj
    return None


def build_judge(spec, *, usage: UsageTracker | None = None) -> JudgePanel:
    """The panel a job's configuration asks for; the heuristic only when it asks for none.

    Model selection is configuration, not code (Engine-A parity): the
    ``ADH_JUDGE_MODELS`` deployment override wins when set, else the spec's
    ``judge_config.models`` panel applies. A configured panel that cannot be built raises
    :class:`~adh.llm.ModelUnavailableError`: grading with a word-count formula instead
    would stamp records as judged when no judge saw them.

    Honors ``judge_config.position_swap`` (default True) for text jobs by wrapping the
    live panel in :class:`SwapConsistencyPanel`. Captions are checked against one picture,
    so there is no input/response order to swap.
    """
    cfg = getattr(spec, "judge_config", None)
    models = _configured_judge_models(cfg)
    if not models:
        return HeuristicJudge()
    try:
        panel = LlmJuryPanel(models=models, usage=usage)
    except Exception as exc:  # noqa: BLE001 - reported as one actionable error
        raise ModelUnavailableError(
            f"cannot build the judge panel {list(models)}: {exc}", kind=Outage.PERMANENT
        ) from exc
    swap = bool(getattr(cfg, "position_swap", False)) if cfg is not None else False
    if swap and not is_media_modality(getattr(spec, "modality", "text")):
        return SwapConsistencyPanel(panel)
    return panel


def _configured_judge_models(cfg) -> tuple[str, ...]:
    """Deployment panel (``ADH_JUDGE_MODELS``) first, else the spec's own."""
    from adh.contract.families import distinct_families
    from adh.settings import JUDGE_MODELS_ENV, get_settings

    env_ids = list(get_settings().judge_models)
    if not env_ids:
        return tuple(cfg.models) if cfg and cfg.models else ()
    families = distinct_families(env_ids)
    if len(families) < 2:
        logger.warning(
            "%s override lists <2 distinct model families (%s) — the PoLL "
            "disjoint-family guarantee is weakened for this deployment",
            JUDGE_MODELS_ENV,
            sorted(families),
        )
    logger.warning(
        "judge panel overridden by %s=%s (spec configured %s)",
        JUDGE_MODELS_ENV,
        ",".join(env_ids),
        list(cfg.models) if cfg and cfg.models else [],
    )
    return tuple(env_ids)
