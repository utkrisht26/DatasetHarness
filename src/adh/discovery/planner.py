"""Model-backed reasoning for discovery, in a handful of calls per job.

:class:`ModelPlanner` answers the :class:`~adh.llm.LLMProvider` questions with one chat
model:

* **one call plans the job**: every topic together with its search queries;
* **one call per batch of candidates** picks what is worth fetching from titles and
  snippets, replying with two short lists of numbers rather than a score per page. A
  local model writes a few tokens per second, so the length of the reply is the cost;
* **one short call** asks for fresh queries when a topic stays thin (re-discovery only).

Failures are reported, never papered over. An unusable model raises
:class:`~adh.llm.ModelUnavailableError`, and a plan that is not usable raises
:class:`PlanningError`: a word-splitting stand-in would send the whole run after the wrong
pages while looking like a success. Only a failed *batch judgement* has a fallback, because
the candidates are already on topic by search rank; its assessments say so in their notes.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Annotated, Any, TypeVar
from urllib.parse import urlsplit

from pydantic import BaseModel, BeforeValidator, Field, create_model

from adh.contract import is_media_modality
from adh.llm import (
    AspectDraft,
    BadReplyError,
    CandidateAssessment,
    CandidateText,
    HeuristicLLMProvider,
    ModelUnavailableError,
    Outage,
    UsageTracker,
    as_unavailable,
    ask_structured,
    topic_keywords,
)
from adh.llm.prompts import (
    render_judge_candidates_prompt,
    render_more_queries_prompt,
    render_plan_prompt,
)
from adh.search import JsonCache
from adh.settings import DISCOVERY_MODEL_ENV

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

_MEDIA_QUERIES = 2
_JUDGE_BATCH = 12  # more per call and a small model starts losing track of the numbers
_SNIPPET_CHARS = 240
_TOKENS_PER_ASPECT = 80
_JUDGE_TOKENS = 120
_QUERY_TOKENS = 80

GOOD = CandidateAssessment(shape_match=0.9, quality=0.8, est_yield=20, notes="model: good")
MAYBE = CandidateAssessment(shape_match=0.5, quality=0.5, est_yield=5, notes="model: maybe")
LEFT_OUT = CandidateAssessment(shape_match=0.0, quality=0.0, est_yield=0, notes="model: left out")


class PlanningError(RuntimeError):
    """The model answered but gave no usable research plan."""


def _clip(limit: int) -> BeforeValidator:
    """Shorten an over-long list or text instead of rejecting the whole reply."""
    return BeforeValidator(lambda v: v[:limit] if isinstance(v, (list, str)) else v)


def _text(limit: int) -> Any:
    return Annotated[str, _clip(limit), Field(min_length=2, max_length=limit)]


def _list(item: Any, *, most: int, least: int = 0) -> Any:
    return Annotated[list[item], _clip(most), Field(min_length=least, max_length=most)]


_Subject = Annotated[str, _clip(40), Field(max_length=40)]


class _TextAspect(BaseModel):
    topic: _text(80)
    keyword: _text(40)
    query: _text(80)
    question: _text(120)

    @property
    def queries(self) -> list[str]:
        return [self.query, self.question]


class _MediaAspect(BaseModel):
    topic: _text(60)
    queries: _list(_text(40), least=1, most=_MEDIA_QUERIES)
    keyword: None = Field(default=None, exclude=True)


class _Picks(BaseModel):
    good: _list(int, most=_JUDGE_BATCH)
    maybe: _list(int, most=_JUDGE_BATCH)


@dataclass
class ModelPlanner:
    """:class:`~adh.llm.LLMProvider` over a chat model, metered into ``usage``."""

    model_id: str
    usage: UsageTracker | None = None
    model: Any = None  # built from ``model_id`` on first use unless injected
    cache: JsonCache | None = None  # replies kept on disk, so a restarted run pays once
    _lexical: HeuristicLLMProvider = field(default_factory=HeuristicLLMProvider, repr=False)

    # ------------------------------------------------------------------ planning
    def decompose(
        self, goal: str, *, max_aspects: int = 6, modality: str = "text"
    ) -> list[AspectDraft]:
        media = is_media_modality(modality)
        item = _MediaAspect if media else _TextAspect
        topics = (_list(item, least=1, most=max_aspects), ...)
        plan_type = (
            create_model("ResearchPlan", aspects=topics)
            if media
            else create_model("ResearchPlan", subject=(_Subject, ...), aspects=topics)
        )
        prompt = render_plan_prompt(
            goal=goal,
            n=max_aspects,
            medium=modality.strip().lower() if media else None,
            queries=_MEDIA_QUERIES,
        )
        logger.info("%s plans the search (a local model may need a minute)", self.model_id)
        try:
            plan = self._ask(prompt, plan_type, max_tokens=_TOKENS_PER_ASPECT * max_aspects + 60)
        except BadReplyError as exc:
            raise PlanningError(f"{self.model_id} gave no usable research plan: {exc}") from exc
        subject = "" if media else _subject_of(goal, _tidy(plan.subject))
        drafts: dict[str, AspectDraft] = {}
        searched: set[tuple[str, ...]] = set()
        for aspect in plan.aspects:
            topic = _with_subject(_tidy(aspect.topic), subject, sep=": ")
            asked = (q for q in map(_tidy, aspect.queries) if q)
            queries = tuple(dict.fromkeys(_with_subject(q, subject) for q in asked))
            if not topic or not queries or _words(queries[0]) in searched:
                continue
            searched.add(_words(queries[0]))
            if topic.lower() in drafts:  # two topics by one name: the query tells them apart
                topic = queries[0]
            drafts[topic.lower()] = AspectDraft(
                topic=topic,
                rationale=f"planned by {self.model_id}",
                keywords=topic_keywords(" ".join((topic, aspect.keyword or "", queries[0]))),
                queries=queries,
                name=_tidy(aspect.keyword or ""),
            )
        if not drafts:
            raise PlanningError(f"{self.model_id} gave a research plan with no topics")
        return list(drafts.values())

    def queries(
        self,
        aspect: AspectDraft,
        *,
        n: int = 4,
        modality: str = "text",
        tried: Sequence[str] = (),
    ) -> list[str]:
        """Fresh queries for a thin topic; none when the model has nothing new to offer."""
        prompt = render_more_queries_prompt(
            topic=aspect.topic,
            tried=list(tried),
            n=min(n, 3),
            media=is_media_modality(modality),
        )
        reply_type = create_model("MoreQueries", queries=(_list(_text(80), most=min(n, 3)), ...))
        try:
            reply = self._ask(prompt, reply_type, max_tokens=_QUERY_TOKENS)
        except BadReplyError as exc:
            logger.warning("no fresh queries for %r: %s", aspect.topic, exc)
            return []
        old = {q.lower() for q in tried}
        return [q for q in dict.fromkeys(map(_tidy, reply.queries)) if q and q.lower() not in old]

    # ------------------------------------------------------------------ judging
    def assess_candidates(
        self, candidates: Sequence[CandidateText], *, goal: str, target_shape: str
    ) -> list[CandidateAssessment]:
        out: list[CandidateAssessment] = []
        for start in range(0, len(candidates), _JUDGE_BATCH):
            batch = candidates[start : start + _JUDGE_BATCH]
            out.extend(self._judge_batch(batch, goal=goal, target_shape=target_shape))
        return out

    def _judge_batch(
        self, batch: Sequence[CandidateText], *, goal: str, target_shape: str
    ) -> list[CandidateAssessment]:
        prompt = render_judge_candidates_prompt(
            goal=goal,
            topics=list(dict.fromkeys(c.aspect.topic for c in batch)),
            candidates=[
                (_tidy(c.title), _short_address(c.locator), _tidy(c.text)[:_SNIPPET_CHARS])
                for c in batch
            ],
        )
        try:
            picks = self._ask(prompt, _Picks, max_tokens=_JUDGE_TOKENS)
        except BadReplyError as exc:
            logger.warning("%s did not judge %d candidate(s): %s", self.model_id, len(batch), exc)
            return [
                replace(a, notes=f"not judged by the model; {a.notes}")
                for a in self._lexical.assess_candidates(
                    batch, goal=goal, target_shape=target_shape
                )
            ]
        good, maybe = set(picks.good), set(picks.maybe)
        return [
            GOOD if n in good else MAYBE if n in maybe else LEFT_OUT
            for n in range(1, len(batch) + 1)
        ]

    def assess_candidate(
        self, *, target_shape: str, keywords: tuple[str, ...], sample_text: str
    ) -> CandidateAssessment:
        """Media hits: word overlap only. Whoever captions the asset looks at its pixels."""
        return self._lexical.assess_candidate(
            target_shape=target_shape, keywords=keywords, sample_text=sample_text
        )

    def domain_is_model_known(self, aspect: AspectDraft) -> bool:
        """Always: asked only for jobs that allow synthesis, about topics with no source.

        A small model answers "yes" to this whatever the topic, so asking buys nothing.
        """
        return True

    # ------------------------------------------------------------------ the model
    def _chat_model(self) -> Any:
        if self.model is None:
            from adh.llm import build_chat_model

            try:
                self.model = build_chat_model(self.model_id, temperature=0)
            except Exception as exc:  # noqa: BLE001 - e.g. no API key; one actionable error
                raise ModelUnavailableError(
                    f"cannot use discovery model {self.model_id!r}: {exc} (choose another with "
                    f"{DISCOVERY_MODEL_ENV}, e.g. ollama:gemma3:4b, or pass --no-llm)",
                    model_id=self.model_id,
                    kind=Outage.PERMANENT,
                ) from exc
        return self.model

    def _ask(self, prompt: str, reply_type: type[T], *, max_tokens: int) -> T:
        """One structured call, answered from ``cache`` when it was asked before."""
        from langchain_core.messages import HumanMessage

        question = (self.model_id, reply_type.model_json_schema(), prompt)
        if self.cache and (known := self.cache.get(*question)) is not None:
            return reply_type.model_validate(known)
        try:
            reply, spent = ask_structured(
                self._chat_model(),
                [HumanMessage(content=prompt)],
                reply_type,
                max_tokens=max_tokens,
                usage=self.usage,
            )
        except BadReplyError:
            raise
        except Exception as exc:
            outage = as_unavailable(exc, self.model_id)
            if outage is None:
                raise
            raise outage from exc
        logger.info("%s: %s token(s)", reply_type.__name__.strip("_"), spent.total_tokens)
        if self.cache:
            self.cache.put(reply.model_dump(), *question)
        return reply


def _subject_of(goal: str, subject: str) -> str:
    """``subject`` if the goal uses its words, else nothing.

    Asked what all of "Python data structures: lists, dicts, sets and tuples" is about, a
    small model said "list operations", and every other topic became one about lists.
    """
    return subject if set(_words(subject)) <= set(_words(goal)) else ""


def _with_subject(text: str, subject: str, *, sep: str = " ") -> str:
    """``text`` with the words of ``subject`` it lacks in front.

    Small models plan "when to use declarative macros" for a job about Rust, which finds
    pages about every other language.
    """
    present = _words(text)
    missing = [word for word in subject.split() if _stem(word.lower()) not in present]
    return f"{' '.join(missing)}{sep}{text}" if missing and text else text


def _words(text: str) -> tuple[str, ...]:
    return tuple(_stem(word) for word in text.lower().split())


def _stem(word: str) -> str:
    return word.strip(".,;:?!\"'()").removesuffix("s")


def _tidy(text: str) -> str:
    return " ".join(text.split()).strip(" .,;:\"'")


def _short_address(locator: str) -> str:
    """Host and path: the query string costs tokens and says little about the page."""
    parts = urlsplit(locator)
    return f"{parts.netloc}{parts.path}"[:90] if parts.netloc else locator[:90]
