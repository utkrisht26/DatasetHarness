"""Reasoning port for the Source Discovery Agent.

Discovery is "the intelligent core" (OUTLINE §1.0) — a research loop over search and
registry APIs. The *loop* is the harness's contribution; the *reasoning steps* are a
port, backed by a chat model (:class:`adh.discovery.planner.ModelPlanner`) or by a
deterministic heuristic offline.

The port is shaped so that a model-backed provider needs only a handful of calls per job:
one plan carries every topic *with* its queries, and candidates are judged as a list. A
port that asked per topic and per page would need one call for each.

Keeping these steps behind a Protocol is what lets the whole discovery pipeline run and
be tested without a live model.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from adh.contract import is_media_modality

# Tokens that carry no topical signal — dropped when deriving keywords/aspects.
_STOPWORDS = frozenset(
    """
    a an the of for to and or with without on in into from by as is are be teach model
    data dataset datasets records record pairs pair patterns design how do does idiomatic
    advanced this that these those it its their our your build me want need about over
    """.split()
)
_SPLIT_RE = re.compile(r"[.;:\n]|(?:\b(?:and|plus|including|as well as|&)\b)", re.IGNORECASE)
_WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_+\-/.]*")


@dataclass(frozen=True)
class AspectDraft:
    """A sub-topic of the goal proposed by the reasoning step (pre-id-assignment)."""

    topic: str
    rationale: str
    keywords: tuple[str, ...]
    # Search queries planned together with the topic; empty means "ask queries()".
    queries: tuple[str, ...] = ()
    name: str = ""  # one or two words that name the topic, for registries that match names


@dataclass(frozen=True)
class CandidateText:
    """What is known about a candidate before fetching it."""

    aspect: AspectDraft  # the topic whose search found it
    title: str
    locator: str
    text: str  # search snippet or dataset card


@dataclass(frozen=True)
class CandidateAssessment:
    """How well a discovered candidate matches the target record shape + quality bar."""

    shape_match: float  # 0..1 — does it actually contain records of the target shape?
    quality: float  # 0..1 — signal/quality estimate from the sampled content
    est_yield: int  # estimated usable records this source can produce
    notes: str = ""


@runtime_checkable
class LLMProvider(Protocol):
    """The reasoning steps the discovery loop delegates.

    ``modality`` is the job's: an image or video job is searched for things a camera can
    show, so its topics and queries differ in kind from a text job's.
    """

    def decompose(
        self, goal: str, *, max_aspects: int = 6, modality: str = "text"
    ) -> list[AspectDraft]:
        """Break a plain-English goal into distinct aspects, ideally with their queries."""
        ...

    def queries(
        self,
        aspect: AspectDraft,
        *,
        n: int = 4,
        modality: str = "text",
        tried: Sequence[str] = (),
    ) -> list[str]:
        """Up to ``n`` search queries for one aspect that are not in ``tried``."""
        ...

    def assess_candidates(
        self, candidates: Sequence[CandidateText], *, goal: str, target_shape: str
    ) -> list[CandidateAssessment]:
        """Judge candidates before they are fetched; one assessment each, in order."""
        ...

    def assess_candidate(
        self, *, target_shape: str, keywords: tuple[str, ...], sample_text: str
    ) -> CandidateAssessment:
        """Judge one media hit from its title and tags; must be cheap (no model call)."""
        ...

    def domain_is_model_known(self, aspect: AspectDraft) -> bool:
        """Whether the model can synthesize this aspect with no external source."""
        ...


def topic_keywords(text: str, *, limit: int = 8) -> tuple[str, ...]:
    """The distinct topical words of ``text``, in order: the vocabulary BM25 matches on."""
    seen: list[str] = []
    for raw in _WORD_RE.findall(text.lower()):
        if raw in _STOPWORDS or len(raw) < 2:
            continue
        if raw not in seen:
            seen.append(raw)
        if len(seen) >= limit:
            break
    return tuple(seen)


@dataclass
class HeuristicLLMProvider:
    """Deterministic, network-free :class:`LLMProvider` for offline runs and tests.

    It is intentionally simple but *real*: it decomposes on conjunction boundaries,
    builds keyword-overlap queries, and scores candidates by lexical overlap between
    the aspect keywords and the sampled content. Production swaps in a model-backed
    provider; this keeps the orchestration honest and reproducible.
    """

    # Domains the heuristic treats as "model-known" (synthesis-viable) by keyword.
    synthesis_known_terms: frozenset[str] = field(
        default_factory=lambda: frozenset(
            {"rust", "python", "sql", "math", "algebra", "macro", "async", "code"}
        )
    )

    def decompose(
        self, goal: str, *, max_aspects: int = 6, modality: str = "text"
    ) -> list[AspectDraft]:
        chunks = [c.strip() for c in _SPLIT_RE.split(goal) if c and c.strip()]
        # Deduplicate near-identical chunks while preserving order.
        drafts: list[AspectDraft] = []
        seen_topics: set[str] = set()
        for chunk in chunks:
            kws = topic_keywords(chunk)
            if not kws:
                continue
            topic = " ".join(kws[:4])
            if topic in seen_topics:
                continue
            seen_topics.add(topic)
            drafts.append(
                AspectDraft(
                    topic=topic,
                    rationale=f"Derived from goal fragment: {chunk[:80]!r}",
                    keywords=kws,
                )
            )
            if len(drafts) >= max_aspects:
                break
        if not drafts:  # fall back to a single whole-goal aspect
            kws = topic_keywords(goal) or ("general",)
            drafts.append(
                AspectDraft(topic=" ".join(kws[:4]), rationale="Whole-goal aspect", keywords=kws)
            )
        return drafts

    def queries(
        self,
        aspect: AspectDraft,
        *,
        n: int = 4,
        modality: str = "text",
        tried: Sequence[str] = (),
    ) -> list[str]:
        kws = list(aspect.keywords)
        if not kws:
            return []
        if is_media_modality(modality):
            # An image library matches titles and tags: "tram tutorial" matches nothing.
            out = [" ".join(kws[:3]), " ".join(kws[:2])]
        else:
            out = [
                " ".join(kws[:4]),
                " ".join(kws[:3]) + " examples",
                " ".join(kws[:3]) + " tutorial",
                " ".join(kws[:2]) + " dataset",
            ]
        return [q for q in dict.fromkeys(out) if q not in tried][:n]

    def assess_candidates(
        self, candidates: Sequence[CandidateText], *, goal: str, target_shape: str
    ) -> list[CandidateAssessment]:
        return [
            self.assess_candidate(
                target_shape=target_shape, keywords=c.aspect.keywords, sample_text=c.text
            )
            for c in candidates
        ]

    def assess_candidate(
        self, *, target_shape: str, keywords: tuple[str, ...], sample_text: str
    ) -> CandidateAssessment:
        sample_tokens = set(_WORD_RE.findall(sample_text.lower()))
        kw = set(keywords)
        overlap = len(kw & sample_tokens) / len(kw) if kw else 0.0
        # quality proxy: prose length + presence of Q/A-ish or code structure
        length_score = min(len(sample_text) / 2000.0, 1.0)
        shape_terms = set(_WORD_RE.findall(target_shape.lower()))
        shape_hit = len(shape_terms & sample_tokens) / len(shape_terms) if shape_terms else 0.0
        shape_match = round(0.6 * overlap + 0.4 * shape_hit, 4)
        quality = round(0.7 * length_score + 0.3 * overlap, 4)
        est_yield = int(round(shape_match * max(len(sample_text) // 200, 1)))
        return CandidateAssessment(
            shape_match=shape_match,
            quality=quality,
            est_yield=est_yield,
            notes=f"overlap={overlap:.2f} shape_hit={shape_hit:.2f}",
        )

    def domain_is_model_known(self, aspect: AspectDraft) -> bool:
        return bool(set(aspect.keywords) & self.synthesis_known_terms)
