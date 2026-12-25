"""Record generation (OUTLINE §2.2) — turn a grounded seed into candidate records.

The :class:`Generator` port has two implementations, mirroring the discovery layer:

* :class:`LlmGenerator` — the production path. Retrieves the seed's full grounding
  text from the corpus store, prompts a live model (via the shared ``build_chat_model``
  seam), parses the structured JSON payload, and meters every call into the run's
  :class:`~adh.llm.UsageTracker`.
* :class:`HeuristicGenerator` — the offline/test default. Deterministic and
  network-free: it emits genuinely verifier-passing Tier-1 pairs and grounding-based
  Tier-2 answers so the whole pipeline runs and is tested without a model or API key.

:func:`build_generator` picks the live path whenever the job configures a model. A
configured model that cannot be built raises: replacing it with template text would ship
filler under the job's name. The heuristic runs only when no model is configured.
"""

from __future__ import annotations

import json
import keyword
import logging
import re
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from adh.contract import JobSpec, VerifiabilityTier, is_media_modality
from adh.corpus import CorpusStore
from adh.llm import ModelUnavailableError, TokenUsage, UsageTracker, as_unavailable
from adh.llm.structured import TRUNCATION_REASONS, finish_reason, message_text, schema_kwargs
from adh.provenance import approx_token_count, sha256_prefixed

from .models import Candidate, SeedPoint
from adh.llm.prompts import (
    GENERATION_GROUNDING_BUDGET,
    GENERATION_JSON_CORRECTION,
    facts_first,
    generation_system_prompt,
    render_generation_prompt,
)

logger = logging.getLogger(__name__)


class SeedSkipped(Exception):  # noqa: N818 - a verdict, not an error
    """The generator declined a seed because its grounding has nothing to teach.

    A deliberate verdict on the seed (navigation page, job listing, unrelated text),
    not a provider fault: routing neither retries nor escalates it, and Engine B
    counts it apart from generation errors and exhausted seeds.
    """

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@runtime_checkable
class Generator(Protocol):
    def generate(
        self, seed: SeedPoint, *, spec: JobSpec, store: CorpusStore | None = None
    ) -> list[Candidate]:
        """Produce zero or more candidate records for one seed point.

        Raises :class:`SeedSkipped` to decline a seed whose grounding is not substantive.
        """
        ...


# --------------------------------------------------------------------- helpers
def _grounding_text(seed: SeedPoint, store: CorpusStore | None) -> str:
    """Retrieve the seed's full grounding text (context-offload read), else preview."""
    if store is not None and seed.grounding_uri:
        try:
            if store.exists(seed.grounding_uri):
                return store.get(seed.grounding_uri)
        except OSError as exc:  # pragma: no cover - store read failure is rare
            logger.warning("grounding read failed for %s: %s", seed.grounding_uri, exc)
    return seed.grounding_preview


# --------------------------------------------------------------------- heuristic
_CODE_KEYWORDS = frozenset({"code", "macro", "async", "rust", "python"})


@dataclass
class HeuristicGenerator:
    """Deterministic, offline generator — the test seam (no model, no network)."""

    def generate(
        self, seed: SeedPoint, *, spec: JobSpec, store: CorpusStore | None = None
    ) -> list[Candidate]:
        if spec.verifiability_tier == VerifiabilityTier.HARD:
            input_text, output_text, reference, tests = self._hard_payload(seed, spec)
        else:
            input_text, output_text = self._soft_payload(seed, _grounding_text(seed, store))
            reference = tests = None
        return [
            Candidate.from_seed(
                seed,
                spec,
                input=input_text,
                output=output_text,
                reference=reference,
                tests=tests,
                model_id="heuristic:adh",
                prompt_hash=sha256_prefixed(f"{seed.seed_id}:{seed.persona}:{seed.difficulty}"),
                input_tokens=approx_token_count(input_text),
                output_tokens=approx_token_count(output_text),
            )
        ]

    def _hard_payload(self, seed: SeedPoint, spec: JobSpec):
        if spec.modality == "code" or not _CODE_KEYWORDS.isdisjoint(seed.keywords):
            fn = re.sub(r"[^a-z0-9_]", "", (seed.keywords or ("echo",))[0].lower())
            if not fn.isidentifier() or keyword.iskeyword(fn):
                fn = f"{fn}_fn"
            return (
                f"Write a Python function `{fn}` that returns its argument.",
                f"def {fn}(x):\n    return x\n",
                None,
                f"def test_{fn}():\n    assert {fn}(1) == 1\n    assert {fn}('a') == 'a'\n",
            )
        # math default: a deterministic, symbolically-checkable arithmetic fact
        a, b = (len(seed.topic) % 9) + 1, (len(seed.persona) % 9) + 1
        return (f"What is {a} + {b}?", f"The answer is {a + b}.", str(a + b), None)

    def _soft_payload(self, seed: SeedPoint, grounding: str):
        excerpt = " ".join(grounding.split())[:400]
        prefix = f"As {seed.persona}, " if seed.persona else ""
        question = f"{prefix}explain {seed.topic} at a {seed.difficulty} level."
        if excerpt:
            answer = f"{seed.topic.capitalize()}: {excerpt}"
        else:
            answer = (
                f"{seed.topic.capitalize()} concerns {', '.join(seed.keywords[:3]) or 'the topic'}. "
                f"At a {seed.difficulty} level, the key idea is to apply it deliberately."
            )
        return question, answer


# --------------------------------------------------------------------- llm
_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)

# A reasoning model can spend its whole completion budget thinking and return no
# (or half-written) content (finish_reason "length"). Re-asking at the same budget
# fails identically, so the single retry gets this many times the headroom (bounded).
_TRUNCATION_HEADROOM = 8
_DEFAULT_MAX_TOKENS = 1024
_MAX_RETRY_TOKENS = 32_768


@dataclass
class LlmGenerator:
    """Live generator over a real chat model (the ``agents`` extra)."""

    model_id: str
    usage: UsageTracker | None = None
    max_grounding_chars: int = GENERATION_GROUNDING_BUDGET

    def __post_init__(self) -> None:
        from adh.llm import build_chat_model

        # Built eagerly so a missing extra or key stops the build before any run starts;
        # per-call params are applied at invoke time.
        self._model = build_chat_model(self.model_id)

    def generate(
        self, seed: SeedPoint, *, spec: JobSpec, store: CorpusStore | None = None
    ) -> list[Candidate]:
        from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

        grounding = _grounding_text(seed, store)[: self.max_grounding_chars]
        sys = generation_system_prompt()
        human = render_generation_prompt(seed, spec, grounding=grounding)
        gen_params = {
            **_invoke_params(spec.generation_params),
            **schema_kwargs(self._model, _reply_schema(spec, grounded=bool(grounding.strip()))),
        }
        messages = [SystemMessage(content=sys), HumanMessage(content=human)]
        response, delta = self._invoke(messages, gen_params)
        text = message_text(response)
        payload = _parse_payload(text)
        if payload is None:
            # One bounded retry. A reply cut off by the token limit gets more headroom;
            # otherwise a corrective re-ask, since providers intermittently wrap or drop
            # the JSON despite the system prompt (b6b176e6 lost ~a third of its calls
            # this way). Still unparseable -> return empty and let routing escalate.
            if finish_reason(response) in TRUNCATION_REASONS:
                gen_params = _with_headroom(gen_params, seed_id=seed.seed_id)
            else:
                correction = HumanMessage(content=GENERATION_JSON_CORRECTION)
                messages = [*messages, AIMessage(content=text), correction]
            response, retry_delta = self._invoke(messages, gen_params)
            payload = _parse_payload(message_text(response))
            if delta is not None:
                delta += retry_delta
        if payload is None:
            logger.warning(
                "generator produced unparseable output for seed %s — rejected reply head: %.200r",
                seed.seed_id,
                text[:200],
            )
            return []
        if "skip" in payload and "input" not in payload:
            reason = str(payload["skip"])
            logger.info(
                "generator skipped seed %s (grounding not substantive): %.200s",
                seed.seed_id,
                reason,
            )
            raise SeedSkipped(reason)
        input_text = str(payload.get("input", "")).strip()
        output_text = str(payload.get("output", "")).strip()
        if not input_text or not output_text:
            return []
        return [
            Candidate.from_seed(
                seed,
                spec,
                input=input_text,
                output=output_text,
                reference=_opt_str(payload.get("reference")),
                tests=_opt_str(payload.get("tests")),
                model_id=self.model_id,
                prompt_hash=sha256_prefixed(human),
                system_prompt_hash=sha256_prefixed(sys),
                input_tokens=delta.input_tokens if delta else approx_token_count(human),
                output_tokens=delta.output_tokens if delta else approx_token_count(output_text),
                cost_usd=(delta.cost_usd or 0.0) if delta else 0.0,
                source_text=grounding.strip() or None,
            )
        ]

    def _invoke(self, messages: list, params: dict) -> tuple[Any, TokenUsage | None]:
        """One metered call: the reply, and what it spent when a tracker is set."""
        response = self._model.invoke(messages, **params)
        return response, self.usage.add_message(response) if self.usage is not None else None


def _with_headroom(params: dict, *, seed_id: str) -> dict:
    """``params`` with more completion budget, for a reply the token limit cut off."""
    budget = int(params.get("max_tokens") or _DEFAULT_MAX_TOKENS)
    raised = min(budget * _TRUNCATION_HEADROOM, _MAX_RETRY_TOKENS)
    logger.warning(
        "generator hit max_tokens=%d before finishing seed %s (reasoning models spend "
        "budget thinking); retrying once with max_tokens=%d — raise "
        "generation_params.max_tokens for reasoning models",
        budget,
        seed_id,
        raised,
    )
    return {**params, "max_tokens": raised}


def _reply_schema(spec: JobSpec, *, grounded: bool) -> dict:
    """JSON schema of the reply the prompt asks for (see the GENERATION_SHAPE_* prompts)."""
    fields = ["input", "output"]
    if spec.verifiability_tier == VerifiabilityTier.HARD:
        fields.append("tests" if spec.modality == "code" else "reference")
    record = _object_of_strings(fields)
    if facts_first(spec.verifiability_tier, grounded=grounded):
        record["properties"] = {"facts": _FACTS_SCHEMA, **record["properties"]}
        record["required"] = ["facts", *fields]
    return {"anyOf": [record, _object_of_strings(["skip"])]} if grounded else record


_FACTS_SCHEMA = {
    "type": "array",
    "minItems": 1,
    "maxItems": 4,
    "items": {"type": "string", "maxLength": 400},
}


def _object_of_strings(fields: list[str]) -> dict:
    return {
        "type": "object",
        "properties": {name: {"type": "string"} for name in fields},
        "required": fields,
        "additionalProperties": False,
    }


def _invoke_params(generation_params: dict) -> dict:
    """Pass through the model params the contract's generation_params carries."""
    allowed = ("temperature", "top_p", "max_tokens", "seed")
    return {k: generation_params[k] for k in allowed if k in generation_params}


def _parse_payload(text: str) -> dict | None:
    """The JSON object in a reply, with or without text around it."""
    if not (found := _JSON_RE.search(text)):
        return None
    try:
        return json.loads(found.group(0))
    except json.JSONDecodeError:
        return None


def _opt_str(value) -> str | None:
    return None if value is None else str(value).strip() or None


def build_generator(spec: JobSpec, *, usage: UsageTracker | None = None) -> Generator:
    """The generator a job's configuration asks for.

    Model selection is configuration, not code (Engine-A parity): the
    ``ADH_GENERATOR_MODELS`` deployment override wins when set, else the spec's
    ``generator_models`` ladder applies. The resolved list becomes a cheap->frontier
    :class:`~adh.generation.routing.RoutedGenerator`; the first tier is built eagerly so
    a bad configuration raises :class:`~adh.llm.ModelUnavailableError` before any run
    starts.

    Media jobs acquire their payload and write only its caption, so their ladder is made
    of vision models looking at the asset. With no model configured, media jobs package
    the source's own title and tags, and text jobs use :class:`HeuristicGenerator`.
    """
    from .routing import RoutedGenerator, routed_captioners, routed_from_models

    media = is_media_modality(spec.modality)
    models = _configured_generator_models(spec)
    if not models:
        if not media:
            return HeuristicGenerator()
        from .media_packager import MediaPackager

        logger.info("%s job without generator_models: captions are source metadata", spec.modality)
        return MediaPackager()
    tiers = (routed_captioners if media else routed_from_models)(models, usage=usage)
    generator = RoutedGenerator(tiers=tiers)
    try:
        generator.warm_up()
    except Exception as exc:  # noqa: BLE001 - reported as one actionable error
        raise as_unavailable(exc, models[0]) or ModelUnavailableError(
            f"cannot use generator model {models[0]!r}: {exc}", model_id=models[0]
        ) from exc
    return generator


def _configured_generator_models(spec: JobSpec) -> list[str]:
    """Deployment ladder (``ADH_GENERATOR_MODELS``) first, else the spec's own."""
    from adh.settings import GENERATOR_MODELS_ENV, get_settings

    configured = list(spec.generator_models or [])
    if not (override := list(get_settings().generator_models)):
        return configured
    logger.warning(
        "generator ladder overridden by %s=%s (spec configured %s)",
        GENERATOR_MODELS_ENV,
        ",".join(override),
        configured,
    )
    return override
