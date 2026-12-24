"""Ask a model for a typed answer and get either that type or an error, never a guess.

:func:`ask_structured` is the shared path for short structured calls (planning, caption
writing, caption checking). The JSON schema is enforced while decoding on endpoints that
support it (local models); elsewhere the prompt asks for JSON and the reply is validated.
Either way an invalid reply gets one correction turn, and a reply cut off by the token
limit gets one retry with more room.
"""

from __future__ import annotations

import json
import re
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from .ollama import accepts_json_schema
from .usage import TokenUsage, UsageTracker

T = TypeVar("T", bound=BaseModel)

# OpenAI / Anthropic / (Ollama reports "length" as `done_reason`).
TRUNCATION_REASONS = frozenset({"length", "max_tokens"})
_TRUNCATION_HEADROOM = 3
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


class BadReplyError(ValueError):
    """The model answered, but not in the requested shape, even after a correction."""


def schema_kwargs(model: Any, schema: dict | None) -> dict:
    """Invoke kwargs that enforce ``schema`` while decoding, where the model can."""
    return {"format": schema} if schema is not None and accepts_json_schema(model) else {}


def message_text(response: Any) -> str:
    """Plain text of a chat reply (some providers return a list of content blocks)."""
    content = getattr(response, "content", response)
    if isinstance(content, list):
        return "".join(
            part.get("text", "") if isinstance(part, dict) else str(part) for part in content
        )
    return str(content)


def finish_reason(response: Any) -> str | None:
    """The provider's stop reason from LangChain response metadata, if reported."""
    metadata = getattr(response, "response_metadata", None) or {}
    return (
        metadata.get("finish_reason") or metadata.get("stop_reason") or metadata.get("done_reason")
    )


def first_json_object(text: str) -> dict | None:
    """The first complete JSON object in ``text``, ignoring thinking and code fences."""
    cleaned = _THINK_RE.sub("", text or "")
    decoder = json.JSONDecoder()
    for start in (i for i, ch in enumerate(cleaned) if ch == "{"):
        try:
            obj, _ = decoder.raw_decode(cleaned, start)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    return None


def ask_structured(
    model: Any,
    messages: list,
    reply_type: type[T],
    *,
    max_tokens: int,
    usage: UsageTracker | None = None,
    **params: Any,
) -> tuple[T, TokenUsage]:
    """One typed answer from ``model``, with the tokens it cost.

    Raises :class:`BadReplyError` when two attempts give no valid ``reply_type``.
    Provider failures propagate unchanged, for the caller to classify.
    """
    from langchain_core.messages import AIMessage, HumanMessage

    schema = reply_type.model_json_schema()
    constrained = schema_kwargs(model, schema)
    turn = list(messages)
    if not constrained:
        turn.append(HumanMessage(content=_shape_hint(schema)))
    spent = TokenUsage()
    problem = ""
    for _attempt in range(2):
        response = model.invoke(turn, max_tokens=max_tokens, **constrained, **params)
        delta = TokenUsage.from_message(response)
        if usage is not None:
            usage.add(delta)
        spent = spent + delta
        text = message_text(response)
        payload = first_json_object(text)
        if payload is not None:
            try:
                return reply_type.model_validate(payload), spent
            except ValidationError as exc:
                problem = "; ".join(
                    f"{'.'.join(map(str, e['loc'])) or 'reply'}: {e['msg']}" for e in exc.errors()
                )
        elif finish_reason(response) in TRUNCATION_REASONS:
            problem = f"cut off after {max_tokens} tokens"
            max_tokens *= _TRUNCATION_HEADROOM
            continue  # same prompt, more room: showing it half a reply would not help
        else:
            problem = "not a JSON object"
        turn = [
            *turn,
            AIMessage(content=text or "(empty)"),
            HumanMessage(
                content=f"That reply is invalid ({problem}). Reply again with only the "
                "corrected JSON object."
            ),
        ]
    raise BadReplyError(f"no valid {reply_type.__name__} after two attempts: {problem}")


def _shape_hint(schema: dict) -> str:
    """Schema as an instruction, for endpoints that do not enforce it."""
    return (
        "Reply with only one JSON object that matches this JSON schema, with no other text:\n"
        + json.dumps(schema, separators=(",", ":"))
    )
