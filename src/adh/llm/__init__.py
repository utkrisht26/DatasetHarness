"""Reasoning port for discovery (LLM-backed in prod, heuristic offline)."""

from __future__ import annotations

from .errors import (
    ModelUnavailableError,
    Outage,
    as_unavailable,
    classify_outage,
    is_refused_request,
)
from .models import (
    DEFAULT_CHAT_MODEL,
    GENERATOR_MODELS_ENV,
    JUDGE_MODELS_ENV,
    build_chat_model,
    env_model_list,
)
from .provider import (
    AspectDraft,
    CandidateAssessment,
    CandidateText,
    HeuristicLLMProvider,
    LLMProvider,
    topic_keywords,
)
from .structured import BadReplyError, ask_structured
from .usage import TokenUsage, UsageTracker

__all__ = [
    "LLMProvider",
    "HeuristicLLMProvider",
    "AspectDraft",
    "CandidateAssessment",
    "CandidateText",
    "topic_keywords",
    "build_chat_model",
    "DEFAULT_CHAT_MODEL",
    "GENERATOR_MODELS_ENV",
    "JUDGE_MODELS_ENV",
    "env_model_list",
    "TokenUsage",
    "UsageTracker",
    "BadReplyError",
    "ModelUnavailableError",
    "Outage",
    "as_unavailable",
    "ask_structured",
    "classify_outage",
    "is_refused_request",
]
