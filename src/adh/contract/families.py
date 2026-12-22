"""Model-family detection for the PoLL (Panel-of-LLMs) judge invariant.

The contract requires Tier 2/3 jobs to use a judge panel drawn from ``>=2 distinct
model families`` (PHASE0-CONTRACT.md §0.3, RESEARCH.md §QC — disjoint-family panels
beat a single GPT-4 judge at lower cost and reduce self-preference bias).

A family is **who trained the model**, because that is what makes two judges' mistakes
independent. In a ``provider:model`` id the provider names the trainer for first-party
APIs (``anthropic:claude-…``), but a gateway or a local runtime serves everybody's
models: ``ollama:gemma3:4b`` and ``ollama:qwen3-vl:4b`` are two families behind one
prefix, and ``openai:qwen/qwen3`` next to ``ollama:qwen3`` is one family behind two. So
the model name decides when it is recognised, then a gateway's ``vendor/model`` slug,
then the provider prefix.

A bare id with no prefix is treated as its own family (its full string), which is
conservative: two distinct bare names still count as two families.
"""

from __future__ import annotations

import re

# Model-name token -> trainer. Matched at the start of a word in the model part of the id.
_TRAINERS: tuple[tuple[str, str], ...] = (
    (r"claude", "anthropic"),
    (r"gpt|chatgpt", "openai"),
    (r"gemini|gemma|paligemma", "google"),
    (r"qwen|qwq|qvq", "qwen"),
    (r"deepseek", "deepseek"),
    (r"mistral|mixtral|ministral|pixtral|magistral|codestral|devstral", "mistral"),
    (r"(?:code|tiny)?llama", "meta"),
    (r"phi", "microsoft"),
    (r"minicpm", "openbmb"),
    (r"minimax", "minimax"),
    (r"internvl|internlm", "opengvlab"),
    (r"moondream", "moondream"),
    (r"granite", "ibm"),
    (r"grok", "xai"),
    (r"glm|chatglm", "zhipu"),
    (r"kimi", "moonshot"),
    (r"command", "cohere"),
    (r"smol(?:lm|vlm)", "huggingface"),
)
_TRAINER_RES = tuple(
    (re.compile(rf"(?:^|[^a-z])(?:{names})"), trainer) for names, trainer in _TRAINERS
)


def model_family(model_id: str) -> str:
    """Return the family key for a model id.

    ``"anthropic:claude-haiku-4-5"`` -> ``"anthropic"``.
    ``"ollama:gemma3:4b"`` -> ``"google"``.
    ``"gpt-judge"`` -> ``"gpt-judge"`` (no prefix: the whole id is its own family).
    """
    cleaned = model_id.strip().lower()
    if ":" not in cleaned:
        return cleaned
    provider, name = (part.strip() for part in cleaned.split(":", 1))
    for pattern, trainer in _TRAINER_RES:
        if pattern.search(name):
            return trainer
    if "/" in name:
        return name.split("/", 1)[0]
    return provider


def distinct_families(model_ids: list[str]) -> set[str]:
    """The set of distinct families represented by ``model_ids``."""
    return {model_family(m) for m in model_ids if m and m.strip()}
