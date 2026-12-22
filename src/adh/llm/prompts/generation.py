"""Generation prompts for the LLM record generator (OUTLINE §2.2).

Used by :mod:`adh.generation.generator`. Prompts ask the model for a single JSON object
so the output parses deterministically. The shape depends on the verifiability tier:
Tier-1 tasks must return their own oracle (``tests`` for code, ``reference`` for
math/short-answer) so the deterministic verifier can decide correctness; Tier-2 tasks
return only the ``input``/``output`` pair the LLM-jury will grade.

The system prompt text is hashed into every record's lineage (``system_prompt_hash``),
so any wording change here shows up as a new hash on newly generated records.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from adh.contract import JobSpec
    from adh.generation.models import SeedPoint

# System message for every generation call. No placeholders.
GENERATION_SYSTEM = (
    "You are a dataset generation engine. You produce ONE high-quality training record "
    "as a single minified JSON object and nothing else — no prose, no markdown fences. "
    "Every record must be standalone: it teaches the topic itself to a reader who will "
    "never see your reference material, so it never mentions a context, source, "
    "excerpt, page, or document. Use reference material only to keep facts accurate; "
    "never invent sources."
)

# Appended after the reference-material block when grounding text is present.
GENERATION_GROUNDING_RULES = (
    "Use the reference material above only to make the record accurate. Write a "
    "standalone record about the Topic itself — the question must make sense to "
    "someone who has never seen this material, and neither field may mention it "
    '("the provided index", "this excerpt", "the source", ...). If the material '
    "contains no substantive information about the Topic (e.g. a navigation page, "
    'job listing, or unrelated subject), return {"skip": <one-line reason>} instead.'
)

# Used instead of the reference block when no grounding text is available.
GENERATION_NO_GROUNDING = "No source context is provided; generate from domain knowledge."

# Output-shape instructions, chosen by verifiability tier and modality.
GENERATION_SHAPE_HARD_CODE = (
    'Return JSON {"input": <problem statement>, "output": <complete Python '
    'solution>, "tests": <pytest asserts that import names from the solution '
    "and fail on a wrong answer>}. The tests MUST pass on your own output."
)
GENERATION_SHAPE_HARD = (
    'Return JSON {"input": <problem>, "output": <full worked solution>, '
    '"reference": <the final answer only, e.g. a number or expression>}.'
)
GENERATION_SHAPE_GRADED = (
    'Return JSON {"input": <a question or instruction>, "output": <the ideal answer>}.'
)

# Listed when the run already has records on this topic. Placeholder: {inputs}.
GENERATION_AVOID = (
    "The dataset already contains these; write about a clearly different point, not a "
    "rewording:\n{inputs}"
)

# Follow-up turn sent once when the first reply did not parse as JSON.
GENERATION_JSON_CORRECTION = (
    "Your previous reply was not valid JSON. Respond again with ONLY the JSON "
    "object — no prose, no markdown fences."
)

GENERATION_GROUNDING_BUDGET = 4000  # chars of retrieved grounding text to include


def generation_system_prompt() -> str:
    return GENERATION_SYSTEM


def generation_shape_instructions(tier, modality: str) -> str:
    from adh.contract import VerifiabilityTier

    if tier == VerifiabilityTier.HARD:
        if modality == "code":
            return GENERATION_SHAPE_HARD_CODE
        return GENERATION_SHAPE_HARD
    # Tier 2 / 3 graded dimension
    return GENERATION_SHAPE_GRADED


def render_generation_prompt(seed: SeedPoint, spec: JobSpec, *, grounding: str = "") -> str:
    """Render the human prompt for one seed point."""
    lines = [
        f"Topic: {seed.topic}",
        f"Keywords: {', '.join(seed.keywords) if seed.keywords else '(none)'}",
        f"Write for: {seed.persona}. Difficulty: {seed.difficulty}.",
        f"Task categories: {', '.join(spec.task_categories)}.",
        f"Language: {spec.languages[0] if spec.languages else 'en'}.",
    ]
    if seed.directive:
        lines.append(f"Angle: {seed.directive}")
    if seed.avoid:
        lines.append(
            "\n" + GENERATION_AVOID.format(inputs="\n".join(f"- {text}" for text in seed.avoid))
        )
    if grounding.strip():
        lines.append(
            "\nReference material:\n---\n" + grounding[:GENERATION_GROUNDING_BUDGET] + "\n---\n"
        )
        lines.append(GENERATION_GROUNDING_RULES)
    else:
        lines.append("\n" + GENERATION_NO_GROUNDING)
    lines.append("\n" + generation_shape_instructions(spec.verifiability_tier, spec.modality))
    return "\n".join(lines)
