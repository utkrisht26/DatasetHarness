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
# The passage picks the subject. Told the topic's keywords and to use the material only for
# accuracy, a small model asked the same general question of every passage; asked for "one
# specific thing", it asked what things are called. Placeholder: {answer}, one of the two below.
GENERATION_GROUNDING_RULES = (
    "Pick one thing that the reference material explains, and ask how it works, why it was done, "
    "or what difference it makes. Name the place, person or thing in the question. {answer} "
    "The record must be standalone: the question makes sense to "
    "someone who has never seen this material, and neither field may mention it "
    '("the provided index", "this excerpt", "the source", ...) or its figures and tables. If the material contains no '
    "substantive information about the Topic (e.g. a navigation page, job listing, or unrelated "
    'subject), return {{"skip": <one-line reason>}} instead.'
)
# Asked for the answer straight away, qwen3-vl:4b filled it up from imagination where the
# passage had little to say: on nine passages a judge could use 4 of its answers. Made to copy the
# facts first, and to ask what they answer, it got to 7. (Asked for shorter answers: still 4.)
GENERATION_FACTS_FIRST = (
    "First write `facts`: two to four statements of the material that belong together, copied "
    "word for word. Then ask a question that they answer, and answer it in full sentences with "
    "what the `facts` say and nothing else."
)
GENERATION_FROM_MATERIAL = (
    "Answer in two to five full sentences that explain it with the names and figures the "
    "material gives, and add nothing it does not say."
)

# Used instead of the reference block when no grounding text is available.
# Without a source, a small model asked for depth invents mechanisms: "if a list used as a
# dictionary key is modified, its hash is recalculated". It is right about ordinary facts.
GENERATION_NO_GROUNDING = (
    "There is no reference material, so write only what you are certain of. Ask about one "
    "ordinary, well-documented fact, not about how two things interact. Keep the answer short, "
    "and leave out internals, figures and special cases that you would have to guess."
)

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

# With reference material; see GENERATION_FACTS_FIRST. The facts are not part of the record.
GENERATION_SHAPE_FACTS = (
    'Return JSON {"facts": [<the copied statements>], "input": <a question or instruction>, '
    '"output": <the ideal answer>}.'
)

# Listed when the run already has records on this topic. Placeholder: {inputs}.
GENERATION_AVOID = (
    "The dataset already has the questions below. Ask about something that none of them asks "
    "about; a rewording is worthless.\n{inputs}"
)
# Added when there is reference material: a short passage may hold one idea and no more.
GENERATION_NOTHING_LEFT = (
    'If the material explains nothing else, return {"skip": "nothing else to ask"} instead.'
)

# Follow-up turn sent once when the first reply did not parse as JSON.
GENERATION_JSON_CORRECTION = (
    "Your previous reply was not valid JSON. Respond again with ONLY the JSON "
    "object — no prose, no markdown fences."
)

GENERATION_GROUNDING_BUDGET = 4000  # chars of retrieved grounding text to include


def generation_system_prompt() -> str:
    return GENERATION_SYSTEM


def facts_first(tier, *, grounded: bool) -> bool:
    """Whether the reply starts with ``facts``. Tasks with an oracle of their own do not."""
    from adh.contract import VerifiabilityTier

    return grounded and tier != VerifiabilityTier.HARD


def generation_shape_instructions(tier, modality: str, *, grounded: bool = False) -> str:
    from adh.contract import VerifiabilityTier

    if tier == VerifiabilityTier.HARD:
        if modality == "code":
            return GENERATION_SHAPE_HARD_CODE
        return GENERATION_SHAPE_HARD
    # Tier 2 / 3 graded dimension
    return GENERATION_SHAPE_FACTS if grounded else GENERATION_SHAPE_GRADED


def render_generation_prompt(seed: SeedPoint, spec: JobSpec, *, grounding: str = "") -> str:
    """Render the human prompt for one seed point."""
    lines = [
        f"The dataset: {spec.description}",
        f"Topic: {seed.topic}",
        f"Write for: {seed.persona}. Difficulty: {seed.difficulty}.",
        f"Task categories: {', '.join(spec.task_categories)}.",
        f"Language: {spec.languages[0] if spec.languages else 'en'}.",
    ]
    if seed.directive:
        lines.append(f"Angle: {seed.directive}")
    grounded = bool(grounding.strip())
    if grounded:
        lines.append(
            "\nReference material:\n---\n" + grounding[:GENERATION_GROUNDING_BUDGET] + "\n---\n"
        )
        copies = facts_first(spec.verifiability_tier, grounded=True)
        answer = GENERATION_FACTS_FIRST if copies else GENERATION_FROM_MATERIAL
        lines.append(GENERATION_GROUNDING_RULES.format(answer=answer))
    else:
        lines.insert(2, f"Keywords: {', '.join(seed.keywords) if seed.keywords else '(none)'}")
        lines.append("\n" + GENERATION_NO_GROUNDING)
    if seed.avoid:  # last, because small models follow what they read last
        lines.append(
            "\n" + GENERATION_AVOID.format(inputs="\n".join(f"- {text}" for text in seed.avoid))
        )
        if grounded:
            lines.append(GENERATION_NOTHING_LEFT)
    shape = generation_shape_instructions(spec.verifiability_tier, spec.modality, grounded=grounded)
    lines.append("\n" + shape)
    return "\n".join(lines)
