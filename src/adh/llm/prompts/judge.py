"""LLM-jury prompts (OUTLINE §2.3 step 8) for :mod:`adh.verification.jury`.

The jury sends the rubric as the system message (``judge_config.rubric_ref`` file when
set, else :data:`JUDGE_DEFAULT_RUBRIC`) and :func:`render_judge_prompt` as the human
message. Replies are parsed for the first ``{...}`` JSON object; each dimension is
clamped to 0–5 and a missing or non-numeric dimension counts as 0.
"""

from __future__ import annotations

# Default rubric / system message when the spec names no rubric file.
JUDGE_DEFAULT_RUBRIC = (
    "Rate the response on each dimension from 0 (unusable) to 5 (excellent). "
    "Judge only quality and correctness for the given input; do NOT reward length or "
    "verbosity. A concise correct answer must score at least as high as a long one."
)

# Optional gold-answer block. Placeholder: {reference}.
JUDGE_REFERENCE_BLOCK = (
    "\n\nREFERENCE (gold answer — grade the RESPONSE's correctness against it):\n{reference}"
)

# Human message. Placeholders: {input}, {output}, {reference_block} (JUDGE_REFERENCE_BLOCK
# or ""), {keys} ('"dim": <0-5>' pairs, comma-joined).
JUDGE_USER = (
    "INPUT:\n{input}\n\nRESPONSE:\n{output}{reference_block}\n\n"
    "Score the RESPONSE. Return ONLY a JSON object: {{{keys}}}."
)


def render_judge_prompt(
    input: str,
    output: str,
    dimensions: tuple[str, ...],
    reference: str | None = None,
) -> str:
    keys = ", ".join(f'"{d}": <0-5>' for d in dimensions)
    reference_block = JUDGE_REFERENCE_BLOCK.format(reference=reference) if reference else ""
    return JUDGE_USER.format(input=input, output=output, reference_block=reference_block, keys=keys)
