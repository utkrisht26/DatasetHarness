# Rubrics

A rubric file is sent to every LLM judge, appended to the base judge instructions in
`src/adh/llm/prompts/judge.py` (it does not replace them). Write it as instructions to a
judge. Each dimension is a bullet of the form `- **name** — definition`; the router asks
the judges for exactly the dimensions the rubric defines.

Point a spec at a rubric with `judge_config.rubric_ref` (resolved relative to the spec
file).

## How the score is used

- Each judge returns 0 to 5 per dimension. A judge whose reply lacks a dimension, or that
  errors, drops out of the panel and is logged.
- The router keeps a record when the **mean** of the dimension scores (averaged over the
  panel, and over both presentation orders when `position_swap` is on) is at least
  `judge_config.min_score` (default 3.5).

## Anti-bias checklist for operators

- Judge models come from a different family than the generator (no self-preference).
- The panel has at least two families (PoLL).
- `position_swap: true` scores each item with the input shown first and with the response
  shown first, and averages the two.
- The base judge instructions tell judges not to reward length.
