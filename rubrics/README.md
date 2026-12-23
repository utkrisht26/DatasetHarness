# Rubrics

A rubric file is sent to every LLM judge, appended to the base judge instructions in
`src/adh/llm/prompts/judge.py` (it does not replace them). Write it as instructions to a
judge. Each dimension is a bullet of the form `- **name** — definition`; the router asks
the judges for exactly the dimensions the rubric defines.

Point a spec at a rubric with `judge_config.rubric_ref` (resolved relative to the spec
file).

## How the score is used

- Each judge returns 0 to 5 per dimension. A judge whose reply lacks a dimension drops out of
  the panel and is logged. A judge that cannot be reached is different: the record waits, and is
  judged by the full panel when the run continues.
- What a judge checks against, best first: the reference answer when the record has one, the
  source passage the record was written from, and otherwise the judge's own answer, which it
  gives **before** it sees the response. Shown a false answer first, small judges tend to
  believe it.
- One judge scoring an accuracy dimension (`correctness`, `truthfulness`, `accuracy` or
  `factuality`) below 4 drops the record, whatever the average is. A rubric without one of
  those names, for creative writing for example, is graded on the average alone.
- Otherwise the router keeps a record when the **mean** of the dimension scores (averaged over
  the panel, and over both presentation orders when `position_swap` is on) is at least
  `judge_config.min_score` (default 3.5).
- Captions of images and video have a fixed rubric (correctness, completeness, clarity), and the
  judges see the picture.

## Anti-bias checklist for operators

- Judge models come from a different family than the generator (no self-preference).
- The panel has at least two families (PoLL).
- `position_swap: true` scores each item with the input shown first and with the response
  shown first, and averages the two.
- The base judge instructions tell judges not to reward length.
