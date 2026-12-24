"""The prompt library: every prompt the harness sends to an LLM lives in this package.

One module per job, each constant documented with its placeholders and caller:

* :mod:`.discovery`  — discovery planner (plan, judge candidates); opt-in deep agent
* :mod:`.relevance`  — crawl-time page relevance judge
* :mod:`.generation` — record generator (system, per-seed prompt, JSON correction)
* :mod:`.caption`    — vision captions: writing them and checking them against the asset
* :mod:`.judge`      — LLM-jury system rules, rubric handling and scoring prompt

Templates are plain ``str.format`` strings (or small render functions where the prompt
is assembled from parts). Not here, by design: tool docstrings, Pydantic ``Field``
descriptions on the DiscoveryReport schema, and the short tool-result feedback strings
in :mod:`adh.discovery.deep_agent` ("Search blocked: …", "Search plan rejected: …").
Those are part of the tool contract and some are matched by code, so they stay next to
the logic that produces them. Rubric files under ``rubrics/`` are user content, loaded
via ``judge_config.rubric_ref``.
"""

from __future__ import annotations

from .caption import (
    CAPTION_CHECK,
    CAPTION_DIMENSIONS,
    CAPTION_INSTRUCTION,
    CAPTION_WRITE,
    render_caption_check,
    render_caption_prompt,
)
from .discovery import (
    DISCOVERY_AGENT_SYSTEM,
    DISCOVERY_AGENT_TASK,
    DISCOVERY_BUDGET_STATUS,
    DISCOVERY_BUDGET_WRAP_UP,
    DISCOVERY_REPORT_RETRY_ARGUMENTS,
    DISCOVERY_REPORT_RETRY_COMPLETION,
    DISCOVERY_REVIEW_HINT,
    DISCOVERY_WEB_SCOUT,
    DISCOVERY_WEB_SCOUT_DESCRIPTION,
    JUDGE_CANDIDATES,
    PLAN_MEDIA,
    PLAN_MORE_QUERIES,
    PLAN_TEXT,
    render_judge_candidates_prompt,
    render_more_queries_prompt,
    render_plan_prompt,
)
from .generation import (
    GENERATION_AVOID,
    GENERATION_FACTS_FIRST,
    GENERATION_FROM_MATERIAL,
    GENERATION_GROUNDING_BUDGET,
    GENERATION_GROUNDING_RULES,
    GENERATION_JSON_CORRECTION,
    GENERATION_NO_GROUNDING,
    GENERATION_SHAPE_FACTS,
    GENERATION_SHAPE_GRADED,
    GENERATION_SHAPE_HARD,
    GENERATION_SHAPE_HARD_CODE,
    GENERATION_SYSTEM,
    facts_first,
    generation_shape_instructions,
    generation_system_prompt,
    render_generation_prompt,
)
from .judge import (
    MAX_CHECKS,
    JUDGE_DEFAULT_RUBRIC,
    JUDGE_CHECK_STATEMENTS,
    JUDGE_REPEATS,
    JUDGE_MISSING,
    JUDGE_SENTENCES,
    JUDGE_BELONGS,
    JUDGE_OWN_ANSWER,
    JUDGE_OWN_ANSWER_BLOCK,
    JUDGE_REASON,
    JUDGE_REFERENCE_BLOCK,
    JUDGE_SOURCE_BLOCK,
    JUDGE_RUBRIC_SECTION,
    JUDGE_SYSTEM,
    JUDGE_USER,
    JUDGE_USER_RESPONSE_FIRST,
    render_judge_prompt,
    render_judge_system,
    rubric_dimensions,
)
from .relevance import RELEVANCE_JUDGE

__all__ = [
    "CAPTION_CHECK",
    "CAPTION_DIMENSIONS",
    "CAPTION_INSTRUCTION",
    "CAPTION_WRITE",
    "DISCOVERY_AGENT_SYSTEM",
    "DISCOVERY_AGENT_TASK",
    "DISCOVERY_BUDGET_STATUS",
    "DISCOVERY_BUDGET_WRAP_UP",
    "DISCOVERY_REPORT_RETRY_ARGUMENTS",
    "DISCOVERY_REPORT_RETRY_COMPLETION",
    "DISCOVERY_REVIEW_HINT",
    "DISCOVERY_WEB_SCOUT",
    "DISCOVERY_WEB_SCOUT_DESCRIPTION",
    "GENERATION_AVOID",
    "GENERATION_GROUNDING_BUDGET",
    "GENERATION_FACTS_FIRST",
    "GENERATION_FROM_MATERIAL",
    "GENERATION_GROUNDING_RULES",
    "GENERATION_JSON_CORRECTION",
    "GENERATION_NO_GROUNDING",
    "GENERATION_SHAPE_FACTS",
    "GENERATION_SHAPE_GRADED",
    "GENERATION_SHAPE_HARD",
    "GENERATION_SHAPE_HARD_CODE",
    "GENERATION_SYSTEM",
    "JUDGE_CANDIDATES",
    "JUDGE_DEFAULT_RUBRIC",
    "JUDGE_CHECK_STATEMENTS",
    "JUDGE_REPEATS",
    "JUDGE_MISSING",
    "JUDGE_SENTENCES",
    "JUDGE_BELONGS",
    "JUDGE_OWN_ANSWER",
    "JUDGE_OWN_ANSWER_BLOCK",
    "JUDGE_REASON",
    "MAX_CHECKS",
    "JUDGE_REFERENCE_BLOCK",
    "JUDGE_SOURCE_BLOCK",
    "JUDGE_RUBRIC_SECTION",
    "JUDGE_SYSTEM",
    "JUDGE_USER",
    "JUDGE_USER_RESPONSE_FIRST",
    "PLAN_MEDIA",
    "PLAN_MORE_QUERIES",
    "PLAN_TEXT",
    "RELEVANCE_JUDGE",
    "facts_first",
    "generation_shape_instructions",
    "generation_system_prompt",
    "render_caption_check",
    "render_caption_prompt",
    "render_generation_prompt",
    "render_judge_candidates_prompt",
    "render_judge_prompt",
    "render_judge_system",
    "render_more_queries_prompt",
    "render_plan_prompt",
    "rubric_dimensions",
]
