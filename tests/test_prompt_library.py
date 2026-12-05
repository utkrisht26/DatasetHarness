"""The prompt library (adh.llm.prompts) is the single home for LLM prompts.

These tests pin the rendered text of the assembled prompts so that moving them into
the library is provably behavior-neutral, and keep the old import paths working.
"""

from __future__ import annotations

import adh.llm.prompts as lib


def test_old_import_paths_resolve_to_library():
    from adh.generation import generator
    from adh.generation.prompts import generation_prompt, system_prompt
    from adh.verification import jury

    assert system_prompt() == lib.GENERATION_SYSTEM
    assert generation_prompt is lib.render_generation_prompt
    assert generator._CORRECTION == lib.GENERATION_JSON_CORRECTION
    assert jury.DEFAULT_RUBRIC == lib.JUDGE_DEFAULT_RUBRIC


def test_judge_prompt_renders_unchanged():
    from adh.verification.jury import _judge_prompt

    assert _judge_prompt("in", "out", "rubric", ("a", "b")) == (
        "INPUT:\nin\n\nRESPONSE:\nout\n\nScore the RESPONSE. Return ONLY a JSON object: "
        '{"a": <0-5>, "b": <0-5>}.'
    )
    assert _judge_prompt("in", "out", "rubric", ("a", "b"), reference="ref") == (
        "INPUT:\nin\n\nRESPONSE:\nout\n\n"
        "REFERENCE (gold answer — grade the RESPONSE's correctness against it):\nref\n\n"
        'Score the RESPONSE. Return ONLY a JSON object: {"a": <0-5>, "b": <0-5>}.'
    )


def test_review_hint_renders_unchanged():
    from adh.discovery.research import DiscoveryResearchState

    state = DiscoveryResearchState()
    assert state.review_hint() == ""
    state.record_search("web_search", "q", "research/web_search_1.json", 3)
    state.record_search("web_search", "q2", "research/web_search_2.json", 0)
    assert state.review_hint() == (
        "Unreviewed search results: /research/web_search_1.json (3 result(s)). Read these "
        "nonempty files with read_file before searching again. Skip zero-result files; file "
        "numbers are not relevance ranks. Use the available candidates to finish your report, "
        "noting any coverage gaps."
    )


def test_discovery_nudges_render():
    assert (
        lib.DISCOVERY_BUDGET_STATUS.format(used=7, budget=10, marker=lib.DISCOVERY_BUDGET_WRAP_UP)
        == "discovery token budget: 7/10 used — WRAP UP NOW and emit your DiscoveryReport."
    )
    assert lib.DISCOVERY_REPORT_RETRY_COMPLETION.format(detail="x", goal="g") == (
        "DiscoveryReport rejected: x\n\nDataset goal: g\n"
        "Continue the existing research conversation, then call DiscoveryReport again."
    )
    assert lib.DISCOVERY_REPORT_RETRY_ARGUMENTS.startswith("DiscoveryReport rejected: {detail}. ")
