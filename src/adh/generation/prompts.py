"""Compatibility shim: generation prompts now live in :mod:`adh.llm.prompts.generation`."""

from __future__ import annotations

from adh.llm.prompts.generation import (
    generation_system_prompt as system_prompt,
)
from adh.llm.prompts.generation import (
    render_generation_prompt as generation_prompt,
)

__all__ = ["generation_prompt", "system_prompt"]
