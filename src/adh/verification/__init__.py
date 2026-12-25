"""Engine B verification (OUTLINE §2.3) — tiered, cheapest-first, adversarially aware."""

from __future__ import annotations

from .jury import (
    DEFAULT_DIMENSIONS,
    HeuristicJudge,
    JudgePanel,
    LlmJuryPanel,
    PanelResult,
    build_judge,
)
from .models import (
    STAGE_JURY,
    STAGE_QUALITY,
    STAGE_VERIFIER,
    Verdict,
)
from .quality import QualityFilter, QualityResult
from .router import VerificationRouter

__all__ = [
    "Verdict",
    "STAGE_QUALITY",
    "STAGE_VERIFIER",
    "STAGE_JURY",
    "QualityFilter",
    "QualityResult",
    "JudgePanel",
    "HeuristicJudge",
    "LlmJuryPanel",
    "PanelResult",
    "build_judge",
    "DEFAULT_DIMENSIONS",
    "VerificationRouter",
]
