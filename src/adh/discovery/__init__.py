"""Phase 1.0 — the Source Discovery Agent and the approval gate."""

from __future__ import annotations

from .agent import DiscoveryAgent, DiscoveryConfig, SourceDiscoveryAgent
from .approval import (
    ApprovalDecision,
    Approver,
    AutoApprover,
    CallbackApprover,
    ThresholdApprover,
    apply_decision,
    render_plan,
)
from .deep_agent import (
    DeepAgentDiscoveryAgent,
    DiscoveryAgentError,
    DiscoveryNoProgress,
    DiscoveryReport,
    FallbackDiscoveryAgent,
)
from .planner import ModelPlanner, PlanningError
from .models import (
    Aspect,
    CandidateSource,
    FetchPlan,
    RankedSource,
    SourceEvaluation,
)
from adh.junk import JunkVerdict, is_junk_source, is_junk_url

__all__ = [
    "DiscoveryAgent",
    "SourceDiscoveryAgent",
    "DeepAgentDiscoveryAgent",
    "FallbackDiscoveryAgent",
    "DiscoveryAgentError",
    "ModelPlanner",
    "PlanningError",
    "DiscoveryNoProgress",
    "DiscoveryReport",
    "DiscoveryConfig",
    "Aspect",
    "CandidateSource",
    "SourceEvaluation",
    "RankedSource",
    "FetchPlan",
    "Approver",
    "ApprovalDecision",
    "AutoApprover",
    "CallbackApprover",
    "ThresholdApprover",
    "apply_decision",
    "render_plan",
    "is_junk_source",
    "is_junk_url",
    "JunkVerdict",
]
