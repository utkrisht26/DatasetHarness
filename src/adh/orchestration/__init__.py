"""Shared spine (minimal) — limits, durable state, saturation, the Engine A + B drivers."""

from __future__ import annotations

from .engine_a import EngineAResult, PlannedRun, plan_run, resume_run, run_engine_a
from .engine_b import EngineBResult, load_corpus, run_engine_b
from .loop import CoverageLoopResult, Rediscoverer, run_coverage_loop
from .make import MakeResult, make_dataset
from .limits import BreakerTrip, CircuitBreaker, RunMetrics
from .run_store import RunRecord, RunStatus, RunStore
from .saturation import SaturationTracker
from .state import JobState, load_state, save_state

__all__ = [
    "make_dataset",
    "MakeResult",
    "run_coverage_loop",
    "CoverageLoopResult",
    "Rediscoverer",
    "run_engine_a",
    "plan_run",
    "resume_run",
    "PlannedRun",
    "EngineAResult",
    "run_engine_b",
    "EngineBResult",
    "load_corpus",
    "CircuitBreaker",
    "BreakerTrip",
    "RunMetrics",
    "SaturationTracker",
    "JobState",
    "load_state",
    "save_state",
    "RunStore",
    "RunRecord",
    "RunStatus",
]
