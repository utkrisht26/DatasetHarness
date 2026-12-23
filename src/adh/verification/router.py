"""Tiered verification router (OUTLINE §2.3, PHASE0-CONTRACT §0.2).

Selects the verification sub-graph from the job's ``verifiability_tier`` and runs it
cheapest-first — reject early, escalate only survivors:

* **Tier 1 (hard):** quality filter → deterministic verifier gate. Binary, no jury.
* **Tier 2 (soft):** quality filter → LLM-jury (mean rubric score ≥ ``min_score``).
* **Tier 3 (hybrid):** quality filter → deterministic gate → jury on the survivors
  (the graded dimension only). The gate slashes judge cost and removes
  confidently-wrong items the jury would mis-grade.

The deterministic gate reuses the record schema's ``x-verifier`` hook; the jury is any
:class:`~adh.verification.jury.JudgePanel`, called reference-guided when the candidate
carries a gold answer. Both are injected, so the whole router runs offline with the
heuristic judge and a real oracle for Tier-1.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

from adh.contract import JobSpec, JobSpecError, VerifiabilityTier, is_media_modality
from adh.generation import Candidate
from adh.verifiers import run_verifier

from adh.llm.prompts import CAPTION_DIMENSIONS, rubric_dimensions
from adh.llm.vision import UnreadableMediaError

from .jury import (
    DEFAULT_DIMENSIONS,
    DEFAULT_RUBRIC,
    HeuristicJudge,
    JudgePanel,
    accepts_argument,
)
from .models import STAGE_JURY, STAGE_QUALITY, STAGE_VERIFIER, Verdict
from .quality import QualityFilter

logger = logging.getLogger(__name__)


@dataclass
class VerificationRouter:
    """Runs the per-tier cheapest-first verification stack over one candidate."""

    spec: JobSpec
    verifier_hook: dict | None = None  # x-verifier from the record schema (Tier 1/3)
    judge: JudgePanel | None = None
    quality: QualityFilter = field(default_factory=QualityFilter)
    base_dir: Path | None = None  # what a relative ``judge_config.rubric_ref`` starts from
    dimensions: tuple[str, ...] = DEFAULT_DIMENSIONS
    rubric: str = ""
    _gate_degraded: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        self.judge = self.judge or HeuristicJudge()
        if not self.rubric:
            self.rubric = self._load_rubric() or DEFAULT_RUBRIC
        # Ask the judges for the dimensions the rubric defines, so every requested
        # score has a definition. Explicitly passed dimensions win.
        if self.dimensions == DEFAULT_DIMENSIONS:
            if defined := rubric_dimensions(self.rubric):
                self.dimensions = defined
            elif is_media_modality(self.spec.modality):
                self.dimensions = CAPTION_DIMENSIONS

    def verify(self, candidate: Candidate, *, earlier: tuple[str, ...] = ()) -> Verdict:
        """The verdict on one candidate; ``earlier`` are kept questions it may not repeat."""
        # 0. structural sanity — an empty input is never a valid record
        if not candidate.input.strip():
            return Verdict(False, STAGE_QUALITY, "empty input")
        # 1. cheapest: heuristic quality filter on the output
        q = self.quality.check(candidate.output, modality=self.spec.modality)
        if not q.ok:
            return Verdict(False, STAGE_QUALITY, q.reason)
        # media records describe a staged asset; text records must stand alone
        if candidate.media is None:
            s = self.quality.check_standalone(f"{candidate.input}\n{candidate.output}")
            if not s.ok:
                return Verdict(False, STAGE_QUALITY, s.reason)

        tier = candidate.verifiability_tier
        if tier == VerifiabilityTier.HARD:
            return self._gate(candidate)
        if tier == VerifiabilityTier.HYBRID:
            if not self.verifier_hook:
                # The gate is a cost optimization for hybrid, not a requirement: when
                # the record schema carries no x-verifier (e.g. plain-text records),
                # degrade to jury-only rather than rejecting every candidate.
                if not self._gate_degraded:
                    self._gate_degraded = True
                    logger.warning(
                        "tier-3 verification has no x-verifier hook; skipping the "
                        "deterministic gate and grading with the jury alone"
                    )
                return self._jury(candidate, earlier=earlier)
            gate = self._gate(candidate)
            if gate.dropped:
                return gate
            return self._jury(candidate, verifier_result=gate.verifier_result, earlier=earlier)
        return self._jury(candidate, earlier=earlier)

    def check_asset(self, asset: Candidate) -> Verdict | None:
        """The deterministic gate on its own, or ``None`` when the job has no gate.

        A media asset is fixed before its caption exists, so a corrupt or undersized file
        can be rejected before any model spends time describing it.
        """
        if not self.verifier_hook or asset.media is None:
            return None
        return self._gate(asset)

    # ------------------------------------------------------------------ stages
    def _gate(self, candidate: Candidate) -> Verdict:
        if not self.verifier_hook:
            return Verdict(
                False, STAGE_VERIFIER, "tier requires an x-verifier hook, none configured"
            )
        result = run_verifier(self.verifier_hook, candidate.to_verifier_request())
        return Verdict(
            kept=result.passed,
            stage=STAGE_VERIFIER,
            reason=result.detail or ("verifier passed" if result.passed else "verifier rejected"),
            verifier_result=result,
        )

    def _jury(
        self, candidate: Candidate, *, verifier_result=None, earlier: tuple[str, ...] = ()
    ) -> Verdict:
        """Grade the candidate with the jury; reference-guided when a gold exists.

        ``candidate.reference`` (the Tier-1-style oracle input, ``None`` when absent)
        is threaded into the panel so judges grade against ground truth rather than
        vibes; the default-``None`` protocol keeps reference-free calls compatible.
        """
        min_score = self.spec.judge_config.min_score if self.spec.judge_config else 3.5
        extras = {}
        if candidate.media is None:  # two cheap questions first
            unwanted = None
            if hasattr(self.judge, "off_topic"):
                unwanted = self.judge.off_topic(self.spec.description, candidate.input)
            if not unwanted and earlier and hasattr(self.judge, "repeats"):
                unwanted = self.judge.repeats(candidate.input, earlier)
            if unwanted:
                return Verdict(False, STAGE_JURY, unwanted, verifier_result=verifier_result)
        if candidate.media is not None and accepts_argument(self.judge.evaluate, "media_path"):
            extras["media_path"] = candidate.staged_path  # judge the caption by the picture
        elif candidate.source_text and accepts_argument(self.judge.evaluate, "source"):
            extras["source"] = candidate.source_text  # and an answer by what it was written from
        try:
            panel = self.judge.evaluate(
                input=candidate.input,
                output=candidate.output,
                rubric=self.rubric,
                dimensions=self.dimensions,
                reference=candidate.reference,
                **extras,
            )
        except UnreadableMediaError as exc:
            return Verdict(False, STAGE_VERIFIER, str(exc), verifier_result=verifier_result)
        kept = bool(panel.models) and panel.overall >= min_score and not panel.objections
        if panel.objections:
            reason = "; ".join(panel.objections)
        elif not panel.models:
            reason = "jury abstained (no judge produced a score)"
        else:
            reason = f"jury overall {panel.overall} vs min {min_score}"
        return Verdict(
            kept=kept,
            stage=STAGE_JURY,
            reason=reason,
            verifier_result=verifier_result,
            judge_scores=panel.scores or None,
            judge_models=panel.models,
            output=panel.shortened,
        )

    def _load_rubric(self) -> str:
        """The rubric file's text. A missing file raises: grading by other criteria than
        the ones the spec names would go unnoticed."""
        cfg = self.spec.judge_config
        ref = getattr(cfg, "rubric_ref", None) if cfg else None
        if not ref:
            return ""
        path = Path(ref)
        if not path.is_absolute() and self.base_dir is not None:
            path = self.base_dir / path
        try:
            return path.read_text(encoding="utf-8")
        except OSError as exc:
            raise JobSpecError(f"judge_config.rubric_ref cannot be read: {path} ({exc})") from exc


def build_router(
    spec: JobSpec,
    *,
    verifier_hook: dict | None = None,
    judge: JudgePanel | None = None,
) -> VerificationRouter:
    return VerificationRouter(spec=spec, verifier_hook=verifier_hook, judge=judge)
