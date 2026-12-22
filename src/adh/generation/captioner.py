"""Vision captioner (media modalities) — a model looks at the asset and describes it.

The live counterpart of :class:`~adh.generation.media_packager.MediaPackager`: same
input (one staged asset), same record shape, but the caption comes from the pixels rather
than from whatever title the uploader typed. The asset's file is the only evidence the
model gets, so a caption can be right when the source metadata is wrong.

The model also says whether the asset fits the topic it was searched for and whether it
is usable at all. Search results are noisy, and this is the one place that sees the
picture before a record is made from it; a "no" is a :class:`SeedSkipped` verdict.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace

from pydantic import BaseModel, Field

from adh.contract import JobSpec
from adh.corpus import CorpusStore
from adh.llm import BadReplyError, UsageTracker, ask_structured
from adh.llm.prompts import CAPTION_INSTRUCTION, render_caption_prompt
from adh.llm.vision import UnreadableMediaError, look_at
from adh.provenance import sha256_prefixed

from .generator import SeedSkipped
from .media_packager import package_asset
from .models import Candidate, SeedPoint, make_candidate_id

logger = logging.getLogger(__name__)

_MAX_TOKENS = 220
# Caption writing is transcription, not invention: low temperature keeps it to the pixels.
_DEFAULT_TEMPERATURE = 0.2


class CaptionReply(BaseModel):
    """Field order matters: the model describes the picture before it judges it."""

    caption: str = Field(min_length=1)
    on_topic: bool
    usable: bool


@dataclass
class VisionCaptioner:
    """One staged asset in, one captioned candidate out, written by a vision model."""

    model_id: str
    usage: UsageTracker | None = None

    def __post_init__(self) -> None:
        from adh.llm import build_chat_model

        self._model = build_chat_model(self.model_id)

    def generate(
        self, seed: SeedPoint, *, spec: JobSpec, store: CorpusStore | None = None
    ) -> list[Candidate]:
        from langchain_core.messages import HumanMessage

        base = package_asset(seed, spec=spec)
        if base is None:
            return []
        try:
            view = look_at(base.staged_path)
        except UnreadableMediaError as exc:
            raise SeedSkipped(str(exc)) from exc

        language = spec.languages[0] if spec.languages else "en"
        prompt = render_caption_prompt(
            medium=view.medium,
            topic=seed.topic,
            language=language,
            frames=len(view.parts),
            style=str(spec.generation_params.get("caption_style", "")),
        )
        try:
            reply, spent = ask_structured(
                self._model,
                [HumanMessage(content=[*view.parts, {"type": "text", "text": prompt}])],
                CaptionReply,
                max_tokens=int(spec.generation_params.get("max_tokens", _MAX_TOKENS)),
                temperature=float(spec.generation_params.get("temperature", _DEFAULT_TEMPERATURE)),
                usage=self.usage,
            )
        except BadReplyError as exc:
            logger.warning("captioner %s gave no usable reply: %s", self.model_id, exc)
            return []
        caption = " ".join(reply.caption.split())
        if not reply.usable or not reply.on_topic:
            fault = "not usable" if not reply.usable else f"does not show {seed.topic!r}"
            raise SeedSkipped(f"{view.medium} {base.media.sha256[:8]} {fault}: {caption}")

        instruction = CAPTION_INSTRUCTION.format(medium=view.medium)
        return [
            replace(
                base,
                # The instruction is the same for every record, so the asset is what
                # makes the id unique.
                candidate_id=make_candidate_id(
                    seed.job_id, seed.aspect_id, base.media.sha256, caption
                ),
                input=instruction,
                output=caption,
                model_id=self.model_id,
                prompt_hash=sha256_prefixed(prompt),
                pipeline_step="media-captioning",
                input_tokens=spent.input_tokens,
                output_tokens=spent.output_tokens,
                cost_usd=spent.cost_usd or 0.0,
            )
        ]
