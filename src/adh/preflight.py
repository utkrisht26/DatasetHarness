"""Preflight: find out what is missing before a run, not an hour into it.

``adh make`` runs the quick checks (is every model there, can the captioner see) before it
does anything else. ``adh doctor`` also puts one tiny question to each model, which proves
the whole chain — server, weights, memory, JSON output, vision — and shows how fast this
machine answers. Every failed check names its remedy.
"""

from __future__ import annotations

import io
import os
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from importlib.util import find_spec

from pydantic import BaseModel

from adh.contract import JobSpec, is_media_modality
from adh.contract.families import distinct_families
from adh.llm.ollama import OLLAMA_PREFIX, is_ollama_id
from adh.settings import GENERATOR_MODELS_ENV, get_settings

# Weights take about this much more memory once loaded with their context window.
_LOADED_FACTOR = 1.5


@dataclass(frozen=True)
class Check:
    name: str
    ok: bool
    detail: str
    remedy: str = ""
    fatal: bool = True  # False: worth knowing, but the run can go on


@dataclass(frozen=True)
class ModelRoles:
    """Which model does what in a job, after environment overrides."""

    planner: str | None
    writers: tuple[str, ...]
    judges: tuple[str, ...]

    @classmethod
    def for_job(cls, spec: JobSpec, *, planner: str | None) -> "ModelRoles":
        settings = get_settings()
        return cls(
            planner=planner,
            writers=settings.generator_models or tuple(spec.generator_models or ()),
            judges=settings.judge_models or tuple(spec.judge_config.models),
        )

    @property
    def all(self) -> tuple[str, ...]:
        first = (self.planner,) if self.planner else ()
        return tuple(dict.fromkeys((*first, *self.writers, *self.judges)))

    def must_see(self, model_id: str) -> bool:
        """The writer and the judges look at the asset; the planner only reads the goal."""
        return model_id in self.writers or model_id in self.judges


def check_job(spec: JobSpec, roles: ModelRoles) -> list[Check]:
    """Everything that can be checked in a second or two, without asking a model."""
    media = is_media_modality(spec.modality)
    checks: list[Check] = []
    if not roles.writers and not media:
        checks.append(
            Check(
                "writer model",
                False,
                "no model is configured to write the records",
                f"set generator_models in the spec or {GENERATOR_MODELS_ENV}, use --local for "
                "models on this machine, or --offline for template records",
            )
        )
    elif not roles.writers:
        checks.append(
            Check(
                "caption model",
                False,
                "captions will be the sources' own titles and tags; no model looks at the assets",
                f"set generator_models in the spec or {GENERATOR_MODELS_ENV}, or use --local",
                fatal=False,
            )
        )
    if roles.judges and len(distinct_families(list(roles.judges))) < 2:
        checks.append(
            Check(
                "judge panel",
                False,
                f"all judges come from one model family: {', '.join(roles.judges)}",
                "name judges trained by different makers, e.g. a Gemma and a Qwen",
                fatal=False,
            )
        )
    checks.extend(check_models(roles, media=media))
    return checks


def check_models(roles: ModelRoles, *, media: bool) -> list[Check]:
    """Whether every model in ``roles`` is there, and can see if it has to."""
    checks: list[Check] = [_media_extra()] if media else []
    local = [m for m in roles.all if is_ollama_id(m)]
    if local:
        checks.extend(_check_ollama(local, sees=roles.must_see if media else lambda _m: False))
    checks.extend(_check_hosted(m) for m in roles.all if not is_ollama_id(m))
    return checks


# ------------------------------------------------------------------- quick checks
def _media_extra() -> Check:
    missing = [m for m in ("httpx", "PIL", "av") if find_spec(m) is None]
    return Check(
        "media tools",
        not missing,
        f"missing: {', '.join(missing)}" if missing else "installed",
        "uv sync --extra media" if missing else "",
    )


def _check_ollama(model_ids: Iterable[str], *, sees: Callable[[str], bool]) -> list[Check]:
    try:
        import ollama
    except ImportError:
        return [Check("ollama", False, "langchain-ollama is missing", "uv sync --extra agents")]
    client = ollama.Client(timeout=15)
    try:
        installed = {m.model: m.size or 0 for m in client.list().models}
    except Exception as exc:  # noqa: BLE001 - any failure here means "not reachable"
        return [
            Check(
                "ollama",
                False,
                f"no answer from the Ollama server ({exc})",
                "start it with `ollama serve`, or point OLLAMA_HOST at it",
            )
        ]
    checks: list[Check] = []
    size = 0
    for model_id in model_ids:
        name = model_id[len(OLLAMA_PREFIX) :]
        full = name if ":" in name else f"{name}:latest"
        if full not in installed:
            checks.append(Check(model_id, False, "not downloaded", f"ollama pull {name}"))
            continue
        size += installed[full]
        blind = sees(model_id) and "vision" not in (client.show(full).capabilities or [])
        checks.append(
            Check(
                model_id,
                not blind,
                "cannot see images" if blind else f"downloaded ({installed[full] / 1e9:.1f} GB)",
                "use a vision model, e.g. ollama:qwen3-vl:4b-instruct" if blind else "",
            )
        )
    memory = _total_memory()
    if memory and size * _LOADED_FACTOR > memory:
        checks.append(
            Check(
                "memory",
                False,
                f"the models need about {size * _LOADED_FACTOR / 1e9:.0f} GB together; this "
                f"machine has {memory / 1e9:.0f} GB",
                "start Ollama with OLLAMA_MAX_LOADED_MODELS=1 (slower), or use smaller models",
                fatal=False,
            )
        )
    return checks


def _total_memory() -> int:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, OSError, ValueError):  # not every platform reports it
        return 0


def _check_hosted(model_id: str) -> Check:
    from adh.llm import build_chat_model

    try:
        build_chat_model(model_id)
    except Exception as exc:  # noqa: BLE001 - usually a missing key; its message says so
        reason = str(exc).strip().splitlines()[0][:200] if str(exc).strip() else repr(exc)
        return Check(
            model_id,
            False,
            f"cannot be used: {reason}",
            "set the provider's API key, or run with --local to use models on this machine",
        )
    return Check(model_id, True, "configured")


# --------------------------------------------------------------------- live probe
class _Colour(BaseModel):
    colour: str


class _Sum(BaseModel):
    total: int


def ask_model(model_id: str, *, show_picture: bool) -> Check:
    """One tiny question with one right answer, asked the way the pipeline asks."""
    from langchain_core.messages import HumanMessage

    from adh.llm import as_unavailable, ask_structured, build_chat_model

    started = time.monotonic()
    try:
        model = build_chat_model(model_id, temperature=0.0)
        if show_picture:
            prompt = 'What colour is this picture? Reply as JSON: {"colour": "<one word>"}'
            content = [_red_picture(), {"type": "text", "text": prompt}]
            reply, _ = ask_structured(
                model, [HumanMessage(content=content)], _Colour, max_tokens=40
            )
            right, answer = "red" in reply.colour.lower(), reply.colour
        else:
            prompt = 'What is 17 + 25? Reply as JSON: {"total": <number>}'
            reply, _ = ask_structured(model, [HumanMessage(content=prompt)], _Sum, max_tokens=40)
            right, answer = reply.total == 42, str(reply.total)
    except Exception as exc:  # noqa: BLE001 - a diagnosis, never a crash
        return Check(f"{model_id} answers", False, str(as_unavailable(exc, model_id) or exc))
    took = time.monotonic() - started
    what = "sees a red picture" if show_picture else "adds 17 and 25"
    return Check(
        f"{model_id} answers",
        right,
        f"{what}: said {answer!r} in {took:.0f} s",
        "" if right else "this model is too weak or misconfigured for the job",
    )


def _red_picture() -> dict:
    import base64

    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (448, 448), (220, 20, 20)).save(buffer, "JPEG")
    data = base64.b64encode(buffer.getvalue()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}"}}


def render_checks(checks: Iterable[Check]) -> str:
    lines = []
    for check in checks:
        mark = "ok  " if check.ok else ("FAIL" if check.fatal else "note")
        lines.append(f"  {mark}  {check.name}: {check.detail}")
        if check.remedy and not check.ok:
            lines.append(f"        fix: {check.remedy}")
    return "\n".join(lines)
