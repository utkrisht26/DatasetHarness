"""Telling "the model is down" apart from "the model answered badly".

The difference decides what happens to a record. A bad answer is a verdict: reject it
and move on. An outage is not: nothing was judged, so the work must stay undone and be
retried later. Mixing the two is how a five-minute provider outage turns into an empty
dataset marked complete.
"""

from __future__ import annotations

from enum import Enum


class Outage(Enum):
    PERMANENT = "permanent"  # wrong key, no credit, unknown model: retrying cannot help
    TRANSIENT = "transient"  # unreachable, overloaded, timed out: may pass


class ModelUnavailableError(RuntimeError):
    """A configured model could not be used at all; no judgement about the input."""

    def __init__(
        self, message: str, *, model_id: str = "", kind: Outage = Outage.TRANSIENT
    ) -> None:
        super().__init__(message)
        self.model_id = model_id
        self.kind = kind


_PERMANENT_STATUS = frozenset({401, 402, 403, 404})
_TRANSIENT_STATUS = frozenset({408, 425, 429})
# SDK exceptions matched by name, so no provider SDK has to be importable here.
_CONNECTION_NAMES = frozenset(
    {
        "APIConnectionError",
        "APITimeoutError",
        "ConnectError",
        "ConnectTimeout",
        "ReadTimeout",
        "WriteTimeout",
        "PoolTimeout",
        "ReadError",
        "RemoteProtocolError",
    }
)


def classify_outage(exc: BaseException) -> Outage | None:
    """The kind of outage ``exc`` signals, or ``None`` for any other failure.

    A 4xx about the request itself (too long, unsupported field) is ``None``: another
    input may work, so it must not stop a run.
    """
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        kind = _classify_one(current)
        if kind is not None:
            return kind
        current = current.__cause__ or current.__context__
    return None


def _classify_one(exc: BaseException) -> Outage | None:
    if isinstance(exc, ModelUnavailableError):
        return exc.kind
    status = _status(exc)
    if status is not None:
        if status in _PERMANENT_STATUS or getattr(exc, "code", None) == "insufficient_quota":
            return Outage.PERMANENT
        # Below zero: Ollama's code for a model process that died in the middle of a reply,
        # typically for lack of memory. It starts a new one for the next request.
        if status in _TRANSIENT_STATUS or status >= 500 or status < 0:
            return Outage.TRANSIENT
        if status >= 400:
            return None
    if isinstance(exc, (ConnectionError, TimeoutError)):
        return Outage.TRANSIENT
    if any(cls.__name__ in _CONNECTION_NAMES for cls in type(exc).__mro__):
        return Outage.TRANSIENT
    return None


def is_refused_request(exc: BaseException) -> bool:
    """Whether the provider works but turned down this particular request (a 4xx)."""
    status = _status(exc)
    return status is not None and 400 <= status < 500 and classify_outage(exc) is None


def _status(exc: BaseException) -> int | None:
    status = getattr(exc, "status_code", None)
    if not isinstance(status, int):
        status = getattr(getattr(exc, "response", None), "status_code", None)
    return status if isinstance(status, int) else None


def as_unavailable(exc: BaseException, model_id: str) -> ModelUnavailableError | None:
    """``exc`` as a :class:`ModelUnavailableError` with a remedy, or ``None``."""
    kind = classify_outage(exc)
    if kind is None:
        return None
    if isinstance(exc, ModelUnavailableError):
        return exc
    return ModelUnavailableError(
        f"{model_id} is unavailable: {exc}{_remedy(exc, model_id)}", model_id=model_id, kind=kind
    )


def _remedy(exc: BaseException, model_id: str) -> str:
    if not model_id.startswith("ollama:"):
        return ""
    name = model_id.split(":", 1)[1]
    if getattr(exc, "status_code", None) == 404:
        return f" (fix: ollama pull {name})"
    if isinstance(exc, ConnectionError) or type(exc).__name__ in _CONNECTION_NAMES:
        return " (fix: start it with `ollama serve`, or set OLLAMA_HOST)"
    return ""
