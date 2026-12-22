"""Local open-weight models through Ollama: the no-API-key path.

``ollama:<model>`` ids (``"ollama:gemma3:4b"``) are served by the Ollama daemon at
``OLLAMA_HOST`` (default ``http://127.0.0.1:11434``). This uses Ollama's native API, not
its OpenAI-compatible one, for two reasons that both decide whether a small model is
reliable:

* **Context window.** Ollama defaults to about 4096 tokens and silently drops whatever
  does not fit, so a long prompt loses its instructions without any error. The native
  API takes ``num_ctx`` per request (``ADH_OLLAMA_NUM_CTX``, default 8192).
* **Schema-constrained output.** ``format=<json schema>`` restricts decoding to replies
  that match the schema, so even a 4B model cannot return malformed JSON.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from adh.settings import get_settings

if TYPE_CHECKING:  # pragma: no cover - typing only
    from langchain_core.language_models.chat_models import BaseChatModel

OLLAMA_PREFIX = "ollama:"
# Keep weights loaded between calls: a generator and a judge alternate on every record,
# and reloading a model from disk costs more than the call itself.
_KEEP_ALIVE = "30m"
# Without a cap a small model that loses the thread writes until the context is full.
_DEFAULT_MAX_TOKENS = 1024
# Per-call names used across the harness -> Ollama's option names.
_OPTION_NAMES = {
    "temperature": "temperature",
    "top_p": "top_p",
    "max_tokens": "num_predict",
    "seed": "seed",
}


def is_ollama_id(model_id: str) -> bool:
    return model_id.strip().lower().startswith(OLLAMA_PREFIX)


def build_ollama_model(model_id: str, **kwargs: Any) -> "BaseChatModel":
    """Chat model for an ``ollama:<model>`` id; accepts the harness's common params."""
    try:
        from langchain_ollama import ChatOllama
    except ImportError as exc:  # pragma: no cover - exercised only without the extra
        raise RuntimeError(
            "Local models require langchain-ollama; install with: pip install 'adh[agents]'"
        ) from exc

    class LocalChatModel(ChatOllama):
        """``ChatOllama`` that takes ``max_tokens``/``temperature``/… per call.

        Upstream forwards unknown per-call kwargs to the HTTP client (a ``TypeError``),
        and an explicit ``options`` dict replaces the configured one, losing ``num_ctx``.
        """

        def _chat_params(self, messages: Any, stop: Any = None, **call: Any) -> dict[str, Any]:
            overrides = {
                option: call.pop(name)
                for name, option in _OPTION_NAMES.items()
                if call.get(name) is not None
            }
            for name in _OPTION_NAMES:
                call.pop(name, None)
            if call.get("format") is not None:
                # A schema-constrained reply has no room for a thinking preamble.
                call.setdefault("reasoning", False)
            params = super()._chat_params(messages, stop, **call)
            options = {**params["options"], **overrides}
            # Prompt and reply share the window; leave at least half for the prompt.
            options["num_predict"] = min(options["num_predict"], options["num_ctx"] // 2)
            params["options"] = options
            return params

    timeout = kwargs.pop("timeout", None)
    if "max_tokens" in kwargs:
        kwargs["num_predict"] = kwargs.pop("max_tokens")
    kwargs.pop("api_key", None)
    kwargs.setdefault("num_ctx", get_settings().ollama_num_ctx)
    kwargs.setdefault("num_predict", _DEFAULT_MAX_TOKENS)
    kwargs.setdefault("keep_alive", _KEEP_ALIVE)
    return LocalChatModel(
        model=model_id.strip()[len(OLLAMA_PREFIX) :],
        client_kwargs={"timeout": timeout} if timeout else {},
        **kwargs,
    )


def accepts_json_schema(model: Any) -> bool:
    """True when ``model`` can be constrained with ``format=<json schema>``."""
    try:
        from langchain_ollama import ChatOllama
    except ImportError:  # pragma: no cover - exercised only without the extra
        return False
    return isinstance(model, ChatOllama)
