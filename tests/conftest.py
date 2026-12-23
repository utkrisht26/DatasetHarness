"""Shared fixtures: paths to repo fixtures and a minimal-but-valid Job Spec dict."""

from __future__ import annotations

import copy
import logging
import os
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _isolate_process_environ():
    """Snapshot ``os.environ`` per test and restore it afterwards.

    The in-process CLI tests call ``main()``, whose ``load_dotenv()`` injects the
    repo's real deployment config (model ladders, judge panels, provider keys)
    into the live process environment. Without this guard, any test running after
    a CLI test silently inherits that config — e.g. the no-override heuristic
    fallbacks in build_generator/build_judge become unreachable.
    """
    snapshot = os.environ.copy()
    try:
        yield
    finally:
        os.environ.clear()
        os.environ.update(snapshot)


@pytest.fixture(autouse=True)
def _no_developer_configuration(monkeypatch, _isolate_process_environ):
    """Run every test as if on a clean machine: no .env, no keys, no live discovery ports.

    ``main()`` loads the repo ``.env``, and a developer's shell may export the same
    variables. Either way the code under test would pick up real provider keys and
    model ladders and make live, billed calls (``adh discover`` hung on one). Tests
    that need configuration set it explicitly with ``monkeypatch.setenv``.
    """
    import dotenv

    import adh.runtime
    from adh.search import InMemoryDatasetRegistry, InMemorySearchProvider

    monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **k: False)
    for name in list(os.environ):
        if (
            name.startswith(_DEVELOPER_ENV_PREFIXES)
            or name in _DEVELOPER_ENV_NAMES
            # An outbound proxy changes who resolves names and which peer we connect to.
            or name.lower().endswith("_proxy")
        ):
            monkeypatch.delenv(name)
    # The live ports query the web and the HF Hub even without a key; discovery under test
    # runs on the deterministic in-memory ports instead.
    real_live_ports = adh.runtime.live_ports
    monkeypatch.setattr(
        adh.runtime,
        "live_ports",
        lambda *_: (InMemorySearchProvider(), InMemoryDatasetRegistry()),
    )
    return real_live_ports


@pytest.fixture
def real_live_ports(_no_developer_configuration):
    """The function the guard above replaces, for the tests that are about it."""
    return _no_developer_configuration


_DEVELOPER_ENV_PREFIXES = ("ADH_",)
_DEVELOPER_ENV_NAMES = frozenset(
    {
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "OPENROUTER_API_KEY",
        "TAVILY_API_KEY",
        "PEXELS_API_KEY",
        "OPENVERSE_API_KEY",
        "HF_TOKEN",
    }
)


@pytest.fixture(autouse=True)
def _no_network_lookups(monkeypatch):
    """Every name resolves to a public address and every robots.txt is open.

    The crawler looks both up before it hands a URL to the (fake) browser, so without
    this its tests pass or fail with the machine's DNS. Tests about the lookups
    themselves inject their own resolver or rules.
    """

    async def resolve(_host: str) -> list[str]:
        return ["93.184.216.34"]

    monkeypatch.setattr("adh.channels.web.internal.service._default_host_resolver", resolve)
    monkeypatch.setattr("adh.net.httpfetch._fetch_robots_text", lambda _netloc: "User-agent: *")


@pytest.fixture(autouse=True)
def _isolate_adh_logger():
    """Keep the process-global ``adh`` logger from leaking across tests.

    ``configure_logging`` (called by ``adh`` CLI tests via ``main()``) installs a
    handler bound to the current ``sys.stderr`` — which pytest's capture closes at
    test end, so a stale handler would poison later tests with "I/O on closed
    file" errors and make idempotency hide freshly-configured streams. Strip the
    harness-managed handlers before each test and restore the exact state after.
    """
    logger = logging.getLogger("adh")
    saved = (logger.handlers[:], logger.level, logger.propagate)
    logger.handlers[:] = [h for h in logger.handlers if not getattr(h, "_adh_managed", False)]
    try:
        yield
    finally:
        logger.handlers[:], logger.level, logger.propagate = saved


@pytest.fixture
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture
def example_spec_path() -> Path:
    return REPO_ROOT / "examples" / "rust_async_macros.yaml"


def _minimal_spec() -> dict:
    """A Tier-2 spec that satisfies every hard invariant (used as an editable base)."""
    return {
        "name": "demo",
        "description": "demo dataset",
        "motivation": "test",
        "intended_uses": ["supervised-fine-tuning"],
        "verifiability_tier": 2,
        "task_categories": ["question-answering"],
        "languages": ["en"],
        "target_size": {"records": 100},
        "record_schema_ref": "./schemas/qa_record.schema.json",
        "allowed_licenses": ["MIT", "Apache-2.0"],
        "generator_models": ["anthropic:claude-haiku-4-5"],
        "judge_config": {
            "models": ["anthropic:claude-sonnet-4-6", "openai:gpt-judge"],
            "min_score": 3.5,
        },
        "decontaminate_against": ["./eval/heldout_rust_qa.jsonl"],
        "output_license": "MIT",
        "splits": {"train": 0.9, "validation": 0.05, "test": 0.05},
    }


@pytest.fixture
def minimal_spec_dict() -> dict:
    return copy.deepcopy(_minimal_spec())
