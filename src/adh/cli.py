"""``adh`` command-line entry point.

Subcommands:
  * ``adh make <spec.yaml>``      — spec to finished dataset in one command, resumable.
  * ``adh doctor [spec.yaml]``    — check that every model and tool a run needs works.
  * ``adh validate <spec.yaml>``  — load + contract-check a Job Spec.
  * ``adh discover <spec.yaml>``  — run Source Discovery and print the ranked plan.
  * ``adh run <spec.yaml>``       — run Engine A end-to-end (with the approval gate).
  * ``adh build <spec.yaml>``     — run Engine B over an Engine A run dir -> dataset.

The CLI is policy on top of the :func:`adh.orchestration.run_engine_a` /
:func:`adh.orchestration.run_engine_b` mechanisms: it prompts a human at the approval
gate (unless ``--autonomous``/``--yes``) and wires the live channels + generation/judge
models when their optional extras are installed.

Exit codes: 0 done; 1 failed (the message says why); 3 finished below the target; 4 paused
because a model or a limit stopped it, so the same command continues later; 130 interrupted.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from pydantic import ValidationError

from adh.contract import (
    JobSpec,
    JobSpecError,
    check_job_spec,
    is_media_modality,
    load_job_spec,
    spec_base_dir,
)
from adh.delivery import (
    NotPublishableError,
    PublishRefusedError,
    assert_publishable,
    default_hub_client,
    evaluate_dataset,
    publish_dataset,
)
from adh.llm import ModelUnavailableError, UsageTracker
from adh.logconfig import configure_logging
from adh.net import SourceExhaustedError
from adh.discovery import (
    ApprovalDecision,
    AutoApprover,
    CallbackApprover,
    PlanningError,
    render_plan,
)
from adh.generation import HeuristicGenerator
from adh.orchestration import make_dataset, run_coverage_loop, run_engine_a, run_engine_b
from adh.preflight import ModelRoles, ask_model, check_job, render_checks
from adh.verification import HeuristicJudge
from adh.runtime import channels_for, live_agent_factory, live_channels
from adh.settings import (
    DISCOVERY_MODEL_ENV,
    LOCAL_JUDGES,
    LOCAL_WRITER,
    SERVICE_API_KEY_ENV,
    get_settings,
    load_dotenv_file,
    use_local_models,
)

EXIT_OK, EXIT_FAILED, EXIT_SHORT, EXIT_PAUSED, EXIT_INTERRUPTED = 0, 1, 3, 4, 130
_EXIT_FOR = {"complete": EXIT_OK, "short": EXIT_SHORT, "paused": EXIT_PAUSED}


def _interactive_decision(plan) -> ApprovalDecision:
    print(render_plan(plan))
    print(
        "\nApprove sources to fetch: [a]ll / [n]one / comma-separated numbers "
        "(synthesis aspects always proceed unless you choose none):"
    )
    raw = input("> ").strip().lower()
    if raw in ("a", "all", ""):
        ids = frozenset(s.source_id for s in plan.sources)
        return ApprovalDecision(ids, approve_synthesis=True, reason="interactive: all")
    if raw in ("n", "none"):
        return ApprovalDecision(frozenset(), approve_synthesis=False, reason="interactive: none")
    chosen = set()
    for tok in raw.replace(" ", "").split(","):
        if tok.isdigit():
            i = int(tok) - 1
            if 0 <= i < len(plan.sources):
                chosen.add(plan.sources[i].source_id)
    return ApprovalDecision(frozenset(chosen), approve_synthesis=True, reason="interactive: subset")


def _cmd_validate(args: argparse.Namespace) -> int:
    spec = load_job_spec(args.spec)
    report = check_job_spec(spec, base_dir=spec_base_dir(args.spec, spec))
    print(f"Job spec {spec.name!r}: structural validation OK (tier {int(spec.verifiability_tier)})")
    for w in report.warnings:
        print(f"  warning: {w}")
    for e in report.errors:
        print(f"  ERROR: {e}")
    if not report.ok:
        return 1
    print("  filesystem checks OK")
    return 0


def _discovery_model_from_args(args: argparse.Namespace, spec: JobSpec) -> str | None:
    """The model that plans discovery, or None for heuristic-only discovery.

    A chosen model wins (``--discovery-model``, then its variable). Otherwise the job's own
    writer plans too: whoever configured one model should not need a key for another.
    """
    if getattr(args, "no_llm", False) or getattr(args, "offline", False):
        return None
    chosen = getattr(args, "discovery_model", None) or os.environ.get(DISCOVERY_MODEL_ENV)
    if chosen:
        return chosen
    settings = get_settings()
    writers = settings.generator_models or tuple(spec.generator_models or ())
    return writers[0] if writers else settings.discovery_model


def _load_spec(args: argparse.Namespace) -> JobSpec:
    if getattr(args, "local", False):
        use_local_models()
    return load_job_spec(args.spec)


def _approver(args: argparse.Namespace, spec: JobSpec):
    if args.autonomous or args.yes or not spec.discovery.approval_gate:
        return AutoApprover()
    if not sys.stdin.isatty():
        raise JobSpecError(
            "the spec asks for approval of its sources (discovery.approval_gate), but there is "
            "no terminal to ask in; pass --yes to approve them all"
        )
    return CallbackApprover(_interactive_decision)


def _live_agent(args: argparse.Namespace, spec, usage: UsageTracker):
    model = _discovery_model_from_args(args, spec)
    return live_agent_factory(model, channels=channels_for(spec))(usage)


def _cmd_discover(args: argparse.Namespace) -> int:
    spec = _load_spec(args)
    work_dir = Path("./runs") / (spec.job_id or spec.name)
    usage = UsageTracker()
    agent = _live_agent(args, spec, usage)
    plan = agent.discover(spec, work_dir=work_dir)
    print(render_plan(plan))
    print(f"\ndiscovery LLM spend: {usage.total.total_tokens} token(s)")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    spec = _load_spec(args)
    work_dir = args.work_dir or f"./runs/{spec.job_id or spec.name}"

    approver = _approver(args, spec)

    usage = UsageTracker()
    agent = _live_agent(args, spec, usage)

    channels = {} if args.no_fetch else live_channels(channels_for(spec))
    try:
        result = run_engine_a(
            spec,
            work_dir=work_dir,
            approver=approver,
            channels=channels,
            resume=not args.fresh,
            usage=usage,
            agent=agent,
        )
    finally:
        # We created the live channels here, so we tear down their browsers here
        # (the web channel owns a background event loop + AsyncWebCrawler).
        for channel in channels.values():
            close = getattr(channel, "close", None)
            if callable(close):
                close()
    print(f"\nEngine A finished: exit_reason={result.exit_reason!r}")
    print(f"  corpus chunks:      {result.n_chunks}")
    print(f"  synthesis handoffs: {result.n_handoffs}")
    print(f"  discovery tokens:   {usage.total.total_tokens}")
    print(f"  metrics:            {result.metrics.to_dict()}")
    print(f"  manifest:           {result.manifest_path}")
    print(f"  lineage:            {result.lineage_path}")
    print(f"  summary:            {result.summary_path}")
    if result.exit_reason == "completed":
        return EXIT_OK
    return EXIT_FAILED if result.exit_reason == "no_sources" else EXIT_PAUSED


def _cmd_build(args: argparse.Namespace) -> int:
    """Run Engine B (synthesis + curation) over an Engine A run directory."""
    spec = _load_spec(args)
    work_dir = args.work_dir or f"./runs/{spec.job_id or spec.name}"
    if not Path(work_dir, "manifest.jsonl").exists():
        print(
            f"[adh] no Engine A output at {work_dir}/manifest.jsonl — run `adh run {args.spec}` first",
            file=sys.stderr,
        )
        return 1
    base_dir = spec_base_dir(args.spec, spec)
    offline = args.offline
    if not offline and not _ready_to_write(spec):
        return EXIT_FAILED
    result = run_engine_b(
        spec,
        work_dir=work_dir,
        generator=_offline_generator(spec) if offline else None,
        judge=HeuristicJudge() if offline else None,
        resume=not args.fresh,
        schema_base_dir=base_dir,
    )
    c = result.counts
    print(f"\nEngine B finished: exit_reason={result.exit_reason!r}")
    print(
        f"  records:      {result.n_records}  (from {c.get('generated', 0)} generated, "
        f"accept rate {c.get('accept_rate', 0.0):.1%})"
    )
    print(f"  by split:     {result.delivery.counts_by_split}")
    print(
        f"  dropped:      quality={c.get('dropped_quality', 0)} verifier={c.get('dropped_verifier', 0)} "
        f"jury={c.get('dropped_jury', 0)} dup={c.get('duplicates', 0)} dead={c.get('dead_lettered', 0)}"
    )
    print(f"  skipped:      {c.get('skipped_grounding', 0)} seed(s) with non-substantive grounding")
    print(f"  metrics:      {result.metrics.to_dict()}")
    print(f"  dataset:      {result.dataset_dir}  ({result.delivery.format})")
    if result.docs:
        print(f"  docs:         {', '.join(p.name for p in result.docs)}")
    if result.coverage.thin_aspects:
        print(f"  thin aspects (re-discover candidates): {list(result.coverage.thin_aspects)}")
    for note in result.notes:
        print(f"  note:         {note}")
    if result.exit_reason == "completed":
        return EXIT_OK
    return EXIT_FAILED if result.exit_reason == "no_records" else EXIT_PAUSED


def _ready_to_write(spec: JobSpec) -> bool:
    """Whether a writer is configured; template records are only made when asked for."""
    roles = ModelRoles.for_job(spec, planner=None)
    if roles.writers or is_media_modality(spec.modality):
        return True
    [check] = [c for c in check_job(spec, ModelRoles(None, (), ())) if c.fatal]
    print(f"[adh] {check.detail}\n      fix: {check.remedy}", file=sys.stderr)
    return False


def _offline_generator(spec: JobSpec):
    from adh.generation.media_packager import MediaPackager

    return MediaPackager() if is_media_modality(spec.modality) else HeuristicGenerator()


def _cmd_doctor(args: argparse.Namespace) -> int:
    """Check every model and tool a run needs, and ask each model one small question."""
    if args.spec:
        spec = _load_spec(args)
        roles = ModelRoles.for_job(spec, planner=_discovery_model_from_args(args, spec))
        print(f"Checking what {spec.name!r} needs:")
        checks = check_job(spec, roles)
        media = is_media_modality(spec.modality)
    else:
        from adh.preflight import check_models

        roles = ModelRoles(LOCAL_WRITER, (LOCAL_WRITER,), LOCAL_JUDGES)
        print("No spec given; checking the default local models:")
        checks, media = check_models(roles, media=True), True
    print(render_checks(checks))
    if any(c.fatal and not c.ok for c in checks):
        return EXIT_FAILED
    if args.quick:
        return EXIT_OK
    print("Asking each model one question (the first one also loads it):")
    failed = False
    for model_id in roles.all:
        answer = ask_model(model_id, show_picture=media and roles.must_see(model_id))
        print(render_checks([answer]), flush=True)
        failed = failed or not answer.ok
    print("\nNot ready." if failed else "\nReady.")
    return EXIT_FAILED if failed else EXIT_OK


def _cmd_make(args: argparse.Namespace) -> int:
    """Spec to finished dataset: discover, acquire, build, and top up to the target."""
    spec = _load_spec(args)
    work_dir = Path(args.work_dir or f"./runs/{spec.job_id or spec.name}")
    planner = _discovery_model_from_args(args, spec)
    approver = _approver(args, spec)
    if not args.offline:
        checks = check_job(spec, ModelRoles.for_job(spec, planner=planner))
        if any(not c.ok for c in checks):
            print(render_checks(c for c in checks if not c.ok), file=sys.stderr)
        if any(c.fatal and not c.ok for c in checks):
            print("[adh] nothing was started; fix the above and run it again", file=sys.stderr)
            return EXIT_FAILED

    usage = UsageTracker()
    channels = live_channels(channels_for(spec))
    try:
        result = make_dataset(
            spec,
            work_dir=work_dir,
            agent=_live_agent(args, spec, usage),
            channels=channels,
            approver=approver,
            generator=_offline_generator(spec) if args.offline else None,
            judge=HeuristicJudge() if args.offline else None,
            discovery_usage=usage,
            schema_base_dir=spec_base_dir(args.spec, spec),
            fresh=args.fresh,
        )
    finally:
        for channel in channels.values():
            close = getattr(channel, "close", None)
            if callable(close):
                close()

    print(f"\n{result.outcome}: {result.records} of {result.target} record(s)", end="")
    print("" if result.outcome == "complete" else f" — {result.reason}")
    if result.build is not None:
        counts = result.build.counts
        print(f"  dataset:   {result.build.dataset_dir}")
        print(f"  by split:  {result.build.delivery.counts_by_split}")
        print(
            f"  passed over: {counts.get('skipped_grounding', 0)} off topic or unusable, "
            f"{counts.get('dropped_jury', 0)} rejected by the judges, "
            f"{counts.get('dropped_verifier', 0)} failed the format check, "
            f"{counts.get('duplicates', 0)} duplicate(s)"
        )
        if args.offline:
            print("  note:      --offline: no model wrote or judged these records")
    notes = [*result.notes, *(result.build.notes if result.build else [])]
    if result.outcome != "complete":
        for note in dict.fromkeys(notes):
            print(f"  note:      {note}")
    if result.outcome == "paused":
        print(f"  Run {_continue_with(args)} to continue; nothing finished is lost.")
    return _EXIT_FOR.get(result.outcome, EXIT_FAILED)


def _continue_with(args: argparse.Namespace) -> str:
    """What picks a stopped run up again; --fresh once more would throw it away."""
    if getattr(args, "fresh", False):
        return "the same command again without --fresh"
    return "the same command again"


def _cmd_publish(args: argparse.Namespace) -> int:
    """Quality-gate a built dataset, then upload it to the Hub (private by default)."""
    spec = load_job_spec(args.spec)
    work_dir = args.work_dir or f"./runs/{spec.job_id or spec.name}"
    dataset_dir = Path(work_dir) / "dataset"
    if not dataset_dir.is_dir():
        print(
            f"[adh] no dataset at {dataset_dir} — run `adh build {args.spec}` first",
            file=sys.stderr,
        )
        return 1

    base_dir = spec_base_dir(args.spec, spec)
    try:
        schema: dict | None = None
        if spec.record_schema_ref:
            schema_ref = Path(spec.record_schema_ref)
            if not schema_ref.is_absolute():
                schema_ref = base_dir / schema_ref
            schema = json.loads(schema_ref.read_text(encoding="utf-8"))
        references = None
        if spec.decontaminate_against:
            references = [
                ref if Path(ref).is_absolute() else base_dir / ref
                for ref in spec.decontaminate_against
            ]

        report = evaluate_dataset(dataset_dir, schema=schema, references=references)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"[adh] could not evaluate {dataset_dir}: {exc}", file=sys.stderr)
        return 1

    print(f"Quality gate for {dataset_dir}:")
    print(f"  records:      {report.total_records}  ({report.counts_by_split})")
    print(f"  duplicate rate: {report.duplicate_rate:.1%}")
    print(
        f"  schema pass:  {report.schema_validation_pass_rate:.1%}  "
        f"contamination residuals: {report.contamination_residual_count}  "
        f"pii residuals: {report.pii_residual_count}"
    )
    if getattr(report, "unknown_license_assets", 0):
        print(
            f"  unknown-license assets: {report.unknown_license_assets}  "
            "(public upload requires --allow-unknown-licenses)"
        )
    for warning in report.warnings:
        print(f"  warning:     {warning}")
    try:
        assert_publishable(report, min_records=args.min_records)
    except NotPublishableError as exc:
        for reason in exc.reasons:
            print(f"  BLOCKED: {reason}", file=sys.stderr)
        print(
            "[adh] refusing to publish — fix the gate failures above or adjust --min-records",
            file=sys.stderr,
        )
        return 1

    try:
        result = publish_dataset(
            dataset_dir,
            repo_id=args.repo_id,
            license=spec.output_license,
            private=not args.public,
            client=None if args.dry_run else default_hub_client(),
            dry_run=args.dry_run,
            allow_unknown_licensed_assets=args.allow_unknown_licenses,
            task_categories=list(spec.task_categories),
            languages=list(spec.languages),
            commit_message=args.message
            or "Publish dataset generated by the Agentic Dataset Harness",
        )
    except PublishRefusedError as exc:
        # typed refusal: the two-layer license policy's distribution consent gate
        print(f"[adh] {exc}", file=sys.stderr)
        return 1
    except RuntimeError as exc:  # e.g. missing 'huggingface_hub' extra
        print(f"[adh] publishing unavailable: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # auth/network failures mid-upload: clean CLI error
        print(f"[adh] upload failed: {exc}", file=sys.stderr)
        return 1
    access = "public" if args.public else "private"
    if result.dry_run:
        print(
            f"\nDry run: would upload {len(result.uploads)} file(s) to {args.repo_id} ({access}):"
        )
        for item in result.uploads:
            print(f"  {item.repo_path}")
    else:
        print(f"\nPublished {len(result.uploads)} file(s) to {args.repo_id} ({access})")
        print(f"  repo: {result.url}")
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    """Run the gateway service: crawl + runs routers under one origin (/api/*)."""
    try:
        import uvicorn

        from adh.service.app import create_app
        from adh.service.security import is_loopback_host
    except ImportError as exc:  # pragma: no cover - needs the serve extra
        print(
            f"[adh] service needs the serve extra: pip install 'adh[serve]' ({exc})",
            file=sys.stderr,
        )
        return 1
    if getattr(args, "local", False):
        use_local_models()
    api_key = get_settings().service_api_key_value
    if (
        not api_key
        and not is_loopback_host(args.host)
        and not getattr(args, "allow_unauthenticated", False)
    ):
        print(
            f"[adh] refusing unauthenticated service on {args.host!r}; set {SERVICE_API_KEY_ENV} "
            "or pass --allow-unauthenticated to acknowledge the risk",
            file=sys.stderr,
        )
        return 2
    from adh.channels.web.browser_setup import BrowserPreflight

    # Check the Playwright browser in the background at startup and, unless turned
    # off, install it with *this* interpreter so the build matches this Playwright.
    auto_install = not args.no_browser_install and os.environ.get(
        "ADH_AUTO_INSTALL_BROWSER", "1"
    ).strip().lower() not in ("0", "false", "no", "off")
    app = create_app(
        runs_dir=args.runs_dir,
        discovery_model=(
            None if args.no_llm else args.discovery_model or get_settings().discovery_model
        ),
        api_key=api_key,
        browser_preflight=BrowserPreflight(auto_install=auto_install),
    )
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


def _cmd_install_browser(args: argparse.Namespace) -> int:
    """Install (or verify) the Chromium build this environment's Playwright expects."""
    from adh.channels.web.browser_setup import BrowserPreflight, install_command

    print(f"[adh] checking the browser for {install_command().rsplit(' -m ', 1)[0]}")
    status = BrowserPreflight().run(install=not args.check)
    print(f"[adh] {status.state}: {status.message}")
    if status.executable:
        print(f"[adh] executable: {status.executable}")
    return 0 if status.state == "ready" else 1


def _cmd_crawl_serve(args: argparse.Namespace) -> int:
    """Run the legacy standalone crawl service (deprecated: use ``adh serve``)."""
    try:
        import uvicorn

        from adh.channels.web.app import create_app
    except ImportError as exc:  # pragma: no cover - needs the serve extra
        print(
            f"[adh] crawl service needs the serve extra: pip install 'adh[serve]' ({exc})",
            file=sys.stderr,
        )
        return 1
    print(
        "[adh] crawl-serve is deprecated; use `adh serve` (crawl moved to /api/crawl/*)",
        file=sys.stderr,
    )
    uvicorn.run(create_app(), host=args.host, port=args.port)
    return 0


def _logging_parent() -> argparse.ArgumentParser:
    """Shared ``--log-level`` / ``-v`` / ``-q`` flags for every subcommand.

    A parent parser so the flags work *after* the subcommand (``adh serve -v``),
    which is where users reach for them.
    """
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--log-level",
        default=None,
        metavar="LEVEL",
        help="log level (debug/info/warning/error); default INFO or $ADH_LOG_LEVEL",
    )
    common.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="verbose logging (DEBUG); shows tool results",
    )
    common.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="quiet logging (WARNING and above only)",
    )
    return common


def _level_from_args(args: argparse.Namespace) -> str | None:
    """Resolve the log level: explicit --log-level > -v > -q > env/default."""
    if args.log_level:
        return args.log_level
    if args.verbose:
        return "DEBUG"
    if args.quiet:
        return "WARNING"
    return None


def _cmd_loop(args: argparse.Namespace) -> int:
    """Run the coverage-gap loop (build -> re-discover thin aspects -> rebuild)."""
    spec = _load_spec(args)
    work_dir = args.work_dir or f"./runs/{spec.job_id or spec.name}"
    if not Path(work_dir, "manifest.jsonl").exists():
        print(
            f"[adh] no Engine A output at {work_dir}/manifest.jsonl — run `adh run {args.spec}` first",
            file=sys.stderr,
        )
        return 1

    approver = _approver(args, spec)

    usage = UsageTracker()
    agent = _live_agent(args, spec, usage)
    channels = {} if getattr(args, "no_fetch", False) else live_channels(channels_for(spec))
    base_dir = spec_base_dir(args.spec, spec)
    # --no-llm promises zero model calls: pin the deterministic collaborators so
    # neither the generator ladder nor the judge panel probes provider credentials.
    offline = getattr(args, "no_llm", False)
    try:
        outcome = run_coverage_loop(
            spec,
            work_dir=work_dir,
            agent=agent,
            channels=channels,
            approver=approver,
            generator=HeuristicGenerator() if offline else None,
            judge=HeuristicJudge() if offline else None,
            usage=usage,
            max_rounds=args.max_rounds,
            schema_base_dir=base_dir,
        )
    finally:
        for channel in channels.values():
            close = getattr(channel, "close", None)
            if callable(close):
                close()

    r = outcome.result
    c = r.counts
    print(f"\nCoverage loop finished: exit_reason={outcome.exit_reason!r} rounds={outcome.rounds}")
    print(f"  records:      {r.n_records}  (accept rate {c.get('accept_rate', 0.0):.1%})")
    print(f"  thin aspects: {list(outcome.thin_aspects) or 'none'}")
    if outcome.acquisitions:
        print(f"  acquisitions: {[a.exit_reason for a in outcome.acquisitions]}")
    for note in outcome.notes:
        print(f"  note:         {note}")
    print(f"  metrics:      {r.metrics.to_dict()}")
    print(f"  dataset:      {r.dataset_dir}  ({r.delivery.format})")
    if r.exit_reason == "completed":
        return EXIT_OK
    return EXIT_FAILED if r.exit_reason == "no_records" else EXIT_PAUSED


def _model_flags(parser: argparse.ArgumentParser, *, no_llm: str) -> None:
    parser.add_argument(
        "--discovery-model",
        default=None,
        help=f"model that plans the search (default: ${DISCOVERY_MODEL_ENV}, else the job's "
        "first generator model)",
    )
    parser.add_argument("--no-llm", action="store_true", help=no_llm)
    _local_flag(parser)


def _local_flag(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--local",
        action="store_true",
        help="use models on this machine through Ollama for every role; needs no API key "
        f"({', '.join(dict.fromkeys((LOCAL_WRITER, *LOCAL_JUDGES)))})",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="adh",
        description="Agentic Dataset Harness — Engine A (discover+acquire) + Engine B (synthesize+curate)",
    )
    common = _logging_parent()
    sub = parser.add_subparsers(dest="command", required=True)

    p_make = sub.add_parser(
        "make",
        parents=[common],
        help="spec to finished dataset in one command; run it again to continue",
    )
    p_make.add_argument("spec", help="path to a Job Spec YAML")
    p_make.add_argument("--work-dir", default=None, help="run directory (default ./runs/<job>)")
    p_make.add_argument("--fresh", action="store_true", help="start over instead of continuing")
    p_make.add_argument("--yes", action="store_true", help="approve all discovered sources")
    p_make.add_argument("--autonomous", action="store_true", help=argparse.SUPPRESS)
    p_make.add_argument(
        "--offline",
        action="store_true",
        help="no models at all: template records, for trying out the pipeline only",
    )
    _model_flags(p_make, no_llm="plan the search without a model")
    p_make.set_defaults(func=_cmd_make)

    p_doc = sub.add_parser(
        "doctor",
        parents=[common],
        help="check that every model and tool a run needs works",
    )
    p_doc.add_argument("spec", nargs="?", default=None, help="Job Spec to check for (optional)")
    p_doc.add_argument("--quick", action="store_true", help="do not ask the models anything")
    _model_flags(p_doc, no_llm="skip the planning model")
    p_doc.set_defaults(func=_cmd_doctor)

    p_val = sub.add_parser(
        "validate", parents=[common], help="validate a Job Spec against the contract"
    )
    p_val.add_argument("spec", help="path to a Job Spec YAML")
    p_val.set_defaults(func=_cmd_validate)

    p_disc = sub.add_parser(
        "discover", parents=[common], help="run source discovery and print the plan"
    )
    p_disc.add_argument("spec")
    _model_flags(p_disc, no_llm="heuristic-only discovery (no model calls)")
    p_disc.set_defaults(func=_cmd_discover)

    p_run = sub.add_parser("run", parents=[common], help="run Engine A end-to-end")
    p_run.add_argument("spec")
    p_run.add_argument("--work-dir", default=None, help="output directory (default ./runs/<job>)")
    p_run.add_argument("--yes", action="store_true", help="approve all discovered sources")
    p_run.add_argument("--autonomous", action="store_true", help="run without the approval gate")
    p_run.add_argument("--fresh", action="store_true", help="ignore prior state (no resume)")
    _model_flags(p_run, no_llm="heuristic-only discovery (no model calls)")
    p_run.add_argument(
        "--no-fetch",
        action="store_true",
        help="discovery + approval only; configure no acquisition channels",
    )
    p_run.set_defaults(func=_cmd_run)

    p_build = sub.add_parser(
        "build",
        parents=[common],
        help="run Engine B over an Engine A run dir -> dataset",
    )
    p_build.add_argument("spec")
    p_build.add_argument(
        "--work-dir", default=None, help="the Engine A run dir (default ./runs/<job>)"
    )
    p_build.add_argument(
        "--fresh", action="store_true", help="ignore prior Engine B state (no resume)"
    )
    p_build.add_argument(
        "--offline",
        action="store_true",
        help="no models: template records and a rule-based judge, for trying things out",
    )
    _local_flag(p_build)
    p_build.set_defaults(func=_cmd_build)

    p_loop = sub.add_parser(
        "loop",
        parents=[common],
        help="coverage-gap loop: build, re-discover thin aspects, re-acquire, rebuild",
    )
    p_loop.add_argument("spec")
    p_loop.add_argument(
        "--work-dir", default=None, help="the Engine A run dir (default ./runs/<job>)"
    )
    p_loop.add_argument(
        "--max-rounds",
        type=int,
        default=2,
        help="re-discovery round budget after the initial build (default 2)",
    )
    p_loop.add_argument("--yes", action="store_true", help="approve re-discovered sources")
    p_loop.add_argument("--autonomous", action="store_true", help="run without the approval gate")
    # no --fresh here on purpose: the loop always resumes durable state (that
    # continuity is its whole point); use `adh run --fresh` to restart Engine A.
    _model_flags(p_loop, no_llm="heuristic discovery agent (offline; no model calls)")
    p_loop.add_argument(
        "--no-fetch",
        action="store_true",
        help="skip acquisition channels (plan + synthesis only)",
    )
    p_loop.set_defaults(func=_cmd_loop)

    p_pub = sub.add_parser(
        "publish",
        parents=[common],
        help="quality-gate a built dataset, then upload it to the Hub (private by default)",
    )
    p_pub.add_argument("spec")
    p_pub.add_argument(
        "--work-dir",
        default=None,
        help="the run dir holding dataset/ (default ./runs/<job>)",
    )
    p_pub.add_argument("--repo-id", required=True, help="target Hub dataset id (org/name)")
    p_pub.add_argument(
        "--public",
        action="store_true",
        help="make the dataset public (default: private)",
    )
    p_pub.add_argument(
        "--allow-unknown-licenses",
        action="store_true",
        help="allow a PUBLIC upload while assets carry unknown licenses "
        "(two-layer license policy override; private uploads never need it)",
    )
    p_pub.add_argument(
        "--dry-run",
        action="store_true",
        help="plan the upload without touching the Hub",
    )
    p_pub.add_argument(
        "--min-records",
        type=int,
        default=1,
        help="refuse to publish below this record count (default: 1)",
    )
    p_pub.add_argument("--message", default=None, help="upload commit message")
    p_pub.set_defaults(func=_cmd_publish)

    p_serve = sub.add_parser(
        "serve",
        parents=[common],
        help="run the gateway service: /api/crawl/* + /api/runs/*",
    )
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--runs-dir", default="./runs", help="base directory for run dirs")
    p_serve.add_argument(
        "--allow-unauthenticated",
        action="store_true",
        help="allow a non-loopback bind without ADH_API_KEY (unsafe; explicit opt-out)",
    )
    _model_flags(p_serve, no_llm="heuristic-only discovery (no model calls)")
    p_serve.add_argument(
        "--no-browser-install",
        action="store_true",
        help="only check the Playwright browser at startup; don't auto-install it "
        "(also: ADH_AUTO_INSTALL_BROWSER=0)",
    )
    p_serve.set_defaults(func=_cmd_serve)

    p_browser = sub.add_parser(
        "install-browser",
        parents=[common],
        help="install the Chromium build the crawler's Playwright needs (same venv)",
    )
    p_browser.add_argument(
        "--check", action="store_true", help="only report whether it is installed"
    )
    p_browser.set_defaults(func=_cmd_install_browser)

    p_crawl_serve = sub.add_parser(
        "crawl-serve",
        parents=[common],
        help="run the legacy standalone crawl service (deprecated: use serve)",
    )
    p_crawl_serve.add_argument("--host", default="127.0.0.1")
    p_crawl_serve.add_argument("--port", type=int, default=8000)
    p_crawl_serve.set_defaults(func=_cmd_crawl_serve)
    return parser


def main(argv: list[str] | None = None) -> int:
    # Load the repo .env here, not at import time: an import must have no side
    # effects (importing adh.cli from tests or tools otherwise silently injects
    # real API keys into os.environ for the whole process).
    load_dotenv_file()
    parser = build_parser()
    args = parser.parse_args(argv)
    # Install the stderr trace before dispatch so discovery/acquisition/build all
    # log (deep-agent tool + model turns, crawler progress, Engine B drops).
    configure_logging(_level_from_args(args))
    try:
        return args.func(args)
    except ModelUnavailableError as exc:
        print(f"[adh] {exc}", file=sys.stderr)
        return EXIT_PAUSED
    except SourceExhaustedError as exc:
        print(f"[adh] every source is busy ({exc}); try again later", file=sys.stderr)
        return EXIT_PAUSED
    except (JobSpecError, PlanningError, FileNotFoundError) as exc:
        print(f"[adh] {exc}", file=sys.stderr)
        return EXIT_FAILED
    except ValidationError as exc:
        print(f"[adh] invalid {exc.title}:", file=sys.stderr)
        for error in exc.errors():
            where = ".".join(map(str, error["loc"])) or "spec"
            print(f"  {where}: {error['msg']}", file=sys.stderr)
        return EXIT_FAILED
    except KeyboardInterrupt:
        print(f"\n[adh] interrupted; run {_continue_with(args)} to continue", file=sys.stderr)
        return EXIT_INTERRUPTED


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
