# Operations guide

Running, configuring, and observing ADH. For the project overview see the [README](../README.md).

## Configuration

Application settings are defined and validated in [`src/adh/settings.py`](../src/adh/settings.py).
Copy [`.env.example`](../.env.example) to `.env` for local configuration; `.env` is intentionally
gitignored and is loaded only by the CLI, so importing `adh` never injects secrets or changes the
process environment.

The main settings are:

| Variable | Purpose |
|----------|---------|
| `ADH_DISCOVERY_MODEL` | Model that plans the search; `--discovery-model` wins. Unset: the job's first generator model. |
| `ADH_DISCOVERY_AGENT` | `planner` (default: one planning call, then searches run in code) or `deep` (a tool-calling agent; many more calls). |
| `OLLAMA_HOST`, `ADH_OLLAMA_NUM_CTX` | Where local models are served, and how many tokens they hold (default 8192). |
| `ADH_LLM_BASE_URL`, `ADH_LLM_API_KEY` | Optional OpenAI-compatible model gateway. |
| `ADH_GENERATOR_MODELS`, `ADH_JUDGE_MODELS` | Comma-separated Engine B model overrides. |
| `TAVILY_API_KEY`, `ADH_SEARXNG_URL` | A general search engine: Tavily, or a [SearXNG](https://docs.searxng.org) you run (its JSON format must be on). With neither, the web is searched through Wikipedia and Hacker News, which need no key. |
| `PEXELS_API_KEY`, `OPENVERSE_API_KEY` | Media providers. |
| `ADH_API_KEY`, `ADH_CORS_ORIGINS` | Gateway authentication and allowed browser origins. |
| `ADH_LOG_LEVEL` | `DEBUG`, `INFO`, `WARNING`, `ERROR`, or `CRITICAL`. |
| `ADH_PII_ENTITIES` | Comma-separated Presidio entity types to redact; default is direct identifiers only (email, phone, card, IBAN, IP, SSN…). Add `PERSON` for datasets about people. |

Provider-native credentials such as `OPENAI_API_KEY` and `ANTHROPIC_API_KEY` continue to be read
by their SDKs. Job-specific settings—including discovery policy, model ladders, limits, schemas,
and delivery—remain in the Job Spec YAML.

Engine B validates the saved spec before starting generation. `record_schema_ref` must point
to a local JSON Schema file; a vocabulary URL such as `http://schema.org/Text` is not supported.
Tier 1 requires an `x-verifier` hook in that schema. Descriptive text input/output records can
use `./schemas/qa_record.schema.json`, Tier 2, and a `judge_config` with models from at least
two distinct families. These settings determine verification guarantees; builds never switch
tiers automatically. Invalid build configurations return HTTP 422 before queuing a worker.
Rejected candidates are logged with their reason, and a bounded sample of distinct reasons
is retained in `engine_b_summary.json` notes.

After correcting a spec for a build that already exhausted its seeds, use
`adh build examples/corrected-spec.yaml --work-dir runs/<run-id> --fresh` to regenerate from
the existing corpus. This resets Engine B's generation checkpoints; it does not repeat discovery
or crawling. Back up any previous dataset output before rebuilding it. A rebuild removes split
files the previous build wrote but the new one does not (e.g. a stale `validation.parquet`), so
the dataset folder always matches its manifest.

### One command: `adh make`

`adh make spec.yaml` checks that the models are there, plans and approves sources, acquires them,
builds the dataset, and tops it up until `target_size.records` is met. All state is in
`--work-dir` (default `./runs/<job>`).

- **Run the same command again to continue**, whether it was interrupted, a model went away, or
  you raised the target. The plan, the approval, the downloads and every finished record are kept.
- Changing what the dataset is about needs `--fresh`; it says so instead of mixing two datasets.
- `discovery.approval_gate: true` asks before downloading. Without a terminal, pass `--yes`.
- `--offline` uses no model at all. Its records are templates: good for testing, not for training.

| Exit code | Meaning |
|-----------|---------|
| 0 | The target was met |
| 1 | It failed, or found no source; the message says why |
| 3 | A dataset was delivered, but the sources ran out below the target |
| 4 | Paused: a model stopped answering, every source was busy, or a limit was reached. The same command continues, after a used-up limit once it is raised |
| 130 | Interrupted with Ctrl-C. The same command continues |

### How the web is searched and read

One model call plans the topics and their queries, and another says which of the pages found are
worth reading. Everything between is code, so a small local model is enough.

- **Searches run side by side**, and a topic stops searching once it has four good pages. Repeats,
  junk sites and licences the spec refuses are dropped before the model sees them.
- **Nothing is asked twice.** Search and model replies are kept in the work directory, so a
  restarted run plans in no time. `--fresh` asks again.
- **It reads only what the dataset needs:** about three passages per record wanted, shared among
  the topics. Links that name the topic are followed first.
- **A page becomes several passages**, cut at its headings, because a record is written from about
  4,000 characters. A long page grounds several different records instead of one.
- **Lists of links or books are never used.** They name the topic most and explain nothing.
- **Each question must belong.** A page on the topic often covers its neighbours too, so the judges
  are first asked whether a question is part of what `description` says. Keep that field precise.
- **No question comes twice.** A judge compares each new question with those already kept on its
  topic or from its page, and drops one that asks the same in other words.
- **No browser unless a page needs one.** Pages load over plain HTTP; Chrome starts only for those
  whose text is drawn by scripts. robots.txt and a pause between requests to a site always apply.

The run's notes end with a line like `web pages: 9 loaded, 6 kept (67%); 2 too short, 1 off topic`.
Without Tavily or SearXNG the sources lean towards technology (Hacker News), and Wikipedia is
used only if `allowed_licenses` has `CC-BY-SA-4.0`.
[`eval/bench_discovery.py`](../eval/bench_discovery.py) measures all this without a model.

### Local models (no API key)

```bash
ollama pull qwen3-vl:4b-instruct    # plans, writes, captions, and judges
ollama pull gemma3:4b               # the second judge, from another maker
```

Put `ollama:<model>` ids in the spec as [`examples/local_images.yaml`](../examples/local_images.yaml)
does, or add `--local` to `make`, `doctor`, `run`, `build`, `loop`, `discover` or `serve` to use
these two for every role. `adh doctor` shows what is missing, and asks each model a question.

- **Memory.** The two models take about 10 GB together. With less than 16 GB, start Ollama with
  `OLLAMA_MAX_LOADED_MODELS=1`, so that it keeps one at a time (slower: they take turns loading), and
  set `ADH_OLLAMA_NUM_CTX=4096` for image jobs, which saves about 0.6 GB per model.
- **Pictures and memory.** Ollama 0.40 keeps a cache of past prompts that grows by about 170 MB
  per picture, up to 8 GB per model. On a machine with 16 GB that ends in the system killing the
  model ("unexpected EOF"). Turn it off when starting the server; nothing here benefits from it:

  ```bash
  LLAMA_ARG_CACHE_RAM=0 ollama serve
  ```

- **One job at a time.** On a processor without a graphics card, two models answering at once
  slow each other down about twentyfold. A job asks one at a time; a second job would not wait.
- **Speed.** On 4 processor cores without a graphics card, a question takes two to three minutes to
  write and judge, and 4 to 7 minutes pass for each one kept. A captioned picture takes 2.5 to 4
  minutes and a captioned clip about 5. Nearly all of it is the models' time, so a graphics card or
  hosted models change these figures and little else does.

### Live models

- **Reasoning models** spend part of `max_tokens` thinking before they answer. Set
  `generation_params.max_tokens` generously in the spec (16384 worked for MiniMax M3.1 Flash).
  A reply cut off at the limit is retried once with 8× the budget, capped at 32,768 tokens.
- **Every model request times out after 600 s**, so a stalled connection cannot hang a build.
  Pass `timeout=` to `build_chat_model` to override.
- **Records say only what their source says.** Each judge copies the words of the source that
  support a statement, and those words are looked up; a statement without them drops the record.
  The last judge looks at each disputed statement once more, so list the most careful one last.
  If only the ending has no support ("This ensured clean water for the city"), it is cut and the
  rest is graded.
- **Records are standalone.** The generator writes records that never mention their source
  material, and returns a skip for grounding chunks with nothing to teach (navigation pages,
  job listings); the quality filter rejects records that refer to "the provided context".
- Run long builds with an absolute `--work-dir`. Relative spec paths (`record_schema_ref`,
  `rubric_ref`, `decontaminate_against`) resolve from the nearest folder above the spec that
  contains the schema, so a spec may sit at any depth of the project.

## Development checks

Install the Git hook once after cloning, then run the complete check suite whenever needed:

```bash
uv sync
uv run pre-commit install
uv run pre-commit run --all-files
```

Pre-commit fixes trailing whitespace, missing final newlines, UTF-8 byte-order marks, and mixed
line endings. It also validates common configuration formats and runs Ruff lint fixes followed by
Ruff formatting for Python files.

The test suite is hermetic: [`tests/conftest.py`](../tests/conftest.py) disables `.env` loading,
removes `ADH_*` and provider-key variables, and replaces live search/registry ports with
in-memory stubs, so tests never make live or billed calls. Tests that need configuration set it
with `monkeypatch.setenv`.

CI ([`.github/workflows/ci.yml`](../.github/workflows/ci.yml)) runs the pre-commit hooks and the
full test suite on every pull request and on pushes to `main`. It installs every extra except
`evals` and `webvideo`, plus spaCy's `en_core_web_lg` model for Presidio.

## The service surface

`adh serve` builds one thin gateway app ([`service/app.py`](../src/adh/service/app.py)) — the
frontend talks to a single origin; each domain lives under its own prefix so lifting one to
its own process later is a config flip, not an API change.

| Route | What it does |
|-------|--------------|
| `GET /api/specs/schema` | Job Spec JSON Schema, editable defaults, bundled record profiles, and deployment model overrides. |
| `POST /api/specs/validate` | Validate `{ "spec": {...} }` against the contract and local schema/verification requirements; returns field errors, warnings, and normalized YAML. |
| `POST /api/specs/import` | Parse `{ "yaml_text": "..." }` safely; retain an invalid draft for repair and export only valid specs. |
| `POST /api/runs` | Submit a Job Spec → discovery on a worker → parks at `AWAITING_APPROVAL` (autonomous specs auto-approve inline). |
| `POST /api/runs/{id}/approve` · `/cancel` | Drive the run state machine over the durable [`RunStore`](../src/adh/orchestration/run_store.py). |
| `GET /api/runs` · `/api/runs/{id}` | List / inspect runs, ranked plan, and per-run metrics (pages, tokens, cost). |
| `GET /api/runs/{id}/events` | Read the ordered execution trace; poll with `?after=<sequence>&limit=200`. |
| `/api/crawl/*` | The standalone crawl microservice (submit/monitor/inspect extracted pages) over the Crawl4AI web channel. |
| `/api/healthz` | Liveness + crawl job counts. |

Discovery spend is metered per-run: the agent factory is fed a [`UsageTracker`](../src/adh/llm/usage.py)
so every deepagents model call folds into that run's metrics. Everything is injectable for
offline tests — the defaults wire the live stack when the extras are installed. The
operator console that consumes this surface is specced in [`DESIGN.md`](DESIGN.md) and
lives in [`adh-frontend`](https://github.com/utkrisht26/adh-frontend).

### Job Spec Builder

Open `/spec` in the console from [`adh-frontend`](https://github.com/utkrisht26/adh-frontend). The same editor powers
`/discovery/new` and `/runs/{id}/edit`. It exposes the full Job Spec: goal and record
shape, verification, source constraints, licenses, generation, delivery, and budgets.
Client validation uses the server's JSON Schema; server validation checks cross-field
rules and referenced files before a run can be submitted from the builder.

Start with the text, code, image, or video record profile, or import YAML/JSON.
Text defaults use the bundled QA schema and Tier 2 verification. Tier 1 requires
a schema with an executable verifier. Schema and evaluation-reference paths resolve
on the server, not on the browser's filesystem. The form also shows active deployment
model overrides, which take precedence over the models saved in a spec.

Use **Validate & review**, review any warnings, then **Start discovery**. Validation
does not call models or start discovery. **Export YAML** downloads the validated,
normalized spec. **Save draft** / **Restore draft** use browser storage; editing and
restarting preserves the saved settings and creates a new run.

The browser acceptance tests use the actual gateway with offline discovery and crawl
doubles. After building `../adh-frontend`, run:

```bash
ADH_FRONTEND_DIST=../adh-frontend/dist .venv/bin/pytest tests/test_spec_builder_browser.py -o addopts='' -q
```

These tests require Playwright Chromium. Without `ADH_FRONTEND_DIST`, they are skipped;
the validation API tests in `tests/test_specs_api.py` always run.

API authentication is enabled when `ADH_API_KEY` is set. Send the value as a bearer token on
every `/api/*` request; `/api/healthz` remains public for liveness probes. The CLI refuses to bind
to a non-loopback address without a key unless the operator explicitly accepts the risk with
`--allow-unauthenticated`:

```bash
export ADH_API_KEY="$(openssl rand -hex 32)"
uv run adh serve --host 0.0.0.0
curl -H "Authorization: Bearer $ADH_API_KEY" http://127.0.0.1:8000/api/runs
```

This shared-key perimeter is suitable for a single trusted operator. Multi-tenant deployments
still require an identity provider plus per-run ownership and authorization checks.

```bash
uv pip install -e '.[serve]'   # + FastAPI/uvicorn over the web channel
uv pip install -e '.[all]'     # + Crawl4AI, deepagents, huggingface_hub adapters
.venv/bin/python -m playwright install chromium  # browser used by Crawl4AI
```

Each Playwright release expects one exact Chromium build (for example Playwright
1.60 expects `chromium-1223`). Installing the Python packages alone does not
download it, and running `playwright install` from a different Python (another
venv, a global `pip`, or before a Playwright upgrade) installs the wrong build.
Always install with the server's own interpreter:

```bash
.venv/bin/python -m playwright install chromium          # macOS / Linux
.venv\Scripts\python -m playwright install chromium      # Windows
uv run adh install-browser                                # same thing, then verifies it
```

`adh serve` checks this at startup and, unless `--no-browser-install` or
`ADH_AUTO_INSTALL_BROWSER=0` is set, installs the matching build in the
background with its own interpreter. `/api/healthz` reports the result under
`browser`, and the console shows a banner with the exact command while it is
missing. Until the browser is available the crawler falls back to plain HTTP
fetches (no JavaScript), and a crawl whose every page fails ends `failed` with a
one-line reason instead of `succeeded` with zero pages.

## Observability

Every entry point installs a single stderr log handler on the `adh` namespace
([`logconfig.py`](../src/adh/logconfig.py)); the library itself never touches the root
logger, so importing `adh` as a dependency leaves a host's logging untouched.

```bash
uv run adh serve            # INFO: run lifecycle + deep-agent tool calls / model turns
uv run adh serve -v         # DEBUG: also tool results and per-page crawl decisions
uv run adh run … -q         # WARNING and above only
ADH_LOG_LEVEL=debug uv run adh …   # or set the level via the environment
```

The deepagents discovery loop is fully traced — no more silent 40k-token black box.
Each run emits, per model call, a running token total; each tool call and subagent
step; and, on failure, the **full traceback plus the tokens spent at the point of
failure** (then it degrades to the heuristic agent rather than killing the run).
Discovery follows a strict sequence: create and persist a search plan, execute only
the enabled channel tools, save the ranked fetch plan, then acquire/crawl. The search
plan is available at `<runs-dir>/<run-id>/research/search_plan.json`; if deep discovery
fails after planning, the heuristic recovery plan is saved separately as
`search_plan_fallback.json`. A disabled channel is omitted from the agent's tool set,
so disabling `datasets` prevents dataset registry calls instead of merely filtering
their results afterward.

The fetch plan pauses at `AWAITING_APPROVAL` before acquisition when
`discovery.approval_gate: true`. Set it to `false` only when the run should auto-approve
the completed fetch plan and start crawling immediately.

The same information is persisted as redacted JSON Lines in
`<runs-dir>/<run-id>/telemetry.jsonl`; query it while a run is active without reading
server logs:

```bash
curl "http://127.0.0.1:8000/api/runs/<run-id>/events?after=0&limit=200"
```

Discovery also records complete model responses for parsing diagnostics:
`model.response.raw` contains the OpenAI-compatible HTTP response before SDK/tool
parsing, and `model.response.parsed` contains the full LangChain result, including
`tool_calls`, `invalid_tool_calls`, content, finish reasons, and usage metadata.
Match their `operation_id` to `model.started`/`model.completed` to compare the
provider's `function.arguments` string with the parsed arguments. These response
events bypass ordinary telemetry size caps while retaining credential redaction,
and the same full payloads appear in DEBUG server logs (`adh serve -v`). Capture
starts on new model calls; previous runs cannot be reconstructed from token counts.
Raw HTTP capture currently covers non-streaming OpenAI-compatible SDK clients.
Streaming responses record an explicit raw-capture skip and retain the assembled
parsed response; other adapters retain the parsed response.

Every event has a sequence, timestamp, phase, operation/parent IDs, status, duration,
and bounded attributes. Common credential fields and bearer/API-key values are redacted
before they reach disk. The no-progress guard evaluates completed research batches,
so a parallel batch with any successful search counts as progress regardless of
completion order. Three consecutive unproductive batches trigger fallback; if
nonempty result files remain unread, a `guard.review_pending` event grants one
additional window of up to three unproductive batches to review them first.
Reading a new nonempty results file resets the counter; rereading an already
reviewed file does not. `research.batch.completed` records each batch's progress.
The agent receives a prioritized list of unread, nonempty files before each model
turn. Empty files need not be read, and unchanged zero-result queries are skipped
without another provider request. Search plans must contain at least one aspect.
Final reports must explicitly supply both `aspects` and `sources`; a missing
source list is a validation error, not an empty discovery result. Topic labels
are limited to 500 characters to reject reports accidentally embedded in a
string. `report.rejected` records validation failures. The model gets two
correction retries in the same research conversation before heuristic fallback.
An explicit `sources: []` is accepted only after at least one completed search in
each allowed external channel, review of nonempty results, and an explanation in
`notes`. Blocked/failed calls and plan submission do not count as searches. A
report routing every aspect to allowed synthesis may omit external research.
Premature empty reports receive concrete search/review feedback in the same
conversation, sharing the two-retry limit with schema errors. `report.rejected`
distinguishes these completion failures from schema errors with its `kind` field.
The stderr view remains concise:

```text
deep-agent starting: job=rust-async goal='Rust async macros…' channels=datasets,web,synthesis recursion_limit=50
deep-agent · model turn 1 (+8200 tok, 8200 total)
deep-agent → tool web_search({'query': 'rust async runtime internals'})
deep-agent · model turn 2 (+8200 tok, 16400 total)
deep-agent finished: 1 aspect(s), 1 source(s) — 3 turn(s), 2 tool call(s), 25800 token(s)
```

## Regenerate the diagram

```bash
cd diagrams && python3 gen_architecture.py   # writes architecture.drawio
```
