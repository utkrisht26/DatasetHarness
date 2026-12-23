# Project memory: current status and handoff

> **Read this first** if you are picking the project up on a new machine, a new assistant session,
> or as a new contributor. It records what is done, what is open, and exactly where work stopped.
> Update the "Last updated" line and the relevant sections whenever you finish a chunk of work.

**Last updated:** 2026-12-23
**Active branch:** `claude/admiring-mayer-bnf297` (pushed to `origin`; no PR opened)
**Remote:** `github.com/utkrisht26/DatasetHarness`
**Frontend:** separate repo at `../adh-frontend` (React + Vite operator console, last commit "complete phase 2 operator console")

---

## 1. What this project is

ADH (Agentic Dataset Harness) turns a plain-English description of a dataset into a verified,
deduplicated, provenance-tracked, training-ready dataset, **without the requester naming sources**.
See [GOAL.md](GOAL.md) for the north star and [OUTLINE.md](OUTLINE.md) for the full design.

It has two engines:

| Engine | Responsibility | Main code |
|---|---|---|
| **A: discovery + acquisition** | Decompose the goal into aspects, find sources (heuristic or deepagents LLM discovery, Tavily search, HF registry), approval gate, crawl (Crawl4AI), media providers, saturation governor, circuit breaker | `src/adh/discovery`, `src/adh/channels`, `src/adh/search`, `src/adh/media`, `src/adh/orchestration/engine_a.py` |
| **B: synthesis + curation + delivery** | Seed engine, then LLM generator, then verification router (quality filter, then deterministic verifier and/or LLM jury), then curation (PII, dedup, decontamination), then write shards + manifest + datasheet + Croissant + quality report | `src/adh/generation`, `src/adh/verification`, `src/adh/curation`, `src/adh/delivery`, `src/adh/orchestration/engine_b.py` |

Other surfaces: the CLI (`src/adh/cli.py`), an HTTP gateway (`adh serve`: `/api/crawl/*` and `/api/runs/*`,
`src/adh/service`), a coverage-gap loop (`adh loop`), and Hub publishing with a quality gate (`adh publish`).

### CLI

```bash
adh make <spec.yaml> [--local] [--yes] [--fresh] # spec -> finished dataset; run again to continue
adh doctor [spec.yaml] [--local]                 # are all models and tools there, and answering?
adh validate <spec.yaml>                         # validate a Job Spec
adh discover <spec.yaml> [--no-llm]              # print the source plan
adh run <spec.yaml> --work-dir <ABS path> --yes [--no-llm] [--fresh]   # Engine A
adh build <spec.yaml> --work-dir <ABS path> [--fresh]                  # Engine B -> <work-dir>/dataset/
adh loop <spec.yaml> ...                         # build, re-discover thin aspects, re-acquire, rebuild
adh publish <spec.yaml> --repo-id org/name [--public] [--dry-run]
adh serve --runs-dir ./runs                      # API for the frontend
```

---

## 2. Status: what is DONE

### Core pipeline (all implemented and tested)
- Job Spec contract + validation (`src/adh/contract`)
- Discovery: heuristic (offline, no model calls) and deepagents LLM discovery; HF registry search; Tavily search
- Acquisition channels: web crawl (Crawl4AI), synthesis, **media** (Openverse images (keyless), Pexels, direct-web harvest, yt-dlp); polite fetching (robots.txt, per-domain rate limits, SSRF re-validation per redirect hop)
- Saturation governor, circuit breaker, approval gate, resumable state for both engines
- Generator with routing ladder (cheap to frontier), per-tier retries, a corrective re-ask for unparseable replies, and a **truncation retry** for reasoning models
- Verification: quality filter (incl. "standalone" check), tiered verifiability (Tier 1 deterministic verifier / sandboxed code verifier, Tier 2 jury, Tier 3 hybrid), PoLL jury with position swap
- Curation: Presidio PII redaction (fail-closed if the extra is missing), MinHash dedup, decontamination against held-out eval sets
- Delivery: JSONL/Parquet shards, manifest with sha256, datasheet, Croissant, HF dataset card, quality report, media layouts (`hf`, `ltx`)
- Two-layer license policy: unknown-license assets may be **acquired**, but a **public** publish is refused while any remain
- Settings registry with env overrides (`src/adh/settings.py`); model endpoint routing by configuration (`ADH_LLM_BASE_URL`)
- HTTP gateway + file-based run store; API-key auth and CORS config
- Frontend operator console (separate repo): submit, approve, monitor, restart / edit-restart, dataset panel

### Tests / quality
- ~690 test functions under `tests/`; full suite green (`uv run pytest -q`, ~1 min), ruff check + ruff format clean, pre-commit hooks installed
- The suite is **hermetic**: an autouse fixture in `tests/conftest.py` disables `.env` loading, strips `ADH_*` and provider-key variables, and swaps live discovery ports (Tavily / HF Hub) for in-memory stubs. Tests that need configuration set it with `monkeypatch.setenv`.
- **CI:** `.github/workflows/ci.yml` runs pre-commit (ruff + file hygiene) and the full test suite on every PR and on pushes to `main`. It installs every extra except `evals` and `webvideo`, plus spaCy's `en_core_web_lg` for Presidio.

### Live end-to-end runs that worked
| Run | Result |
|---|---|
| `runs/live-gate-2` | Engine A live gate: 123 web chunks, 29/29 sources approved |
| `runs/Image-to-video-dance-dataset-b6b176e6` | First live Engine B dataset: 13 records (Aug 2026) |
| `runs/rust-async-live-small` | 5 clean standalone records (train 4 / test 1), 0 PII markers, junk sources skipped. Funnel: 8 generated, 1 dropped by the quality filter, 2 rejected by the jury, 4 seeds skipped as junk grounding |
| `runs/rust-async-50` | **Latest (2026-10-21), target 50:** 25 records (train 21 / val 3 / test 1), free MiniMax for generator + judge, ~31k tokens per kept record. 150 seeds: 98 skipped (navigation pages), 52 generated, 17 dropped by the quality filter, 10 by the jury. Junk filter skipped 7 sources live, all correctly. The crawl and quality-filter fixes below were made **after** this run; it has not been re-run. Thin aspects: a0, a1, a4, a5 |

`runs/` is gitignored, so these exist only on the original machine.

### Latest branch: `claude/admiring-mayer-bnf297`: no API key, one command, real captions
Goal: on a machine with no keys, one command turns a spec into a finished dataset every time, for
text and for images with captions, and never ships filler.

- **Local models** through Ollama's own API (`src/adh/llm/ollama.py`): `num_ctx` per request and
  replies constrained to a JSON schema. `--local` or `ollama:` ids in the spec.
- **An outage is not a verdict** (`src/adh/llm/errors.py`). A model that is down, out of quota or
  killed leaves the record for later; it is never scored 0 and never replaced by template text.
  No record is decided by part of the panel.
- **Captions** are written by a vision model looking at the picture (`generation/captioner.py`) and
  checked by two others looking at it again (`verification/jury.py`).
- **Judging needs evidence.** Small judges believe what they read: shown five false answers about
  Python, gemma3:4b gave all five full marks. Each judge now checks against the reference, the
  source passage, or its own answer given *before* it sees the response. It writes what is true
  next to each statement and marks it right or wrong; one wrong statement, or an accuracy score
  below 4, drops the record. gemma3:4b and qwen3-vl:4b then each dropped 4 of 5 false answers and
  kept all 5 true ones. Both missed the same one: that `list(set(x))` keeps the order.
- **With a source, a judge must quote it** (`JUDGE_CHECK_SOURCE`, `_backed_by` in `jury.py`). A
  live record gave an aqueduct a drop of "35 meters over 180 meters" that its source does not have,
  and both judges scored it 5. Asked for the source's words, qwen3-vl:4b rejected all five invented
  answers of a small test set and gemma3:4b four. On the fifth gemma quoted the claim itself, so
  the quote is looked up in the source, which makes five. Of the five faithful answers gemma kept
  all and qwen four.
- **Sentences are looked up one by one before anything is graded** (`_unsupported`, `_found_in`).
  Two records said that Frontinus "mandated" settling tanks; the source says that they were built.
  While it graded whole answers, qwen3-vl:4b let three of four such errors pass, in 65 to 100 s
  each. Given the answer's numbered sentences and nothing else, it stopped three of five in 15 to
  20 s. Telling it to mind who did what changed nothing. "He implemented settling tanks" in the
  middle of a long sentence still gets through, and so does a deed given to the author the source
  quotes. The price is yield: of seven true answers it stopped two, both with some padding.
- **Objections can be answered** (`_upheld`). Both judges also rejected true records, even while
  quoting the sentence that proves the claim. The last judge in `judge_config.models` therefore
  looks at each disputed statement again: alone, beside the five sentences of the source nearest
  to it, and asked what the statement says that the source does not (`JUDGE_MISSING`). Figures that
  are not in the source still count against it. Before, it was given all disputed statements at
  once with the whole passage. Next to an invented one it then called true ones wrong too, and it
  quoted from the wrong place. Of 55 sentences that five runs had thrown out, 11 were true and 22
  invented (read by hand, the rest half and half). The old second look cleared 1 of the 11 and the
  new one 9; they stopped 20 and 19 of the 22. A longer quote alone cleared 4. List the more
  careful judge last: that is qwen3-vl:4b, not gemma3:4b.
- **Every judge has to have judged.** One whose reply is unusable twice stops the record; one that
  cannot be asked leaves it for later. Before, the other one could approve a record alone.
- **A question must belong in the dataset** (`LlmJuryPanel.off_topic`). A job on Roman aqueducts
  kept a correct record on Costa Rica. Telling the writer to pass over such material did nothing.
  The judges are now asked only that, about the question alone, in about 4 s each. On 18 questions
  qwen3-vl:4b was right on 17 and refused every one of the eight that did not belong. It also
  refused the Eifel aqueduct, not knowing that it is Roman. gemma3:4b lets most of them through.
- **The writer copies its facts first** (`GENERATION_FACTS_FIRST`). Asked for two to five sentences,
  a 4B model fills them from imagination where a passage says little. On the same nine passages the
  judge could use 4 answers written straight away, 4 with a rule to stop when the facts run out, and
  7 that began with copied `facts`. It costs about 15 s an answer and saves attempts of two minutes.
- **An unsupported ending is cut, not the record** (`jury._without_ending`). In one live run 10 of
  14 rejections were sentences without support, mostly a closing remark on what it all meant, and
  2 of 16 records were left. The sentences before it have been found in the source one by one, so
  they are graded alone. An unsupported sentence further up still drops the record.
- **A question may not repeat another** (`LlmJuryPanel.repeats`). Two of six live records asked how
  the deposits of one aqueduct were removed: a short passage was used twice and held one idea. The
  writer may now pass such a passage over, and a judge compares questions by meaning. References to
  figures ("as seen in Figure 1e") are refused with those to "the source" (`quality.py`).
- **Keyless pictures and clips**: Open Images (first: no quota, labels confirmed by people),
  Wikimedia Commons (also video, as WebM), Openverse (`src/adh/channels/media/`). A busy or
  exhausted source is dropped for the run; the only one left is waited for, up to five minutes,
  and if it stays busy the run pauses (exit 4). Commons limits shared cloud addresses heavily.
- **A second keyless source of video** (`channels/media/internet_archive.py`): the 23,946 Flickr
  clips of the Internet Archive's `flickrvideo` collection, asked before Commons. All are under
  version 2.0 licences, so a spec must allow `CC-BY-2.0` or `CC-BY-SA-2.0`. The rest of the Archive
  was left out: a search for "rain" there offers a cartoon and a cinema film as public domain. The
  PeerTube index was left out too: half of what it has for "rain" is cartoon ponies. Learned: the same
  search gives another order each time, so all matches are fetched and ranked here; the Archive's
  own copies are 640 pixels wide, which the video schema refuses, so the original is taken; a
  search costs one request per clip looked at, about 3 a second, kept in `~/.cache/adh`.
- **A clip is shown as one sheet of four frames** (`llm/vision.py`). qwen3-vl reads at least 1,000
  tokens from any picture, however small, so four separate frames took it three minutes a look, and
  eight a clip with both judges. On a sheet, a look takes 40 to 50 seconds. The prompt has to say
  that the sheet is no collage, because the rules call a collage unusable.
- **A source is narrowed to the job before it is asked** (`for_job`, as for web search). One
  without a usable licence is left out, or it would count as "another source" and Commons, then
  really the only one, would not be waited for. And a query without hits while a source is busy no
  longer ends discovery: the next query may well have some.
- **Planned discovery** (`discovery/planner.py`): one planning call instead of a long agent loop,
  searches side by side over keyless engines (`search/keyless.py`), nothing asked twice.
- **A page keeps its sentences whole** (`channels/web/internal/pruning.py`). Crawl4AI's filter also
  scored the elements within a sentence and cut linked terms out: "levels with a , a wooden frame"
  had lost *chorobates*, and a record then called it a plumbline. Linked function names in
  documentation went the same way. Blocks are judged as before; inside one, only footnote marks go.
- **Fewer pages, more from each** (`channels/web/passages.py`, `_TextQuota` in `engine_a.py`):
  on the same recorded web (`eval/bench_discovery.py`), a job on Rust macros went from 60-125
  page requests to 11 and from 10-18 useful passages to 33; one on Roman aqueducts from 341
  requests to 17 and from 23 passages to 30. ("Useful": at least 100 words in paragraphs that use
  the job's own terms. The old crawls raced, hence the ranges.) Lists of links or books ("See
  also", "References") are never a passage: they name the topic most and explain nothing.
- `adh make` (`orchestration/make.py`) tops the dataset up until the target is met.

Live runs without any API key: 4 processor cores, 16 GB, no graphics card, `examples/local_*.yaml`
with a target of 6 records (3 for clips). Every sample was read against its source or looked at.

| Runs | Result | What reading them showed |
|---|---|---|
| Text, final code, three fresh runs in a row | 6/6 each, 29-39 min, 9-16 passages tried | of 18: 13 faithful, 3 loosely worded, 2 with a wrong detail |
| Text, interrupted twice, then resumed | 6/6, nothing lost | ran out of passages at 4 and found more by itself |
| Text, earlier code, four runs | 6/6 each, 24-38 min | led to the checks for repeats, figures and endings |
| Images, four fresh runs in a row, the last on final code | 6/6 each, 16-27 min | of 24: 1 wrong, 1 with a doubtful detail |
| Clips, two runs, the last on final code | 3/3 each, 16 min | all six captions fit; two clips show the same creek |

What still goes wrong: a detail turned around ("hard to detect by taste", where the source says only
the taste gave a leak away), a cause added ("called castellum because ..."), and fitting questions
turned away as off topic because the judge does not know that the Eifel aqueduct is Roman.

### Earlier branch: `fix/live-run-quality` (on top of `8cd69d1`)
All found by the live run, all fixed test-first:

| Commit | Fix |
|---|---|
| `c1a9238` | Engine A page budget is fair-shared across sources (`_fair_share` in `engine_a.py`); one deep crawl used to eat the whole budget and overshoot `max_pages_scraped` |
| `293f1a0` | PII default = **direct identifiers only** (`DEFAULT_PII_ENTITIES` in `curation/pii.py`); generic NER was redacting "Rust", "Tokio", URLs (23/23 false positives). `ADH_PII_ENTITIES=PERSON,...` re-enables extra entities; unknown entity names fail fast |
| `6d89eae` | Prompts demand **standalone** records and allow `{"skip": reason}` for junk grounding (job listings, index pages); `QualityFilter.check_standalone` rejects "the provided context..."-style records before the jury |
| `49adc6d` | Any `finish_reason` = `length`/`max_tokens` (empty **or** partial JSON) retries once with 8x `max_tokens`, capped at 32,768 |
| `a7be0f4` | Every model request has a default 600 s timeout (`DEFAULT_REQUEST_TIMEOUT_S` in `llm/models.py`); a build once hung 38 min on a stalled socket |
| `efe0c5c` | `write_dataset` removes shards that the previous manifest listed but the new build doesn't write (a stale `validation.parquet` was being picked up by the HF loader); never deletes outside the dataset dir |
| `cfe431f` | Engine B plans 3 seeds per target record (`SEED_OVERSAMPLE`) and stops once the target is met in **distinct** records (incremental `DedupIndex`, same policy as curation); past the target it generates only for thin aspects, so `adh loop` top-ups still work |
| follow-up (crawl + quality) | From the rust-async-50 run: (1) live crawls judge **followed** pages with BM25 >= 0.35 against the aspect's topic + keywords (passed via `FetchContext.aspect_terms`) and drop followed pages under 200 tokens while still following their links (`LIVE_CONTENT_THRESHOLD`, `LIVE_MIN_CONTENT_TOKENS` in `runtime.py`; calibrated: kept 11/11 productive followed pages, dropped 50/60 skipped); (2) the duplicate-line check ignores brace-only lines and code fences (Rust answers were rejected for repeated `}`); (3) a generator skip raises `SeedSkipped`: not retried, not escalated, counted as `skipped_grounding`, no longer reported as "generator exhausted" |
| `2f39028` + follow-up | Goal-aware junk source filtering ([src/adh/junk.py](../src/adh/junk.py)): job boards, crypto trackers, stock-ticker news, company directories, spam. A known junk domain is decisive; otherwise path/text **strong** signals ("apply now", "circulating supply", "(NASDAQ: X)") are needed and **weak** ones ("/jobs/" path, "8 jobs", "stock market") only corroborate; job pages need two signals. A category is exempt when the goal is about it (spam never). Applied to web search hits in heuristic and deep discovery (each skip is a plan note) and to crawler outlinks (known domains, `jobs.`/`careers.` hosts, `/careers/`; pruned as "junk source"). Regression tests pin the live-run junk and six technical look-alikes (Kubernetes Jobs, GitLab CI jobs, ssh-keygen, ...). Ranking tie-break on assessment; license penalty stays 0.5 |

---

## 3. Environment / configuration

Copy `.env.example` to `.env` and fill it in. Key variables (never commit values):

| Variable | Purpose |
|---|---|
| `ADH_LLM_BASE_URL`, `ADH_LLM_API_KEY` | Route all model calls through an OpenAI-compatible gateway (currently OpenRouter: `https://openrouter.ai/api/v1`) |
| `ADH_DISCOVERY_MODEL`, `ADH_GENERATOR_MODELS`, `ADH_JUDGE_MODELS` | Override the models named in specs (comma-separated lists for the latter two) |
| `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` | Provider keys (an OpenRouter `sk-or-...` key works as `OPENAI_API_KEY`) |
| `TAVILY_API_KEY`, `ADH_SEARXNG_URL` | A general web search engine; with neither, Wikipedia and Hacker News |
| `PEXELS_API_KEY`, `OPENVERSE_API_KEY` | Media providers (Openverse works keyless) |
| `ADH_PII_ENTITIES` | Extra Presidio entities, e.g. `PERSON` |
| `ADH_API_KEY`, `ADH_CORS_ORIGINS` | Gateway auth / CORS |

**Current model setup (as of 2026-10-20):** discovery, generator and judge are all
`openai:minimax/minimax-m3.1-flash:free` on an **OpenRouter free-tier key** (nominally 50 requests/day; the cap did not
bite in practice). It is a **reasoning model** with highly variable thinking length (3k to 20k+ tokens per record), so
specs must set `generation_params.max_tokens: 16384`. It is slow: about 3 to 4 minutes per seed.

### Practical gotchas
- **Local models and memory:** start Ollama with `LLAMA_ARG_CACHE_RAM=0`. Its prompt cache grows by about 170 MB per
  picture until the system kills the model ("unexpected EOF"). qwen3-vl:4b and gemma3:4b together hold 10 of 16 GB, so
  do not run test suites next to them.
- **Prompts for small judges are measured, not styled.** The caption check and the text check were each calibrated on
  true and false examples; re-measure before rewording (notes in `llm/prompts/caption.py` and `judge.py`).
- Spec file paths (`record_schema_ref`, `rubric_ref`, `decontaminate_against`) resolve from the nearest folder above the spec that contains the schema, so a spec may sit at any depth.
- Always pass an **absolute** `--work-dir` when running builds in the background.
- Heuristic discovery (`--no-llm`) splits `description`/`motivation` into aspects **literally**, so write them as short topic phrases ("Rust Pin API for futures. Tokio task scheduling internals."), not prose.
- `ADH_DISCOVERY_AGENT=deep` (the older agent) costs ~80 model calls; the default planner costs about one.
- To reproduce the latest live run, copy `examples/rust_async_macros.yaml` and change: `name: rust-async-live-small`, `target_size.records: 12`, `discovery.channels: [web, synthesis]`, `limits.max_pages_scraped: 40`, `generation_params.max_tokens: 16384`, `output_format: parquet`, plus the topic-phrase `description` above. Then:
  ```bash
  adh run  spec.yaml --work-dir "$PWD/runs/rust-async-live-small" --yes --no-llm
  adh build spec.yaml --work-dir "$PWD/runs/rust-async-live-small" --fresh
  ```

---

## 4. What REMAINS (prioritised)

### Immediate (where work stopped)
1. **Open a PR** for the active branch when the owner asks for one, and check its CI run.
2. **Re-run the 50-record Rust job** with the crawl fixes and the new judging (see the spec notes in
   section 3).

### Dataset quality
3. ~~**Self-judging**~~ — **DONE**: two families are required, judges answer first, and accuracy has a floor.
4. **License coverage is 0%** for web records (all `unknown`), so a public publish is refused. Needs license detection for crawled pages (page metadata / footer / known-domain table) or an allowlist of known-licensed sources.
5. ~~**Junk sources** (job boards, crypto sites)~~ — **DONE** (`2f39028` + follow-up, see §2). Not yet validated on a live run; watch the plan notes (`skip <url>: junk source (...)`) for wrongly skipped pages. Known gap: `adh.channels.base` imports `adh.discovery.models`, so the crawler still depends on the discovery package (pre-existing).
6. **Heuristic aspect decomposition** takes goal text literally (see the gotchas above); it should extract topics, not sentences.
7. ~~**Judge 429s look like rejections**~~ — **DONE**: the build pauses and the record is judged later.

### Scale / ops
8. **`cost_usd` is always null** for OpenRouter responses, so `limits.max_cost_usd` can never trip. Read cost from the provider's usage payload or a price table.
9. **Bigger runs:** the free MiniMax model works but is slow (~3–4 min per real generation) and judges its own output. A paid or faster model, and a second judge family, are the next lever after crawl quality.
10. **No frontend tests**, and the frontend repo has no CI.
11. **Media:** more clips than the 7,435 under CC BY or BY-SA at the Internet Archive; more Open Images than
    the 41,620 indexed photos (the training split has 9 million); a live Pexels run needs `PEXELS_API_KEY`.
12. Publishing has **no HTTP route** by design (uploads need an auth layer); CLI only.

---

## 5. Working conventions
- **Quality bar (owner directive):** production-grade, industry-standard solutions, no MVP shortcuts; get a live run working first, then fill the gaps.
- **TDD:** write a failing test first, then fix; every live-run defect gets a regression test that names the run it came from.
- **Git:** conventional commits (`fix:`, `feat:`, ...), work on a branch, never commit directly to `main`. Run lint + tests before committing (pre-commit runs ruff).
- **Secrets:** only in `.env` (gitignored). Never print or commit key values.
- Long live builds: run in the background and watch the log for HTTP 429s; rate limits otherwise masquerade as jury rejections.
