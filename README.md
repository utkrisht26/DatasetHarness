# Agentic Dataset Harness (ADH)

[![CI](https://github.com/utkrisht26/DatasetHarness/actions/workflows/ci.yml/badge.svg)](https://github.com/utkrisht26/DatasetHarness/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](./LICENSE)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)

**Describe the dataset you wish existed. ADH finds where the data lives, builds the dataset,
verifies every record, and ships it with full provenance.**

Most dataset tools assume you already know your sources. The hard part is usually *finding*
them. ADH takes a goal ("Q/A pairs on advanced Rust async macros, as Parquet") and a record
shape, then:

1. **discovers sources** itself, preferring existing datasets over web crawling over pure synthesis;
2. **pauses for your approval** of the ranked source list (or runs autonomously);
3. **acquires** a provenance-tagged corpus and stops when new data stops adding coverage;
4. **generates, verifies, deduplicates, and decontaminates** records;
5. **delivers** JSONL/Parquet shards with a datasheet, Croissant metadata, a Hugging Face
   dataset card, and a quality report.

There is an operator console for all of this in a companion repo:
[`adh-frontend`](https://github.com/utkrisht26/adh-frontend) (React + TypeScript + Vite).

## How it works

```mermaid
flowchart TB
    U(["Goal + Job Spec, no sources"]) --> A

    subgraph A["Engine A · Discovery + Acquisition"]
        direction LR
        D["Discovery agent<br/>LLM research,<br/>heuristic fallback"] --> G{"Approval<br/>gate"}
        G --> CH["Acquire<br/>datasets · web ·<br/>media · synthesis"]
        CH -- "until coverage<br/>saturates" --> CH
        CH --> C[("Provenance-<br/>tagged corpus")]
    end

    A --> B

    subgraph B["Engine B · Synthesis + Curation"]
        direction LR
        GEN["Seed +<br/>generate"] --> V["Tiered verification<br/>verifier and/or<br/>multi-model jury"]
        V --> CU["Curation<br/>PII · MinHash dedup ·<br/>decontamination"]
    end

    B --> OUT[["Dataset: shards · manifest · datasheet · Croissant · quality report"]]
    OUT -. "adh loop: re-discover thin aspects" .-> A
    OUT --> P(["adh publish: quality + license gated"])
```

A shared spine runs underneath both engines: a durable run store with resume, hard budget limits
(pages, tokens, storage, runtime, cost) as a circuit breaker, per-run token and cost metering,
and a redacted event trace.

## From spec to record

You describe *what* you want. Sources are discovered, never required
([full example](./examples/rust_async_macros.yaml)):

```yaml
name:               "rust-async-macro-patterns"
description:        "Q/A pairs on advanced Rust async macro design (declarative + procedural)."
verifiability_tier: 2                     # 1 hard check · 2 LLM jury · 3 hybrid
target_size:        { records: 25000 }
record_schema_ref:  "./schemas/qa_record.schema.json"
discovery:
  mode:          "auto"                   # no seeds: ADH finds them
  approval_gate: true
  channels:      ["datasets", "web", "synthesis"]
judge_config:   { models: ["anthropic:claude-sonnet-4-6", "openai:gpt-judge"], min_score: 3.5 }
dedup_policy:   { method: "minhash", jaccard: 0.8 }
decontaminate_against: ["./eval/heldout_rust_qa.jsonl"]
output_format:  "parquet"
limits:         { max_pages_scraped: 5000, max_cost_usd: 150 }
```

Every record carries its own lineage
([full schema](./docs/PHASE0-CONTRACT.md#041-canonical-record-jsonl-line--parquet-row)):

```jsonc
{
  "input":  "How do I write a declarative macro that...",
  "output": "Use `macro_rules!` with a `$($t:tt)*` repetition...",
  "split":  "train",
  "source_channel": "web",  "source_url": "https://docs.rs/...",  "source_license": "CC-BY-4.0",
  "model_id": "anthropic:claude-haiku-4-5",  "prompt_hash": "sha256:…",
  "judge_scores": { "helpfulness": 4, "correctness": 5, "clarity": 4 },
  "judge_models": ["anthropic:claude-sonnet-4-6", "openai:gpt-judge"],
  "dedup_cluster_id": "cluster-123",  "contamination_flag": false
}
```

## Quickstart

### A real dataset, with no API key

Every model runs on your machine through [Ollama](https://ollama.com). You need about 7 GB of
disk for the two models and 16 GB of memory.

```bash
ollama pull qwen3-vl:4b-instruct
ollama pull gemma3:4b
uv sync --extra media --extra web --extra agents --extra deliver
```

```bash
uv run adh doctor examples/local_images.yaml   # checks every model and tool the job needs
```

```bash
uv run adh make examples/local_images.yaml     # image + caption pairs
uv run adh make examples/local_videos.yaml     # video + caption pairs
uv run adh make examples/local_qa.yaml         # question/answer pairs from web pages
```

`adh make` goes from the spec to a finished dataset: it finds sources, downloads them, writes
the records, has two models from different makers check each one, and keeps going until the
target is met. If it is interrupted or a model stops answering, run the same command again and it
continues where it stopped. To use local models for a spec of your own, add `--local`.

### The pipeline without any model

The offline demo runs both engines on in-memory stand-ins, with no keys and no network:

```bash
uv sync
uv run python examples/demo_offline.py
```

### Hosted models and the other commands

For live runs, install the extras you need (`web`, `agents`, `search`, `verify`, `dedup`,
`deliver`, `serve`, `publish`, `pii`, ...) and copy [`.env.example`](./.env.example) to `.env`.
The [operations guide](./docs/operations.md) covers configuration, model setup, and the API.

| Command | What it does |
|---------|--------------|
| `adh make spec.yaml` | Spec to finished dataset in one command; run it again to continue |
| `adh doctor [spec.yaml]` | Check that every model and tool a run needs is there and answers |
| `adh validate spec.yaml` | Check a Job Spec against the contract and its referenced files |
| `adh discover spec.yaml` | Print the ranked source plan |
| `adh run spec.yaml --work-dir DIR` | Engine A: discover, approve, acquire |
| `adh build spec.yaml --work-dir DIR` | Engine B: generate, verify, curate, deliver |
| `adh loop spec.yaml ...` | Re-discover thin aspects, re-acquire, rebuild |
| `adh publish spec.yaml --repo-id org/name` | Quality-gated upload to the Hugging Face Hub |
| `adh serve` | HTTP gateway for the operator console |

## Design choices

- **Discovery-first.** Users never have to supply sources. Candidates are sampled and scored
  against the *target record shape*, plus license, freshness, and estimated yield, before
  anything is fetched.
- **Reuse before scrape before synthesize.** An existing dataset that matches the shape beats
  re-crawling the web. Synthesis covers what neither can.
- **Coverage, not page counts, decides when to stop.** Hard limits are only a safety floor.
- **Read little, use all of it.** Pages are picked before they are loaded, loaded only while a topic
  still needs material, and cut into passages that each ground a different record
  ([details](./docs/operations.md#how-the-web-is-searched-and-read)).
- **Verification matched to the data.** Tier 1 runs a deterministic check declared in the
  record schema. Tier 2 uses an LLM jury that requires models from two or more model families
  and swaps answer positions to reduce order bias. Tier 3 combines both. Nothing ships unverified.
- **License honesty.** Unknown licenses are recorded as `"unknown"`, never guessed, and
  `adh publish` refuses a public upload while any remain ([details](./docs/media.md#license-ladder-two-layer-policy)).
- **Polite, guarded fetching.** Per-domain rate limits, robots.txt, and SSRF defenses
  (private-range blocks, DNS re-pinning on every redirect hop).
- **Documentation as a byproduct.** The datasheet, Croissant metadata, and dataset card are
  generated from the Job Spec.
- **Reuse over build.** Crawl4AI, deepagents/LangGraph, Presidio, MinHash, and Hugging Face Hub
  plug in as optional adapters behind ports, so the core stays light and fully testable offline.

## Media datasets

Specs with `modality: "image"` or `"video"` collect real media assets instead of text about
the topic. A vision model looks at each picture or clip and writes the caption, and two others look
again to check it; one confirmed mistake drops the caption. Without a key, pictures come from Open
Images, Wikimedia Commons and Openverse, and clips from the Internet Archive and Wikimedia Commons.
Pexels, the open web and yt-dlp are used when they are set up. The result opens directly in Hugging
Face's `imagefolder` loader, or in the LTX-Video trainer. See the [media guide](./docs/media.md).

## Engineering

- **1,200+ hermetic tests** run offline in about a minute. Live search, registries, and models
  are replaced by in-memory stubs, so tests never make billed calls.
- **CI** runs pre-commit (Ruff lint and format, file hygiene) and the full suite on every pull request.
- **Service hardening:** bearer-token auth, a refusal to bind publicly without a key, CORS
  configuration, and credential redaction in telemetry.
- **Observability:** every model turn, tool call, and crawl decision goes to a JSON Lines event
  trace that you can query live over the API.

```bash
uv sync --extra web --extra datasets --extra media --extra agents --extra search \
        --extra verify --extra dedup --extra deliver --extra serve --extra publish --extra pii
uv run pytest -q
```

## Project layout

```text
src/adh/
  contract/       Job Spec + record schema (the locked interface)
  discovery/      planned, heuristic and deep-research discovery, ranking, approval
  channels/       datasets · web (Crawl4AI) · media · synthesis
  search/         Wikipedia, Hacker News, SearXNG, Tavily, Hugging Face registry
  orchestration/  Engine A / Engine B, saturation, run store
  generation/     seeding + LLM generation
  verification/   quality filter, deterministic verifiers, LLM jury
  curation/       PII redaction, dedup, decontamination
  delivery/       shards, manifest, datasheet, Croissant, layouts
  service/        FastAPI gateway
examples/         runnable specs and the offline demo
schemas/          record JSON Schemas
docs/             design, contract, research, and operations docs
```

## Documentation

| Doc | What it covers |
|-----|----------------|
| [Goal](./docs/GOAL.md) | The problem, the input → output promise, success criteria |
| [Contract](./docs/PHASE0-CONTRACT.md) | Verifiability tiers, the Job Spec, the record schema, provenance |
| [Outline](./docs/OUTLINE.md) | Phased plan, build order, risks |
| [Research](./docs/RESEARCH.md) | Cited evidence behind each design decision |
| [Engine A notes](./docs/PHASE1.md) | Port/adapter seams and acceptance criteria |
| [Operations](./docs/operations.md) | Configuration, live models, API surface, observability |
| [Media](./docs/media.md) | Image/video acquisition, providers, license policy |
| [Console design](./docs/DESIGN.md) | Design system for the operator console |
| [Status](./docs/memory.md) | Current status, live-run results, open items |

## Status and known limitations

All phases (contract, Engine A, Engine B, loop, publish, gateway) are implemented and have
produced datasets on live models. Open items are tracked in [docs/memory.md](./docs/memory.md):

- **Small models make small mistakes:** the local judges catch wrong objects, colours and actions
  well, but they can miss a wrong count. Use larger or hosted models where that matters.
- **Small models should not write from memory:** without a source to check against, false details
  get past judges of the same size. Give local text jobs the `web` channel, as the example does.
- **Web license detection:** only pages found through Wikipedia carry a known license. Others are
  `"unknown"`, which blocks public publishing until license detection lands.
- **Cost metering:** `cost_usd` comes back empty from OpenRouter responses, so the cost limit
  cannot trip on that provider yet.

## License

The harness code is released under the [MIT License](./LICENSE). Datasets it produces carry
the license set in each spec's `output_license`.
