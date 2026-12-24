# Media datasets (video & images — open-internet acquisition)

Specs with `modality: "video"` or `modality: "image"` acquire **real media assets** instead of
text about the domain — Engine A routes them exclusively to the **MEDIA channel**, never falling
back to crawling pages *about* the topic. Assets are staged content-addressed
(`media_staging/<sha256>.<ext>` + metadata sidecar) under the spec's `limits.max_storage_mb`
budget, filtered by type/duration/orientation constraints and license, then packaged into records
carrying a `MediaRef` (sha256, bytes, duration, resolution, attribution).

## Captions

`adh make` and `adh build` caption every asset with a vision model:

1. **Write.** The first of `generator_models` is shown the picture itself, or a sheet of four
   frames spread over a clip, and describes what is visible. The source's own title and tags are
   never shown to a model: uploaders often get them wrong. A picture that does not show the topic
   it was searched for is skipped, with the reason.
2. **Check.** Every model in `judge_config.models` is shown the same picture next to the caption
   and lists what is wrong before it scores. The panel needs two model families, such as
   Google's Gemma and Alibaba's Qwen. One judge scoring correctness below 4 drops the caption.
3. **Replace.** For each caption that is dropped, `adh make` fetches another picture, until the
   target is met or the sources have no more.

A model that stops answering is never counted as a rejection. The picture waits, and the next run
picks it up. One that gets no answer in three runs, while others do, is given up and counted in
the summary. A model that cannot see images is reported before anything is downloaded.

Two hosted or two local models work equally; for local ones see
[Local models](operations.md#local-models-no-api-key). `--offline` builds captions from source
titles instead, for trying out the pipeline only.

## Providers — one port, many backends

Whatever this host has composes into one `CompositeMediaProvider` (priority order; every absence
is loud on stderr, none fatal while another backend serves):

| Backend | Media types | Needs | License posture |
|---------|-------------|-------|-----------------|
| [Open Images](https://storage.googleapis.com/openimages/web/index.html) | image | nothing; a 45 MB index, fetched once and cached | CC BY 2.0 — known |
| [Flickr clips at the Internet Archive](https://archive.org/details/flickrvideo) | video | nothing | CC 2.0 — known |
| [Wikimedia Commons](https://commons.wikimedia.org/) | image, video | nothing | CC / public domain — known |
| [Openverse](https://api.openverse.org/) | image, gif | nothing, but only a handful of requests a day without the free `OPENVERSE_API_KEY` | CC / public domain — known |
| Direct-web harvest | image, gif, video | live search port (`TAVILY_API_KEY` or `ADH_SEARXNG_URL` recommended) | **unknown**, recorded honestly |
| [Pexels](https://www.pexels.com/api/) | video | `PEXELS_API_KEY` | Pexels-License |
| yt-dlp | video | `webvideo` extra (`uv sync --extra webvideo`) | site terms → `"unknown"` unless recognized |

Open Images comes first because it has no quota and people have confirmed what each picture shows.
The index covers 41,620 photos under 6,872 labels, so searches should name one visible thing
("lighthouse", "bicycle"); the planner is told so. That is plenty for hundreds of pictures on common
subjects. For thousands, or for rare subjects, add a free Openverse key. A source that is busy or out
of quota is dropped for the rest of the run, and the others carry on.

Clips without a key come from two places, at most 1080p. The models look at four frames of each,
so what happens between those moments, and all sound, goes unseen.

- **The Internet Archive** is asked first. It keeps 23,946 clips from Flickr, mostly under a minute
  and mostly filmed by the person who shared them. 4,927 are CC BY 2.0 and 2,508 CC BY-SA 2.0; the
  others forbid commercial use or changes. A spec that allows none of these licences does not use
  this source. "Waterfall" finds 74 under those two licences and "cooking" one, and about two in
  five are of the length and size the example asks for. Every word of a search has to occur, so
  one or two words find the most. The rest of the Archive is not searched, because anybody can
  upload there and name any licence.
- **Wikimedia Commons** has far more, as WebM, mostly CC BY-SA. Its search is shared and often busy:
  the run waits up to a minute, then goes on with the other source.

[`examples/local_videos.yaml`](../examples/local_videos.yaml) allows the licences of both. Clips
narrower than 720 pixels are left out at the Internet Archive, because the video schema refuses them.

## License ladder (two-layer policy)

1. **Acquisition defaults to known-free** — hits whose license is incompatible with the spec's
   `output_license` are skipped; `"unknown"` is compatible with nothing.
2. **Opt-in to the unverified web** — `discovery.allow_unknown_licenses: true` admits
   unknown-license assets, always *recorded as* `"unknown"`, never invented.
3. **Distribution is a separate consent** — `adh publish` **refuses public uploads while
   unknown-license assets are present** (private/unlisted/dry-run unaffected); explicit override
   with `--allow-unknown-licenses`.

Direct-web fetching is polite and guarded by construction
([`adh.net.httpfetch`](../src/adh/net/httpfetch.py)): per-domain rate limiting, robots.txt honoring
(crawl-delay capped at 10s), and SSRF defenses (scheme allow-list, private-range blocks,
per-hop DNS repinning, post-connect peer re-check). DRM boundaries are respected by design:
yt-dlp's default refusal of protected streams **is** the boundary and its bypass flags are never
set — if it plays in an open player we can fetch it; Netflix-class DRM stays out.

Delivery picks a trainer layout via `delivery_layout`: `"hf"` (default; `media/<sha256>.<ext>`,
`media/metadata.jsonl` with each file's caption, and the full records as parquet/jsonl) or `"ltx"` (LTX-Video trainer: `videos/NNNNN_<sha8>.mp4` +
aligned `metadata.jsonl` + `prompts.txt` — sensible for video). Custom layouts register through
[`delivery/layouts.py`](../src/adh/delivery/layouts.py). Manifest rows of `kind:"asset"` flow into
publish uploads, Croissant distributions, and quality stats automatically.

Opening an `"hf"` dataset, from inside its folder:

```python
from datasets import load_dataset

rows = load_dataset("imagefolder", data_dir="media")["train"]
rows[0]["image"], rows[0]["text"]
```

Live recipes:

```bash
# Images and captions, no API key at all (examples/local_images.yaml):
uv sync --extra media --extra agents --extra deliver
uv run adh make examples/local_images.yaml

# Keyless open-web images — no API key required (examples/openverse_images.yaml):
uv sync --extra web --extra agents --extra deliver
uv run adh run examples/openverse_images.yaml --yes
uv run adh publish examples/openverse_images.yaml --repo-id <you>/images --dry-run

# Stock video clips (examples/dance_i2v_ltx.yaml):
export PEXELS_API_KEY=<free key from https://www.pexels.com/api/>
uv sync --extra web --extra media --extra webvideo --extra agents --extra deliver
uv run adh run examples/dance_i2v_ltx.yaml --yes
```

With no backend at all the MEDIA channel reports itself unavailable loudly on stderr — media jobs
surface an explicit coverage-gap note rather than silently degrading to a text crawl.

See also the [README](../README.md) and the [operations guide](operations.md).
