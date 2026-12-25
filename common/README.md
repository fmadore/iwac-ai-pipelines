# Shared Utilities

This directory contains shared modules used across all pipelines. It is the only
importable package (`pip install -e .`); pipeline scripts are run directly.

## Module index

| Module | Purpose | Section |
|---|---|---|
| `omeka_client.py` | Authenticated Omeka S client: retry, pagination, batch fetch, whole-item update | [Omeka S Client](#omeka-s-client-omeka_clientpy) |
| `omeka_text_updater.py` | The `03` write step for literal text: change detection, `@language` values, model annotation, upload ledger | [Omeka Text Updater](#omeka-text-updater-omeka_text_updaterpy) |
| `omeka_link_updater.py` | The same idempotent write for resource links, each added link annotated with its model | [Omeka Resource-Link Updater](#omeka-resource-link-updater-omeka_link_updaterpy) |
| `link_update_cli.py`, `reconciliation_cli.py` | The link write step and the reconciliation run shared by NER and reference indexing | [Link Update and Reconciliation Runs](#link-update-and-reconciliation-runs-link_update_clipy-reconciliation_clipy) |
| `reconciliation.py` | Matching of extracted terms against authority records: exact keys, ambiguity across sets, fuzzy candidates for review | — |
| `write_guard.py` | The gate in front of every bulk write: `--dry-run`, `--yes`, pre-write backup, confirmation | [Write Guard](#write-guard-write_guardpy) |
| `iwac_config.py` | Constants of the IWAC instance: property IDs, authority item sets, the model authority items; `require_property_ids()` stops a write whose property ID cannot be resolved | — |
| `llm_registry.py` | The model catalogue, model tiers and per-model defaults; no SDK import | [LLM Provider Configuration Guide](#llm-provider-configuration-guide) |
| `llm_provider.py` | Provider adapters behind one interface: `generate()`, `generate_structured()`, usage totals | [LLM Provider Configuration Guide](#llm-provider-configuration-guide) |
| `gemini_utils.py` | Gemini client with a finite deadline and the served-model check, the choice between a Developer API key and Vertex AI, Files API upload, text extraction | [Gemini Parameters](#gemini-parameters) |
| `gemini_page_processor.py` | The page-by-page PDF loop shared by OCR and HTR | [Gemini Page Processor](#gemini-page-processor-gemini_page_processorpy) |
| `claude_page_processor.py` | The same loop with Claude reading each page; a refused page is recorded as failed, never re-run on another model | — |
| `mistral_ocr.py` | Mistral Document AI: pinned model id checked against the served one, tables put back in the page, Markdown to plain text, block classification with block and page confidence, splitting of files over 50 MB, Batch API jobs at half price | — |
| `pdf_utils.py`, `pdf_downloader.py` | Parse a PDF once and serve single pages; the shared Omeka PDF download step | — |
| `downloader.py` | Streaming download through a `.part` file | [Streaming Downloader](#streaming-downloader-downloaderpy) |
| `ffmpeg_utils.py` | ffmpeg/ffprobe discovery, conversion, MIME lookup | [FFmpeg Utilities](#ffmpeg-utilities-ffmpeg_utilspy) |
| `rate_limiter.py`, `retry.py` | Proactive throttling, quota-exhaustion detection, the retry decorator | [Rate Limiter](#rate-limiter-rate_limiterpy), [Retry Decorator](#retry-decorator-retrypy) |
| `checkpoint.py` | Atomic JSON checkpoints; a fingerprint of model, prompt and input decides resume or regenerate | [Durable Checkpoints](#durable-checkpoints-checkpointpy) |
| `artifacts.py`, `run_context.py`, `outcomes.py`, `instrument.py` | Output sidecars with source and output hashes, the model context a run records, batch exit status, instrument identity for the sentiment panel | [Output sidecars](#output-sidecars-artifactspy-run_contextpy-outcomespy) |
| `prompt_loader.py` | Discovery and selection among several `prompts/*.md` | — |
| `log_redaction.py` | `configure_logging()` and credential redaction | [Logging](#logging-log_redactionpy) |
| `console_utils.py` | The progress bar, tables and early-stop panel every pipeline prints | [Console Utilities](#console-utilities-console_utilspy) |

Modules without a section are documented in their own docstrings.

## Omeka S Client (`omeka_client.py`)

Authenticated client for the Omeka S REST API with automatic retry and pagination.

### Quick Start

```python
from common.omeka_client import OmekaClient

client = OmekaClient.from_env()  # Reads OMEKA_BASE_URL, OMEKA_KEY_IDENTITY, OMEKA_KEY_CREDENTIAL
items = client.get_items(item_set_id=123)
articles = client.get_items(resource_class_id=36, modified_after="2026-08-01")
total = client.count_items(resource_class_id=36)
item = client.get_item(456)
client.update_item(456, item_data)
```

### API Reference

| Method | Description |
|--------|-------------|
| `OmekaClient.from_env()` | Create client from `.env` variables |
| `get_items(item_set_id=None, **filters)` | Every item matching any `/api/items` filter (`item_set_id`, `resource_class_id`, `resource_template_id`, `modified_after`, `property[0][…]` …); follows `Omeka-S-Total-Results` and warns if the count moves during the walk |
| `iter_items(...)` | The same, streamed a page at a time — for a corpus whose `bibo:content` is too much to hold |
| `count_items(**filters)` | The match count from the header, one request |
| `list_page(page, per_page, **filters)` | One page, for samplers that pick pages at random |
| `get_items_by_ids(ids)` | Many items in pages of `id[]`, as `{id: item}` — a write step pre-fetches this way instead of one GET per item |
| `search_items_by_property(property_id, value)` | Items with an exact value; raises `OmekaRequestError` on a transport failure rather than answering "no match" |
| `get_item(item_id)` | Fetch a single item by ID |
| `get_item_set(item_set_id)` | Fetch item set metadata |
| `get_property_id(term)` | Resolve a vocabulary term to its property id at runtime |
| `update_item(item_id, data)` | PATCH an item (returns `True`/`False`); the payload must be the whole item |
| `create_item(data)` | POST a new item |
| `get_resource(url)` | GET any Omeka S resource URL |
| `append_resource_links(...)` | Add `resource:item` links to a payload, skipping ids already present |
| `upsert_property_value(...)` | **Deprecated** — drops `@annotation`, ignores `@language`; use `omeka_text_updater.apply_text_value` |

The client includes:
- **Automatic retry** on transient errors (429, 500-504) with `backoff_factor=1`
  (0, 2, 4, 8, 16 s) and `Retry-After` honoured — Omeka core never rate-limits,
  so this is for an overloaded PHP host, not for quota
- **Deterministic pagination** — Omeka sorts by id, and the walk stops at the
  announced total rather than on the first short page
- **`server_version`** — the `Omeka-S-Version` header from the last response,
  for run provenance
- **Environment-based configuration** via `python-dotenv`
- Credentials go in the query string (Omeka offers no header alternative), and
  `requests` echoes the URL in error messages: every entry point calls
  `common.log_redaction.configure_logging()`, which installs the redaction, so
  logs stay masked

### Environment Variables

```bash
OMEKA_BASE_URL=https://your-instance.com/api
OMEKA_KEY_IDENTITY=your_key_identity
OMEKA_KEY_CREDENTIAL=your_key_credential
```

---

## Link Update and Reconciliation Runs (`link_update_cli.py`, `reconciliation_cli.py`)

NER and reference indexing end the same way: reconcile `Spatial AI` / `Subject
AI` terms against the authority records, then append the reconciled ids to
Omeka as `dcterms:spatial` / `dcterms:subject` links. Both runs live here once;
`AI_NER/02`, `AI_NER/03`, `AI_reference_indexing/03` and `05` are entry points
that name their folder, banner and file tags.

- `reconciliation_cli.run_reconciliation(client, csv, subject_tag=...)` —
  spatial pass, subject + topic pass (built together so a term in both sets is
  reported as ambiguous), fuzzy candidates for the rest. A list with nothing
  left to put in it is removed, so what is on disk belongs to the latest run.
- `link_update_cli.run_link_update(args, output_dir=..., banner=..., backup_label=...)`
  — model provenance from the checkpoint (`--model` overrides, prompt otherwise),
  batch pre-fetch of every item named by the CSV, one `iwac:nerModel`
  annotation per link added, `WriteGuard` gate and pre-write dump. Without
  `--input` it takes the newest `*_reconciled.csv`, unless `AI_NER/02b` has
  checked that file: it then lists the versions and asks for `--input`.

---

## Omeka Resource-Link Updater (`omeka_link_updater.py`)

Shared idempotent fetch/mutate/PATCH transaction for pipelines that append
`resource:item` values such as `dcterms:subject` and `dcterms:spatial`. It
deduplicates existing links and reports `updated`, `would_update`, `unchanged`,
`not_found`, `failed`, or `invalid_id`, so a failed PATCH never inflates
persisted-link counts and a dry run reports the totals a live run would produce.

`on_pre_write` fires once per item that is *about to change*, with the item
exactly as fetched. That snapshot is the only pre-write state that exists.

```python
from common.omeka_link_updater import ResourceLinkSpec, update_item_resource_links

pre_write = []
result = update_item_resource_links(client, item_id, [
    ResourceLinkSpec("dcterms:subject", subject_property_id, subject_ids, "Subject"),
], dry_run=guard.dry_run, on_pre_write=pre_write.append)
```

---

## Write Guard (`write_guard.py`)

The gate every Omeka write entry point must pass through: `--dry-run`, `--yes`,
`--backup-dir`, `--no-backup`, a blast-radius panel, and a pre-write payload dump.

This exists because of a real incident. On 2026-08-02 `AI_NER/03_Omeka_update.py`
had no argument parser, so a `--help` invocation was not recognised as a request
for help — it fell straight through to the real update and PATCHed 630 live items
before it was killed. **Ignoring argv is the dangerous part.** A write script must
refuse an argument it does not understand rather than treat it as consent.

```python
parser = argparse.ArgumentParser(description="...")
add_write_guard_args(parser, default_backup_dir=OUTPUT_DIR)
args = parser.parse_args()
guard = WriteGuard.from_args(args, default_backup_dir=OUTPUT_DIR)

if not guard.confirm(console, action="Append subject links",
                     base_url=client.base_url, item_count=len(rows)):
    return 1
...
guard.dump_backup(pre_write, label="ner_links")
```

A closed or non-interactive stdin counts as declining: an unattended run has to
pass `--yes` on purpose rather than inherit consent from an EOF.

---

## Durable Checkpoints (`checkpoint.py`)

`JsonCheckpoint` records both completed entries and an exact provenance context
(model ID, prompt hash, input scope). A resume refuses incompatible context
instead of silently mixing two runs. `atomic_write_text()` writes through a
temporary file and `os.replace`, so interrupted writes do not leave a partial
artifact at the final path.

### Output sidecars (`artifacts.py`, `run_context.py`, `outcomes.py`)

A checkpoint says which inputs a run finished; the sidecar says whether a given
output file may be uploaded. `invalidate_artifact(path)` writes an incomplete
`<file>.artifact.json` *before* generation starts, and `commit_artifact()`
replaces it last, with the run context, the source hash, the output hash and the
hashes of any companion files (the English half of a summary pair). An
interrupted or failed regeneration therefore leaves old text on disk that no
write step will accept. `read_artifact()` re-checks every hash; the `03` steps
call `validated_model()` / `checkpoint_artifacts()`, which refuse a folder
mixing two models or holding output the checkpoint does not vouch for.
`artifact_matches(path, context, source_sha256)` answers whether a complete
output came from this source under these settings, which is how a script skips
what an earlier run finished.

The context recorded is `run_context.model_context(option, config)`: the model
and the configuration *after* the same clamping the client applies, so a record
names the thinking level or reasoning effort the provider received, not the one
the pipeline asked for. `outcomes.batch_exit_code()` makes a batch exit
non-zero when any requested item failed, was missing, empty or incomplete.
`outcomes.pool_until_quota()` runs jobs on threads and cancels those still
queued when the quota runs out, another model answers, or Ctrl-C is pressed. See
[the pipeline contracts](../docs/PIPELINE_CONTRACTS.md) for what each pipeline
writes.

---

## FFmpeg Utilities (`ffmpeg_utils.py`)

Shared FFmpeg discovery, pydub configuration, video/audio format constants, conversion, splitting, and cleanup helpers for multimodal pipelines.

### Quick Start

```python
from common.ffmpeg_utils import (
    AUDIO_FORMATS, VIDEO_FORMATS,
    get_ffmpeg_paths, setup_pydub, is_video_file, get_mime_type,
    convert_video_to_audio, split_audio, cleanup_files,
)

# Discover ffmpeg/ffprobe (cached after first call)
paths = get_ffmpeg_paths()  # FFmpegPaths(ffmpeg, ffprobe) or None

# Configure pydub to use discovered paths
if setup_pydub():
    segments = split_audio(audio_path, output_dir, segment_minutes=10)

# Convert video to audio
audio = convert_video_to_audio(video_path, output_dir)

# Unified MIME type lookup (audio + video + mimetypes fallback)
mime = get_mime_type(Path("file.mp3"))  # "audio/mpeg"
```

### API Reference

| Function / Constant | Description |
|---------------------|-------------|
| `AUDIO_FORMATS` | `dict[str, str]` — 8 audio extension-to-MIME mappings |
| `VIDEO_FORMATS` | `dict[str, str]` — 12 video extension-to-MIME mappings |
| `AUDIO_EXPORT_FORMAT_MAP` | `dict[str, str]` — the ffmpeg muxer to export each extension with (`.aac` is `adts`) |
| `get_ffmpeg_paths()` | Discover ffmpeg/ffprobe; returns `FFmpegPaths` namedtuple or `None` |
| `setup_pydub()` | Import pydub and configure it with discovered paths; returns `bool` |
| `is_video_file(path)` | Check extension against `VIDEO_FORMATS` + mimetypes fallback |
| `get_mime_type(path)` | Lookup in `AUDIO_FORMATS` + `VIDEO_FORMATS` + mimetypes fallback |
| `probe_duration_seconds(path)` | Media duration via ffprobe; `None` (never raises) when unavailable |
| `convert_video_to_audio(video, out_dir)` | ffmpeg subprocess call; returns output `Path` or `None` |
| `split_audio(audio, out_dir, minutes)` | pydub-based splitting; returns `[audio]` on failure |
| `cleanup_files(paths, remove_parents)` | Delete files and optionally empty parent directories |

---

## Rate Limiter (`rate_limiter.py`)

Shared rate-limiting and quota-exhaustion utilities for API pipelines. Prevents wasting time retrying when daily quota is exhausted, and optionally throttles requests to stay under RPM limits.

### Quick Start

```python
from common.rate_limiter import RateLimiter, QuotaExhaustedError, is_quota_exhausted

# Proactive throttling (e.g. free tier: 5 RPM)
limiter = RateLimiter(requests_per_minute=5)
limiter.wait()  # call before each API request

# Quota detection in error handlers
try:
    response = client.models.generate_content(...)
except APIError as e:
    if is_quota_exhausted(e):
        raise QuotaExhaustedError(str(e))  # stops pipeline immediately
```

### API Reference

| Component | Description |
|-----------|-------------|
| `QuotaExhaustedError` | A daily quota or the account's credit is used up — the pipeline should stop. `ServedModelMismatchError` subclasses it |
| `is_quota_exhausted(error)` | `True` for a used-up quota or an empty account, `False` for a transient rate limit |
| `is_mistral_quota_exhausted(error)` | The same for Mistral's errors |
| `RateLimiter(rpm, logger)` | Proactive throttler; `wait()` sleeps to space requests at `60/rpm` second intervals |

### Quota Detection

The `is_quota_exhausted()` function distinguishes between:
- **Transient rate limits** (per-minute): worth retrying after a short delay
- **Quota exhaustion** (per-day, billing): stop immediately; retrying is pointless

What counts as exhausted, by HTTP status:

| Status | Exhausted when |
|---|---|
| 402 | always |
| 400 | the message says `credit balance` or `API usage limits` — Anthropic, on an empty balance or a spending limit |
| 403 | the message says `limit exceeded` — OpenRouter, once the credit limit of a key or workspace is used up |
| 429 | the message names a daily or billing quota. OpenAI's `insufficient_quota` always; its `rate_limit_exceeded` only when the limit is per day |

A 429 that states a wait of five minutes or less is transient whatever else it says, because Google words a per-minute throttle exactly like an exhausted quota. The bare `RESOURCE_EXHAUSTED` status is **not** enough for the same reason. `is_mistral_quota_exhausted()` reads Mistral's 402 and 429.

The six text adapters in `llm_provider.py` raise `QuotaExhaustedError` themselves, so a text pipeline only has to let it through. `console_utils.stop_panel(error)` prints what stopped the run.

---

## Retry Decorator (`retry.py`)

Exponential backoff decorator with jitter and quota-aware passthrough.

```python
from common.retry import retry_with_backoff

@retry_with_backoff(max_retries=3, base_delay=2.0)
def call_api():
    ...
```

Features:
- Exponential backoff with random jitter (prevents synchronised retries)
- A wait the server names ("Please retry in 23.3s", `rate_limiter.retry_delay_seconds`)
  is used instead when it is longer — a guess shorter than it is a wasted attempt
- `QuotaExhaustedError` and `PermanentError` are always re-raised immediately
  (never retried); `llm_provider.TruncatedOutputError` is a `PermanentError`
- `is_retryable=` refines which exceptions are retried (a 400 is not)

---

## Gemini Page Processor (`gemini_page_processor.py`)

The page-by-page Gemini PDF loop, shared by `AI_ocr_extraction/02` and
`AI_htr_extraction`. Handles splitting the PDF, the inline→Files-API fallback,
retrying only transient failures, interpreting `finish_reason`, joining pages
with `--- Page N ---` markers, skipping PDFs an earlier run finished, and
aborting the batch on quota exhaustion.

```python
from common.gemini_page_processor import (
    GeminiPageProcessor, PageFallback, PagePolicy, process_pdf_batch,
)

processor = GeminiPageProcessor(
    client, model_name, generation_config,
    PagePolicy(
        user_prompt="Transcribe this page.",
        media_resolution="HIGH",   # per-Part; a PDF page accepts at most HIGH
        on_blocked=ask_again_in_other_words,           # optional: the same model
        fallback=PageFallback("mistral-ocr-4-1", read_page),  # optional: another model
    ),
    rate_limiter=RateLimiter(rpm),
    console=console,
)
batch = process_pdf_batch(processor, pdf_files, output_dir, progress=progress, force=args.force)
```

Behaviour worth knowing:

- `PagePolicy.media_resolution` is set on the inline part and on the uploaded
  file alike. A PDF part accepts at most `HIGH`; `ULTRA_HIGH` is image-only, a
  400 on every Gemini model, and `PagePolicy` refuses it. Until 2026-10-23 OCR
  and HTR asked for it, so every inline request failed and every page fell back
  to an upload that carried no resolution at all — read at the default MEDIUM.
- Inline requests are gated on `INLINE_REQUEST_LIMIT_BYTES`, not a hand-picked
  megabyte figure. Larger pages go straight to the Files API. Vertex AI has no
  Files API, so there every page goes inline.
- Each path tries up to `PagePolicy.max_retries` times, with backoff, on
  transient errors only (429/500/503, a timeout, a lost connection). A page that
  fails inline is then tried through the Files API.
- `MAX_TOKENS` salvages the partial transcription and appends
  `gemini_utils.TRUNCATION_MARKER` — the same marker audio and YouTube
  transcripts carry.
- `RECITATION`, and `MAX_TOKENS` before the first word, are answers rather than
  failed requests (`PageNotRead`): the page is not sent again. On `RECITATION`,
  `on_blocked` first asks the same model in other words.
- `PagePolicy.fallback` hands the pages still unread to another model. The
  sidecar lists them (`fallback_pages`, `fallback_model`) and the document stays
  in `partial/`, because the write step records one model per text.
- A PDF whose text is already complete under the same model, prompt and settings
  is skipped (`PdfResult.skipped`); `force=True` reads it again.
- `BatchResult.stop_error` holds what ended the batch early, for `stop_panel()`.
- Failures are recorded in `PdfResult`, never written into the output text — an
  `[ERROR: ...]` placeholder in an archival transcript would end up in Omeka.
- No output file is written unless at least one page succeeded, so `PdfResult.ok`
  means "this run produced something", not "a file of some size exists".

`claude_page_processor.ClaudePageProcessor` subclasses it for Claude Sonnet 5.5
and replaces only `process_page`: the page goes in as a PDF `document` block,
depth is `output_config.effort` (`claude_request_config()`), `max_tokens`
salvages like `MAX_TOKENS`, a refusal skips the page with no model fallback, and
an exhausted credit balance — a 400 on Anthropic — raises `QuotaExhaustedError`.
Build the client with `build_claude_client()` for the finite deadline.

---

## Omeka Text Updater (`omeka_text_updater.py`)

The `03` write step shared by `AI_summary`, `AI_ocr_extraction`,
`AI_ocr_correction`, `AI_audio_summary`, `AI_youtube_transcription`,
`AI_publication_extraction` and `AI_summary_issue`. Every one of them takes the
same `--dry-run` / `--yes` / `--backup-dir` / `--no-backup` flags from
`common/write_guard.add_write_guard_args()`.

```python
from common.omeka_text_updater import PropertyTarget, run_text_updates, updates_from_directory

target = PropertyTarget(
    term="bibo:shortDescription",
    property_id=summary_property_id,
    property_label="shortDescription",
    annotation_term="iwac:summaryModel",
    annotation_value=model_value,
)
add_write_guard_args(parser, default_backup_dir=BACKUP_DIR)
guard = WriteGuard.from_args(parser.parse_args())
stats = run_text_updates(
    client, updates_from_directory(Path("Summaries_FR_TXT")), target,
    console=console, guard=guard, backup_label="summaries",
)
```

Every pipeline using it gets: the full item fetched and PATCHed back (never a
trimmed payload), `@annotation` attached to the value just written, unchanged
items skipped rather than re-PATCHed, and a `--dry-run` plus confirmation gate.
`updates_from_directory` reads `<item_id>.txt` files (`texts_from_directory`
returns the same as an `{item_id: text}` map); build `TextUpdate` objects
yourself when items are matched some other way (the transcription updater
resolves `dcterms:identifier` first).

Transcripts carry no sidecar; their `Generated using:` header names the model.
`model_key_from_generators()` turns the headers of a batch into the key to
annotate with. It refuses a folder holding two models' transcripts, and a model
without an authority item unless `--model` was passed. The audio and YouTube
`03` steps use it.

### Several values on one property

`PropertyTarget.language` writes `@language` and, more importantly, decides
**which literal the write owns**. Without it a second write would clobber the
first: `OmekaClient.upsert_property_value` matches the first literal on a
property whatever its language, which is why `apply_text_value` no longer
delegates to it. A target with `language=None` keeps that language-blind rule,
so the OCR, correction and transcription updaters are unaffected.

`TextUpdate.extra_values` carries additional `(target, text)` pairs applied in
the **same PATCH**. AI_summary writes its French and English summaries this way:

```python
french = PropertyTarget(..., language="fr", adopt_untagged=True)
english = PropertyTarget(..., language="en")

update = TextUpdate("2231.txt", 2231, "Résumé…", extra_values=[(english, "Summary…")])
run_text_updates(client, [update], french, console=console)
```

`adopt_untagged` claims a pre-existing literal that carries no `@language`,
tagging it on the way past. Set it on the language that owns the legacy values —
IWAC's French summaries predate the tag — so a bilingual run upgrades them
instead of appending a second French value. Never set it on more than one target
of the same property: the first write would take the untagged literal and the
second would take it back.

An empty text is skipped rather than written, so a missing translation cannot
blank a value Omeka already holds; an item counts as `empty` only when *every*
one of its values is blank.

### Upload ledger

`UploadLedger` records a digest of each text a write step put on each item, per
property and language and per Omeka instance, in an append-only JSONL file.
`already_written(update, target)` lets a step skip unchanged output without a
GET. `held_back_reason(update, target, item)` passed as `run_text_updates(check=...)`
refuses to overwrite a value the step did not write (status `held_back`), and
`record()` passed through `on_result` keeps the ledger current. A run that
writes one language leaves the other's record as it was. `AI_summary/03`
uses it; the other `03` steps do not yet.

### Pre-write backup

Pass `backup_dir=` and every item's pre-write JSON is appended to a timestamped
`.jsonl` there — **flushed before its PATCH**, and only for items that actually
change:

```python
run_text_updates(client, updates, target, backup_dir=Path("backups"),
                 backup_label="summaries")
```

This is deliberately not `write_guard.WriteGuard.dump_backup`, which buffers
every payload and writes once at the end. That is right for a few hundred items
and wrong for a corpus pass: it holds ~50 MB of OCR in memory for 12k articles,
and a crash at item 7,000 leaves no backup at all — exactly when one is needed.
`open_backup()` is the streaming equivalent and yields `None` on a dry run,
which callers pass straight through.

---

## Logging (`log_redaction.py`)

Every entry point sets up logging with one call at the top of `main()`:

```python
from common.log_redaction import configure_logging

configure_logging(log_file=SCRIPT_DIR / "log" / "ocr.log", terminal=False)  # file only
configure_logging(logging.WARNING)                                         # quiet script
configure_logging(logging.INFO, console=console)                            # through rich
```

It configures the root logger, installs credential redaction on every handler
(Omeka keys ride in query strings, and urllib3 logs whole URLs), and holds
`httpx` at WARNING unless the level is DEBUG — httpx sits under the OpenAI,
Mistral and Gemini SDKs and otherwise logs one line per request. It is never
called at import: a script a test imports must not open log files in the
repository. It uses `logging.basicConfig`, so a process that already has
handlers (pytest does) is left as it is.

---

## Console Utilities (`console_utils.py`)

One definition of the rich furniture every pipeline prints.

```python
from common.console_utils import count_table, key_value_table, print_file_table, standard_progress

with standard_progress(console) as progress:
    task = progress.add_task("[cyan]Working...", total=len(items))
    ...
    progress.update(task, advance=1)

console.print(key_value_table([("Model", "gemini-3.8-flash"), ("Items", "42")]))
```

Rows whose value is `None` are skipped, so optional settings can be expressed
inline rather than guarded with an `if` around each `add_row`.

`stop_panel(error)` is what a script prints when a `QuotaExhaustedError` ends its
run: it says whether the quota or credit is used up or another model answered,
since only the first is fixed by waiting.

---

## Streaming Downloader (`downloader.py`)

`stream_download(url, path, timeout=...)` — writes to a `.part` temp file and
moves it into place on success (`Path.replace`, so a stale copy is overwritten on
Windows too), checking `Content-Length` where the server provides it and the
transfer is not compressed (the header then counts the compressed bytes). Used
by `pdf_downloader.py` and `AI_audio_summary/01`. The temp file is the point:
these pipelines re-run against the same output directory, and a transfer
interrupted halfway must not be mistaken for a finished file next time.

---

# LLM Provider Configuration Guide

This guide explains how to use `llm_registry.py` for model configuration and
`llm_provider.py` for provider calls. The provider re-exports the registry API,
so existing imports remain compatible.

## Overview

The `LLMConfig` class lets individual scripts customise AI behaviour without modifying the shared provider code. You can configure:

- **OpenAI**: `reasoning_effort`, `text_verbosity` and `service_tier`
- **Gemini / Gemma**: `thinking_level` ("minimal", "low", "medium", or "high"),
  clamped per model to the rungs that model actually has
- **Mistral**: `reasoning_effort` on Mistral Small 4 (`none`/`high`), Large 4
  (`low`/`medium`/`high`), and the Mistral-hosted open models (`low`/`high`/`max`)
- **Anthropic**: `reasoning_effort`, sent as `output_config.effort`
  (`low` … `max`; `minimal` becomes `low`)
- **OpenRouter / self-hosted**: `reasoning_effort` on the models that accept one

Every client also takes `request_timeout_seconds` (default 300 s, or the
model's own `ModelOption.request_timeout_seconds` where the vendor advises
more: 900 s for Gemini 4 Carbon and Neon) and `sdk_max_retries`. Which effort a
model actually receives is decided once, by
`llm_registry.resolve_reasoning_effort()`, for the clients and for the run
record alike.

`temperature` is deliberately absent from that list. See
[Temperature](#temperature-dont-set-it) below.

## Available Models

The provider supports these models via the `MODEL_REGISTRY`:

| Key | Provider | Model ID | Label | Description |
|-----|----------|----------|-------|-------------|
| `gpt-6-luna` | OpenAI | `gpt-6-luna` | ChatGPT (GPT-6 Luna) | Cost-optimised tier, $0.10/$0.01/$0.50 per 1M; current Luna selection (authority item 125260) |
| `gpt-5.6-luna` | OpenAI | `gpt-5.6-luna` | ChatGPT (GPT-5.6 Luna) | Kept for the sentiment panel and historical provenance (authority item 79610); no alias resolves to it |
| `gpt-6.1-terra` | OpenAI | `gpt-6.1-terra` | ChatGPT (GPT-6.1 Terra) | Mid tier, $1/$0.05/$5 per 1M; effort `none`…`max`; in the correction tier only (authority item 217965) |
| `gpt-5.6-terra` | OpenAI | `gpt-5.6-terra` | ChatGPT (GPT-5.6 Terra) | Previous balanced tier, $2/$0.20/$12 per 1M |
| `gpt-6.2-sol` | OpenAI | `gpt-6.2-sol` | ChatGPT (GPT-6.2 Sol) | Large tier, $2/$0.10/$10 per 1M ($4/$15 above 272K input tokens); effort `low`…`max`, no `none`; no flex tier; in the correction tier only, no authority item yet |
| `gpt-6.2-astra` | OpenAI | `gpt-6.2-astra` | ChatGPT (GPT-6.2 Astra) | Most capable OpenAI tier, $8/$0.40/$40 per 1M; effort `low`…`max`, no `none`; no flex tier; in the correction tier only, no authority item yet |
| `gpt-6.1-sol` | OpenAI | `gpt-6.1-sol` | ChatGPT (GPT-6.1 Sol) | Superseded by GPT-6.2 Sol; $2/$0.10/$10 per 1M; effort `low`…`max`; reachable by key and `gpt-6.1` (authority item 217964) |
| `gpt-6-sol` | OpenAI | `gpt-6-sol` | ChatGPT (GPT-6 Sol) | Superseded by GPT-6.1 Sol; $2/$0.20/$10 per 1M (input 2x, output 1.5x above 272K input tokens) |
| `gpt-5.6-sol` | OpenAI | `gpt-5.6-sol` | ChatGPT (GPT-5.6 Sol) | Previous flagship, $5/$0.50/$30 per 1M; reachable by its own key and `gpt-5.6` |
| `gpt-6-astra` | OpenAI | `gpt-6-astra` | ChatGPT (GPT-6 Astra) | Superseded by GPT-6.2 Astra; reachable by key (authority item 217966) |
| `gemini-3.8-flash` | Gemini | `gemini-3.8-flash` | Gemini 3.8 Flash | Version-pinned, `LOW`/`MEDIUM`/`HIGH` thinking only; $0.75/$3.75 per 1M until 2026-12-31, then $1.50/$7.50. **The Flash every tier offers** (authority item 195175) |
| `gemini-3.7-flash` | Gemini | `gemini-3.7-flash` | Gemini 3.7 Flash | Deprecated: Google answers it with 3.8, so `check_served_model` refuses a run on it. Kept for the annotations written with item 111774; in no tier |
| `gemini-flash` | Gemini | `gemini-flash-latest` | Gemini Flash | Rolling alias that moves with each Flash release; in no tier — use a pinned key unless the run stamps nothing |
| `gemini-flash-lite` | Gemini | `gemini-flash-lite-latest` | Gemini Flash-Lite | Most cost-effective, lowest latency |
| `gemini-pro` | Gemini | `gemini-pro-latest` | Gemini Pro | Rolling alias; in no tier — Gemini 4 Carbon and Hydrogen replace it |
| `gemini-3.6-flash` | Gemini | `gemini-3.6-flash` | Gemini 3.6 Flash | Version-pinned; superseded by 3.7, kept for the backlog it already annotated |
| `gemini-3.5-flash-lite` | Gemini | `gemini-3.5-flash-lite` | Gemini 3.5 Flash-Lite | Version-pinned; formerly the generation-2 sentiment panel's Gemini seat (replaced by Gemma 4 31B before annotating) |
| `gemini-3.1-flash-lite` | Gemini | `gemini-3.1-flash-lite` | Gemini 3.1 Flash-Lite | Version-pinned |
| `gemini-3.1-pro` | Gemini | `gemini-3.1-pro-preview` | Gemini 3.1 Pro | Kept for the annotations written with item 78536; in no tier |
| `gemini-4-hydrogen` | Gemini | `gemini-4-hydrogen` | Gemini 4 Hydrogen | Gemini 4 fast tier; `LOW`/`MEDIUM`/`HIGH`/`XHIGH` thinking; $1.50/$7.50 per 1M. In the document and correction tiers (authority item 217961) |
| `gemini-4-neon` | Gemini | `gemini-4-neon` | Gemini 4 Neon | Between Hydrogen and Carbon; `LOW`/`MEDIUM`/`HIGH`/`XHIGH` thinking (verified live 2026-12-08); $3/$15 per 1M; no free tier; 900 s request deadline. In the document and correction tiers (authority item 242451) |
| `gemini-4-carbon` | Gemini | `gemini-4-carbon` | Gemini 4 Carbon | Google's strongest model; `LOW`/`MEDIUM`/`HIGH` thinking only; $4/$20 per 1M; 900 s request deadline. **The quality choice** in the document and correction tiers (authority item 217963) |
| `gemma-4` | Gemini | `gemma-4-31b-it` | Gemma 4 31B | Dense open-weights flagship, served on `GEMINI_API_KEY`; text + image only, `MINIMAL`/`HIGH` thinking only |
| `gemma-4-openrouter` | OpenRouter | `google/gemma-4-31b-it` | Gemma 4 31B (OpenRouter) | The same weights through OpenRouter under `data_collection: deny`; the route NER, reference indexing and the sentiment panel use |
| `mistral-large-4` | Mistral | `mistral-large-4-0` | Mistral Large 4 | Flagship, 1M context; effort `low`/`medium`/`high`; in the correction tier only |
| `mistral-large` | Mistral | `mistral-large-2512` | Mistral Large 3 | 41B active params MoE |
| `ministral-14b` | Mistral | `ministral-14b-2512` | Ministral 3 14B | Fast, cost-effective |
| `mistral-small` | Mistral | `mistral-small-2603` | Mistral Small 4 | Hybrid reasoning model |
| `glm-5.3-mistral` | Mistral | `zai-glm-5-3` | Z.ai GLM 5.3 (Mistral) | Open weights served by Mistral, text only; effort `low`/`high`/`max`; in the correction tier only |
| `glm-5.3-flash-mistral` | Mistral | `zai-glm-5-3-flash` | Z.ai GLM 5.3 Flash (Mistral) | Open weights served by Mistral, $0.15/$0.50 per 1M; effort `low`/`high`/`max`; in the correction tier only |
| `deepseek-v4.1-flash-mistral` | Mistral | `deepseek-v4-1-flash-1017` | DeepSeek V4.1 Flash (Mistral) | Open weights served by Mistral, preview, $0.30/$1.20 per 1M; effort `low`/`high`/`max`; in the correction tier only |
| `claude-haiku-5-5` | Anthropic | `claude-haiku-5-5` | Claude Haiku 5.5 | $0.10/$0.50 per 1M up to 100K-token prompts, $0.50/$2.50 above; adaptive thinking, effort `low`…`max` (default `medium`); needs `ANTHROPIC_API_KEY` |
| `claude-sonnet-5-5` | Anthropic | `claude-sonnet-5-5` | Claude Sonnet 5.5 | $2/$10 per 1M; effort `low`…`max`; also the Claude reader of the OCR/HTR page loop (`DOCUMENT_MODELS`) |
| `claude-opus-5-5` | Anthropic | `claude-opus-5-5` | Claude Opus 5.5 | Opus tier, the request surface of Sonnet 5.5 |
| `claude-fable-5-2` | Anthropic | `claude-fable-5-2` | Claude Fable 5.2 | Most capable Anthropic tier, $8/$40 per 1M |
| `qwen3.5-moe` | OpenRouter | `qwen/qwen3.5-122b-a10b` | Qwen3.5 122B-A10B | Apache-2.0 open weights, MoE 10B active, $0.26/$2.08 per 1M tokens |
| `qwen3.5-moe-small` | OpenRouter | `qwen/qwen3.5-35b-a3b` | Qwen3.5 35B-A3B | Apache-2.0 open weights, MoE 3B active, $0.14/$1.00 per 1M tokens |
| `qwen3.5-dense` | OpenRouter | `qwen/qwen3.5-27b` | Qwen3.5 27B | Apache-2.0 open weights, dense, $0.195/$1.56 per 1M tokens |
| `deepseek-v4-flash-0731` | OpenRouter | `deepseek/deepseek-v4-flash-0731` | DeepSeek V4 Flash 0731 | **Default text model**; official release, 284B/13B active, 1M context, from $0.09/$0.18 per 1M tokens |
| `deepseek-v4-flash` | OpenRouter | `deepseek/deepseek-v4-flash` | DeepSeek V4 Flash Preview | **Archive only** — in no tier, so no pipeline offers it; see below |
| `deepseek-v4-pro` | OpenRouter | `deepseek/deepseek-v4-pro` | DeepSeek V4 Pro | 1.6T/49B active MoE flagship, $0.435/$0.87 per 1M tokens |
| `qwen3.8-27b-selfhosted` | Self-hosted | `Qwen/Qwen3.8-27B` | Qwen3.8 27B (self-hosted) | Apache-2.0, dense 27.8B; served from your own vLLM endpoint — see [`serving/`](../serving/README.md). Reasoning `low`/`medium`/`xhigh` |
| `qwen3.8-27b-openrouter` | OpenRouter | `qwen/qwen3.8-27b` | Qwen3.8 27B (OpenRouter) | The same weights, hosted. **In no tier** — it exists to measure one route against the other, at $0.45/$3.20 per 1M |

### Model Aliases

For convenience, these aliases are also supported:

| Alias | Resolves To |
|-------|-------------|
| `openai` | `gpt-6-luna` |
| `luna` | `gpt-6-luna` |
| `terra` | `gpt-6.1-terra` |
| `sol`, `gpt-6.2` | `gpt-6.2-sol` |
| `astra` | `gpt-6.2-astra` |
| `gpt-6.1` | `gpt-6.1-sol` |
| `gpt-5.6` | `gpt-5.6-sol` |
| `gemini` | `gemini-3.8-flash` |
| `flash` | `gemini-3.8-flash` |
| `gemini-3.8` | `gemini-3.8-flash` |
| `neon` | `gemini-4-neon` |
| `argon`, `gemini-4`, `gemini-4-argon` | `gemini-4-carbon` (Argon was dropped; Google answers it with Carbon from 2026-12-15) |
| `mistral` | `mistral-large-4` |
| `ministral` | `ministral-14b` |
| `qwen` | `qwen3.5-moe` |
| `deepseek` | `deepseek-v4-flash-0731` |
| `deepseek-pro` | `deepseek-v4-pro` |
| `haiku` | `claude-haiku-5-5` |

OpenRouter slugs resolve as-is too, so a model id copied off openrouter.ai
(`qwen/qwen3.5-122b-a10b`) works without translation.

Where the same weights are reachable two ways, the vendor-prefixed slug names
the hosted route and the bare name the local one: `qwen3.8` is the self-hosted
entry, `qwen/qwen3.8-27b` the OpenRouter one. Note that the Hugging Face repo id
`Qwen/Qwen3.8-27B` lowercases to exactly that slug, so pasting it gets you the
hosted route — ask for the self-hosted entry by its short name.

The retired OpenAI keys still resolve: `gpt-5-mini` → `gpt-6-luna`, and
`gpt-5.1` / `gpt-5` → `gpt-6-sol`. Their underlying snapshots shut down on
2026-10-23, so prefer the new tier keys in new code.

See `MODEL_ALIASES` in `llm_registry.py` for the full list of legacy aliases.

## Quick Start

```python
from common.llm_provider import build_llm_client, get_model_option, LLMConfig

# Get model selection
model_option = get_model_option("openai")  # or use --model flag

# Configure for your use case
config = LLMConfig(
    reasoning_effort="high",
    text_verbosity="medium"
)

# Build client with config
llm_client = build_llm_client(model_option, config=config)

# Generate content
response = llm_client.generate(
    system_prompt="You are a helpful assistant.",
    user_prompt="Extract named entities from this text."
)
```

## Structured Outputs

`generate_structured()` returns an instance of a Pydantic model, using each provider's native structured output (and, on the open-model routes, a recovery path for JSON that arrives wrapped). Pipelines use it wherever they read fields back — NER, reference enrichment, citations, sentiment, the magazine index — and `generate()` for free text such as summaries and OCR correction.

### Using Structured Outputs

```python
from pydantic import BaseModel, Field
from typing import List
from common.llm_provider import build_llm_client, get_model_option

# Define your output schema with Pydantic
class NERResult(BaseModel):
    persons: List[str] = Field(description="List of person names")
    organizations: List[str] = Field(description="List of organization names")
    locations: List[str] = Field(description="List of place names")
    subjects: List[str] = Field(description="List of topic keywords")

# Build client
model_option = get_model_option("openai")
llm_client = build_llm_client(model_option)

# Generate with guaranteed structure
result = llm_client.generate_structured(
    system_prompt="Extract named entities from the text.",
    user_prompt="Paris is the capital of France. Emmanuel Macron is the president.",
    response_schema=NERResult
)

# Access typed results directly - no parsing needed!
print(result.persons)       # ['Emmanuel Macron']
print(result.locations)     # ['Paris', 'France']
```

### Never hand-build the JSON schema

Each provider gets the Pydantic class itself, not `model_json_schema()`:

| Provider | Call |
|---|---|
| OpenAI | `responses.create(text={"format": …})`, with the schema from `type_to_response_format_param(Model)` |
| Gemini | `GenerateContentConfig(response_schema=Model)` |
| Mistral | `chat.complete(response_format=response_format_from_pydantic_model(Model))` |
| Anthropic | `messages.create(output_config={"format": {"type": "json_schema", "schema": anthropic.transform_schema(Model)}})` |
| OpenRouter / Self-hosted | `chat.completions.create(response_format=type_to_response_format_param(Model))` |

For Gemini, google-genai also accepts `response_json_schema` (full JSON Schema,
where `response_schema` is converted to Google's OpenAPI subset). The adapters
still send the class to `response_schema`, which every schema here fits; moving
means re-checking Gemma 4 on the Gemini route, which nobody has done yet.

This matters for OpenAI in particular. Its `strict` mode requires
`additionalProperties: false` on every object and *every* property listed in
`required`, and `model_json_schema()` emits neither — it drops any field that has
a default from `required`. Passing that raw schema with `strict: true` is rejected
by the API, and a caller's retry loop will report it as a generic failure.
The SDK's `type_to_response_format_param` applies the same
`to_strict_json_schema()` transform as its `parse()` helpers, so the schema is
always valid.

**No client calls an SDK's `parse()`.** That helper validates the text and
raises before returning, so three different answers all look like malformed
JSON and get retried: one cut off at the output limit, a refusal, and an open
model's JSON inside a Markdown fence. Each client sends the schema `parse()` would
send, checks why the model stopped ([Truncated answers](#truncated-answers),
[Blocked answers](#blocked-answers)), and validates afterwards. The two
open-model clients also unwrap the JSON first (see
[OpenRouter Parameters](#openrouter-parameters));
`test_structured_output_never_delegates_parsing_to_the_sdk` guards that.

## Configuration Parameters

### Truncated answers

Every client checks why the model stopped. When it ran out of output room (or
the provider cut the answer), `generate()` and `generate_structured()` raise
`TruncatedOutputError` instead of returning the partial text, which reads as a
complete answer. The check reads OpenAI's `status: "incomplete"` (with or
without a stated reason; a `failed` or `cancelled` response raises too), Gemini's
`finish_reason: MAX_TOKENS`, Anthropic's `stop_reason: "max_tokens"` and the
chat-completions `finish_reason: "length"` that Mistral, OpenRouter and vLLM
report. Claude's thinking counts toward its 16K `max_tokens`. It is a `retry.PermanentError`, so
`retry_with_backoff` does not send the same request again; send less input.

### Blocked answers

A provider can decline with HTTP 200: Claude's `stop_reason: "refusal"`,
OpenAI's `refusal` content part, Gemini's `prompt_feedback.block_reason` or a
`SAFETY` / `RECITATION` / `PROHIBITED_CONTENT` / `OTHER` finish. Each raises
`BlockedOutputError` (a `PermanentError`, never retried) instead of returning an
empty or partial string that a pipeline would save as the item's result. The
same request is declined again on the same model; another model may answer it.

### Usage totals

Every client keeps `client.usage` (`UsageTotals`): requests, input/output
tokens, cached input, input written to the prompt cache (OpenAI and Claude bill
it at 1.25×; OpenRouter reports it for every backend), reasoning tokens where the
provider reports them, and cost where the provider states it (OpenRouter's `usage.cost`; elsewhere `None`
rather than a guess from a rate card). `usage.summary()` is one line for a run
summary, which NER, summarisation and reference enrichment print.

### OpenAI Parameters

| Parameter | Values | Default | Description |
|-----------|--------|---------|-------------|
| `reasoning_effort` | `"none"`, `"low"`, `"medium"`, `"high"`, `"xhigh"`, `"max"` | `"low"` | Controls reasoning depth and quality. `"none"` makes the model behave like a non-reasoning one — the cheapest option for mechanical work. GPT-6.1 Sol and GPT-6.2 have no `"none"`: they are sent `"low"`, their lowest level |
| `text_verbosity` | `"low"`, `"medium"`, `"high"` | `"low"` | Controls response length and detail |
| `store` | `True`, `False` | `False` | Whether OpenAI retains the request/response server-side. Off by default: these pipelines send full archival documents |

The Responses client never sends `temperature`: the GPT-5.6 and GPT-6 reasoning
models do not take one. Use `reasoning_effort` and `text_verbosity`. `service_tier`
is sent only when set — `"flex"` runs at roughly batch price with slower,
occasionally refused completions (`AI_summary/02 --service-tier flex`). Only the
final answer is returned: a `commentary` message that comes before it is left out.

The system prompt goes in a `developer` message whose text part carries the
request's only `prompt_cache_breakpoint`, with `prompt_cache_options.mode =
"explicit"`. OpenAI's implicit caching puts the breakpoint at the end of the
request, so every article would be written to the cache at 1.25× the input
price and never read back.

#### Prompt caching by provider

Every client caches the shared system prompt and only that; the item after it is
read once. What each one sends:

| Route | Breakpoint | Routing key | Hits reported in |
|---|---|---|---|
| OpenAI | `prompt_cache_breakpoint` on the developer message, `mode: "explicit"` | `prompt_cache_key` | `input_tokens_details.cached_tokens` / `.cache_write_tokens` |
| Anthropic | `cache_control` on the system block (5-minute TTL) | — | `cache_read_input_tokens` / `cache_creation_input_tokens` |
| Mistral | automatic prefix | `prompt_cache_key` | `prompt_tokens_details.cached_tokens` |
| Gemini | Gemini 3: implicit only; Gemini 4 refuses `cachedContents` and opts out of paid (1.25× from 2027-01-12) automatic cache writes with `cacheControl: {"mode": "OFF"}` via `http_options.extra_body` (confirm live before 2027-01-12) | — | `cached_content_token_count` |
| OpenRouter | the backend's automatic caching; OpenRouter pins later requests to the backend that served a hit | none — `require_parameters` would drop backends without the field | `prompt_tokens_details.cached_tokens` / `.cache_write_tokens` |
| Self-hosted (vLLM) | automatic prefix caching on the server | — | `prompt_tokens_details.cached_tokens` when the server reports it |

`prompt_cache_key(system_prompt)` is a digest of the system prompt, so every
request of a run shares one key and lands on the machine that already holds
those instructions. The system prompt has to stay byte-identical for any of this
to work: nothing per-item (a date, an ID, a title) belongs in it.

The Gemini text client sends the four adjustable harm categories
(`llm_registry.GEMINI_SAFETY_CATEGORIES`) at `BLOCK_NONE`, as the multimodal
scripts do. What no setting reaches is reported as a
[blocked answer](#blocked-answers).

### Temperature: don't set it

Every model's temperature is decided by its vendor and recorded once in
`MODEL_REGISTRY`. Pipelines should not pass one, because a pipeline picks a model
*tier* and cannot know which vendor's model the run will land on — and the right
value differs sharply between them:

| Model | Sent | Why |
|---|---|---|
| Gemini 3.x, Gemini 4, Gemma 4 | *nothing at all* | Google: "we strongly recommend keeping the temperature parameter at its default value of `1.0`"; below 1.0 "may lead to unexpected behavior, such as looping or degraded performance" |
| DeepSeek V4 family | `1.0` | DeepSeek's 0731 card recommends `temperature = 1.0`, with `top_p = 1.0` outside agentic scenarios |
| Qwen3.5 | `0.7` | Qwen's published non-thinking recipe; Qwen warns near-greedy decoding causes "performance degradation and endless repetitions" |
| Qwen3.8 | `1.0` | The thinking-mode recipe shipped in its `generation_config.json`; these models always run thinking-on |
| Mistral Large 3, Ministral 3 | `0.2` | The one vendor here recommending a low value — 0.05-0.20 for non-creative instruct work |
| Mistral Small 4 | `0.3` | Mistral's value for its hybrid reasoning model |
| Mistral Large 4, Mistral-hosted open models | *nothing at all* | Mistral's server default applies |
| GPT-5.6, GPT-6, GPT-6.1, GPT-6.2 | *never sent* | The reasoning models do not take one |
| Claude 5.x | *never sent* | The API rejects any value but the default with a 400, and the SDK's `messages.create` has no `temperature` parameter |

Looping is the failure that motivates this. In these pipelines it shows up as a
transcript repeating a paragraph for the rest of a 90-minute interview, or OCR
stalling on one line until `max_output_tokens` — expensive, and silent until
someone reads the output. Note that "send nothing" and "send `1.0`" are different
requests; for Gemini the key is omitted entirely.

`top_p` and `top_k` are never set anywhere in this repo, which matches Google's
advice to remove them too. When output needs to be constrained, do it with
explicit rules in the system prompt or with a structured-output schema — not with
sampling parameters.

`LLMConfig(temperature=...)` still overrides the default on every route except
OpenAI. It is an escape hatch for a one-off experiment, not something to leave in
a script; `build_llm_client()` and `gemini_utils.build_generation_config()` no
longer accept a bare `temperature=` at all.

### Gemini Parameters

With `GOOGLE_GENAI_USE_VERTEXAI=1` and `GOOGLE_CLOUD_PROJECT` set, Gemini models
in the text pipelines and `AI_ocr_extraction/02_gemini_ocr_processor.py` go
through Vertex AI, on your Google Cloud credentials. Every other Gemini script
passes its `GEMINI_API_KEY`, which always goes to the Developer API
(`gemini_utils.gemini_backend()`): Vertex AI refuses such a key, and has no
Files API, which most of those scripts upload through.

Gemini and Gemma models use `thinking_level` to control how much reasoning the
model does before answering. Thinking cannot be disabled — these models always
reason to some degree.

**Which rungs exist is per-model and changes between releases.** Google returns a
400 `INVALID_ARGUMENT` for a level a model does not have, so this is not a soft
preference. Each `ModelOption` declares `supported_thinking_levels` (empty = all
four), and `clamp_thinking_level()` snaps a request to the nearest one that
exists, rounding **up** on a tie — a level the model cannot serve becomes more
deliberation, never a silent drop to none.

That means a pipeline can go on asking for `"minimal"` to mean "as little as this
model offers" and stay correct across a vendor's ladder change. Gemini 3.7 Flash
dropping `MINIMAL` — while `gemini-flash-latest` rolled onto it the same day —
would otherwise have broken OCR, HTR, audio, video and every text tier at once.

| Model | Thinking Levels | Default | Best For |
|-------|----------------|---------|----------|
| Gemini 3.8 Flash | `"low"`, `"medium"`, `"high"` | `"low"` | Fast processing, bulk tasks (verified live 2026-10-23) |
| Gemini 4 Hydrogen | `"low"`, `"medium"`, `"high"`, `"xhigh"` | `"low"` | Fast Gemini 4 work (verified live 2026-11-14) |
| Gemini 4 Carbon | `"low"`, `"medium"`, `"high"` | `"low"` | Hardest scans and handwriting, complex analysis (verified live 2026-11-14) |
| Gemini 4 Neon | `"low"`, `"medium"`, `"high"`, `"xhigh"` | `"low"` | Between Hydrogen and Carbon (verified live 2026-12-08) |
| Gemini 3.6 Flash / Flash-Lite | `"minimal"`, `"low"`, `"medium"`, `"high"` | `"minimal"` | Cheapest bulk work |
| Gemma 4 31B | `"minimal"`, `"high"` | `"high"` | Open-weights alternative |

Earlier rows verified against the live API on 2026-08-14. Re-probe rather than infer when
adding a model: nothing in a model's name predicts which rungs it kept.

### Mistral Parameters

The reasoning models take `reasoning_effort`, each from its own declared ladder
(`supported_reasoning_efforts`): Mistral Small 4 accepts exactly `none` and
`high` (`low` and `medium` are 400s), so a request for `medium` or above is sent
as `high` and anything lower as `none`, and the run record says so. Large 4
declares `low`/`medium`/`high`, and the open-weights models Mistral hosts (GLM 5.3,
GLM 5.3 Flash, DeepSeek V4.1 Flash) `low`/`high`/`max`; these four have no `none`,
so a request for `none` or `minimal` is sent as `low`. Large 3 and Ministral 3
are sent no effort at all. Each model's `temperature` comes from `MODEL_REGISTRY`.

**Available Mistral Models**:
- **`mistral-large-4`**: Mistral Large 4 — flagship, 1M context (the `mistral` alias)
- **`mistral-large`**: Mistral Large 3 — 41B active params MoE model
- **`ministral-14b`**: Ministral 3 14B — fast, cost-effective ($0.2/M tokens)
- **`mistral-small`**: Mistral Small 4 — hybrid reasoning; accepts `reasoning_effort` `none` or `high`
- **`glm-5.3-mistral`**, **`glm-5.3-flash-mistral`**, **`deepseek-v4.1-flash-mistral`**: open weights served by Mistral, in OCR correction only

**Note**: With reasoning on, the reply is a list of thinking and text chunks
instead of a string. The adapter keeps the text chunks.

### OpenRouter Parameters

OpenRouter is a router in front of open-weights models, not a lab. One
`OPENROUTER_API_KEY` covers all of them, and because the endpoint is
OpenAI-compatible it reuses the already-installed `openai` SDK — no extra
dependency.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `reasoning_effort` | `str` | per model | Only sent to models that accept one; see below |

Every request carries `provider: {data_collection: "deny", require_parameters: true}`
— only providers that, by OpenRouter's account, do not collect user data (the
default also allows ones that "store user data non-transiently and may train on
it"), and only backends that support every parameter sent (the `json_schema`
response format above all). That rests on each provider's stated policy: set
`OPENROUTER_ZDR=1` in the environment to add OpenRouter's `zdr` flag and route
only to endpoints with a formal zero-data-retention policy, at the price of a
much shorter provider list (for DeepSeek it can leave none, and the request
fails with a 503).

**Available OpenRouter models**:
- **`qwen3.5-moe` / `qwen3.5-moe-small` / `qwen3.5-dense`**: Qwen3.5 122B-A10B, 35B-A3B and 27B, all Apache-2.0 open weights. `qwen3.5-moe` was re-pointed from 35B-A3B to 122B-A10B on 2026-07-31 so the sentiment panel's open-weights members sit at comparable active-parameter counts (10B vs DeepSeek V4 Flash's 13B; 35B-A3B activates only 3B)
  (deliberately not the Flash/Plus/Max hosted tiers, which publish no weights). Accept
  `reasoning_effort` minimal/low/medium/high/xhigh, normalised by OpenRouter.
- **`deepseek-v4-flash-0731`**: official DeepSeek V4 Flash release and the shared text default; accepts exactly `"low"`, `"high"`, or `"max"` reasoning (bulk pipelines use low; sentiment uses high).
- **`deepseek-v4-flash`**: the April preview — **archive only**. Removed from every tier on 2026-08-07, so no pipeline offers it and no `--model` accepts it; every DeepSeek Flash run goes to 0731. The `MODEL_REGISTRY` entry survives only so the slug still resolves where it turns up in an old pilot payload; the sentiment values it wrote were deleted from Omeka the same day. `test_the_deepseek_preview_is_archive_only` keeps it out of the tiers.
- **`deepseek-v4-pro`**: DeepSeek V4 Pro — quality tier, reasons at `"high"` by default; accepts `"high"` / `"xhigh"`.

Four behaviours are specific to this provider and worth knowing:

**Data collection is denied.** OpenRouter dispatches to third-party inference
backends and defaults to allowing ones that may retain or train on the payload.
These pipelines send whole archival documents, so every request carries
`provider: {"data_collection": "deny"}` — the same intent as `store=False` on
the OpenAI path. It is applied in `OPENROUTER_PROVIDER_PREFS`, not per call, so
no pipeline can forget it.

**`require_parameters` is on.** `json_schema` support varies by backend. Without
this flag a structured request can be routed to one that ignores
`response_format` and answers in prose.

**Reasoning effort is clamped, not forwarded.** `LLMConfig` is shared across
providers, so a pipeline tuned for OpenAI (NER asks for `"medium"`) reaches
these models too. An effort a model does not declare in
`supported_reasoning_efforts` is dropped in favour of the model's own default,
because with `require_parameters` on, forwarding it could leave the request
with no eligible backend.

**Structured output has a fallback.** Open models routinely return schema-valid
JSON as a plain string, sometimes inside a ``` fence or after a sentence of
preamble. `OpenRouterClient.generate_structured()` extracts the JSON document
from whatever packaging it arrives in and validates that, so a well-formed
answer is not thrown away over its wrapping.

This only works because the client parses the response itself. Delegating to the
SDK's `parse()` helper — which it did until 2026-08-16 — meant the SDK validated
`message.content` and raised a `ValidationError` first, making the fallback
unreachable in production: a fenced answer consumed a retry and, once retries
ran out, was recorded as an `analysis_error`. The unit tests did not catch it
because mocking `parse()` returns content the real SDK would never hand back.
If you add a provider that speaks the OpenAI wire format, parse the response
yourself.

### Self-hosted Parameters

An OpenAI-compatible endpoint you run yourself — vLLM on a GPU cluster, or
llama.cpp / LM Studio / TGI on anything smaller. `SelfHostedClient` subclasses
`OpenRouterClient`, because open models behave the same way wherever they are
served and the tolerant structured-output recovery above is worth strictly more
here: there is no router in front filtering for backends that honour
`response_format`.

| Variable | Required | Description |
|---|---|---|
| `SELFHOSTED_LLM_BASE_URL` | yes | e.g. `http://localhost:8000/v1`, typically an SSH tunnel to a compute node |
| `SELFHOSTED_LLM_API_KEY` | no | Matches the server's `VLLM_API_KEY` / `--api-key`; falls back to vLLM's `EMPTY` convention |

**The endpoint is not in the catalogue.** A `MODEL_REGISTRY` entry describes a
model; where it is served today is deployment state, and on a cluster it changes
with every job. So the URL is read from the environment by the adapter, exactly
as every other client reads its key, and no pipeline passes one through. A
missing URL fails at client construction — which is what lets the sentiment
pilot report the model as *skipped* on a machine with no tunnel open instead of
aborting a run, and what lets CI import everything with no endpoint at all.

**Nothing is sent about routing.** No `provider` preferences, no attribution
headers. `data_collection: "deny"` is a contract with a third party, and on this
route there is none — the text reaches a machine you control and stops there.
The guarantee is physical rather than contractual, which is stronger, and a
strict server may reject unknown body fields anyway.

**Reasoning depth travels in `chat_template_kwargs`.** That is how vLLM passes
arguments into a model's chat template: Qwen3.8 reads `reasoning_effort` there
(`low`/`medium`/`xhigh`). The same clamping applies as for OpenRouter — a level
the model does not declare degrades to its default rather than being forwarded.

Setting one up, and the reasoning-depth probe that should precede trusting one,
are documented in [`serving/README.md`](../serving/README.md).

## What the pipelines send

These are the configurations in the code, not suggestions. A pipeline picks a
tier, so each one states every provider's knob and lets the clamps map it.

| Pipeline | `reasoning_effort` | `text_verbosity` | `thinking_level` | Other |
|---|---|---|---|---|
| `AI_summary/02` | `low` | `low` | `minimal` | `service_tier` from `--service-tier` |
| `AI_NER/01` | `medium` | `medium` | `minimal` | |
| `AI_reference_indexing/02` | `medium` | default | `minimal` | |
| `AI_ocr_correction/02` (text and ALTO) | default | default | `minimal` | |
| `AI_publication_extraction/04` | `low` | default | `minimal` | `request_timeout_seconds=180` |
| `AI_summary_issue` consolidation (`magazine_extraction.py`) | `low` | `low` | `minimal` | |
| `AI_sentiment_analysis/01` | per panel member (`panel_reasoning()`) | | | `sdk_max_retries=0`; the pipeline owns retries |

`"minimal"` is safe to write for models that dropped that rung: the clamp turns it
into their shallowest (`"low"` on Gemini 3.8 Flash, every Gemini 4 model and every Pro). A request can
also be overridden for one call — `client.generate(system, user, config=LLMConfig(...))`
merges field by field over the client's own configuration.

## Adding New Models

To add a new model to the registry:

1. Add a `ModelOption` to `MODEL_REGISTRY` in `llm_registry.py`, under a pinned
   model id where the provider offers one.
2. Probe the live API for the levels it accepts and record them —
   `supported_thinking_levels` for Google models, `supported_reasoning_efforts`
   for everyone else — with a `default_*` inside that set. Nothing in a model's
   name predicts which rungs it kept; `serving/probe_reasoning.py` does this for
   OpenAI-compatible routes.
3. Record the vendor's own sampling recommendation as `default_temperature`, with
   a comment citing it, or leave it unset to send none. Don't copy a neighbouring
   entry's value.
4. Add aliases in `MODEL_ALIASES`, and the key to a tier if pipelines should offer it.
5. If a write step will stamp it into an `iwac:*Model` annotation, create its
   Omeka authority item first and add it to `AI_MODEL_ITEMS` in `iwac_config.py`.
6. Update the tables in this README.

## Troubleshooting

**Q: Why is Gemini ignoring my `thinking_budget` setting?**
A: Gemini 3 and 4 models use `thinking_level` (e.g., `"low"`, `"high"`), not the older `thinking_budget` parameter. The provider handles this automatically.

**Q: Can I disable thinking for Gemini?**
A: No. Gemini 3 and 4 models always reason to some degree. Ask for `thinking_level="minimal"`; the clamp maps it to the shallowest rung the model has.

**Q: Why isn't OpenAI using my `temperature` setting?**  
A: The Responses client never sends one — the GPT-5.6 and GPT-6 reasoning models do not take it. Use `reasoning_effort` and `text_verbosity` instead.

**Q: How do I know which settings were actually used?**  
A: The checkpoint or `.artifact.json` beside the output records them, after clamping (`run_context.model_context`). For a live view, `configure_logging(logging.DEBUG)` (`common.log_redaction`) at the top of `main()` logs each request's parameters and every substitution a clamp makes.

**Q: What model keys can I use with `--model`?**  
A: Use registry keys like `gpt-6-luna`, `gpt-6.2-sol`, `gpt-6.1-terra`, `gemini-3.8-flash`, `gemini-4-hydrogen`, `gemini-4-neon`, `gemini-4-carbon`, `mistral-large-4`, `ministral-14b`, within the tier the pipeline offers (`--help` lists it). Common aliases like `openai`, `luna`, `terra`, `sol`, `astra`, `gemini`, `hydrogen`, `neon`, `carbon`, `mistral` also work, as do the retired `gpt-5-mini` / `gpt-5.1` keys.

**Q: How do I restrict which models a pipeline can use?**  
A: Pass a tier as `allowed_keys`, so retiring a model stays a one-line change in `llm_registry`:
```python
model_option = get_model_option(args.model, allowed_keys=TEXT_ECONOMY_MODELS)
```

## Publication workflow

See the [pipeline contract](../docs/PIPELINE_CONTRACTS.md) for inputs, outputs,
resume identity, incomplete-output handling and Omeka write semantics, and the
[publication guide](../docs/PUBLICATION.md) for legacy-artifact migration and
release validation.
