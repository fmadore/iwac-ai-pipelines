# CLAUDE.md

AI document-processing pipelines for the Islam West Africa Collection (IWAC), a
digital collection in Omeka S. Each pipeline automates one task —
OCR extraction and correction, summarisation, NER, transcription, HTR, sentiment —
against Gemini, OpenAI, Mistral, Anthropic, or the open-weights models (Qwen, DeepSeek)
reached through OpenRouter or served from your own GPU (`serving/`).

## Setup

Always use the project venv at `.venv/`. If it is not activated, invoke it directly:
`.venv\Scripts\python` on Windows, `.venv/bin/python` elsewhere.

```bash
pip install -e ".[dev]"   # pytest + ruff
pytest tests/
ruff check .
```

Omeka credentials (`OMEKA_BASE_URL`, `OMEKA_KEY_IDENTITY`,
`OMEKA_KEY_CREDENTIAL`) are Windows user environment variables on the curator's
machine, not `.env` entries; `.env` is a fallback and never overrides them. An
app started before they were set does not pass them on: load them from the user
scope for the one command (`[Environment]::GetEnvironmentVariable(name, 'User')`
in PowerShell), without printing them, rather than reporting them missing.

The test suite is green on Windows and Linux; a red test is a real signal.

## Layout

Pipelines are `AI_<name>/` directories of numbered scripts run in sequence —
typically `01` downloads from Omeka, `02` calls the AI, `03` writes back. Most
accept CLI flags and fall back to interactive prompts.

Which architecture rules apply depends on the pipeline's category:

- **Text-only** — `AI_summary`, `AI_NER`, `AI_ocr_correction`,
  `AI_reference_indexing`, `AI_sentiment_analysis`, `NotebookLM`
- **Multimodal** — `AI_audio_summary`, `AI_htr_extraction`, `AI_ocr_extraction`, `AI_ocr_multiview`,
  `AI_publication_extraction`, `AI_video_summary`, `AI_summary_issue`,
  `AI_youtube_transcription`
- **Agent-assisted curation** — `AI_authority_curation`

Every pipeline is a numbered run of Python scripts. The two Claude Code agents
that once drove reference indexing and magazine indexing were replaced by
`AI_reference_indexing/02_enrich_references.py` and the Gemini/Mistral magazine
scripts on 2026-09-02, so that a reader of the paper can reproduce every step
from the code alone. The one exception since 2026-10-17 is authority curation:
`.claude/skills/iwac-authority-curation` and its Haiku reviewer
(`.claude/agents/iwac-authority-reviewer.md`) draft descriptions, propose person
roles and judge duplicate pairs. It is not one of the paper's pipelines. The
agent's judgments stay in the run's verdict files, and every Omeka read and
write is a numbered script in `AI_authority_curation/` behind the write guard.
Do not add other agents or skills to the repo.

`serving/` is not a pipeline: it is the Slurm/vLLM setup for running an
open-weights model on your own GPU and the probe that checks a route's reasoning
levels are real before anything is judged on its output.

Shared code in `common/`. `common/README.md` covers the client, provider, rate
limiter, retry, checkpoint, ffmpeg, page-processor, text-updater and write-guard
modules in depth; the rest are only described here:

| module | purpose |
|---|---|
| `iwac_config.py` | IWAC-instance constants: property IDs, authority item sets, `AI_MODEL_ITEMS`; `require_property_ids()` for a script about to write |
| `gemini_utils.py` | Gemini plumbing for multimodal scripts: the client and its choice between a Developer API key and Vertex AI, generation config, Files API upload, text extraction that skips `thought` parts, `finish_reason_name()`, the shared `TRUNCATION_MARKER` |
| `claude_page_processor.py` | The same page loop with Claude reading each page (`build_claude_client()`, `ClaudePageProcessor`): PDF `document` block, effort instead of a thinking level, a refused page recorded as failed rather than re-run on another model |
| `gemini_page_processor.py` | The page-by-page Gemini PDF loop shared by OCR and HTR: inline→Files-API fallback, retry policy, `finish_reason` handling, page markers, batch driver that skips finished PDFs; a page read by another model (`PageFallback`) keeps its document in `partial/` |
| `omeka_text_updater.py` | The `03` write step shared by summary/OCR/correction/transcription: change detection, `@annotation` attachment, `@language`-tagged values, several values per item in one PATCH, `--dry-run`, confirmation gate; `model_key_from_generators()` names the model from transcript headers |
| `omeka_link_updater.py` | The same idempotent write for *resource-link* properties (`dcterms:subject`, `dcterms:spatial`): dedup against existing links, `iwac:nerModel` annotation on every link added, whole-item PATCH, `dry_run`, pre-write snapshot; `provenance_model_key()` follows a `*_reconciled.csv` back to the checkpoint that names its model |
| `write_guard.py` | The gate in front of every bulk write: `--dry-run`, `--yes`, `--backup-dir`, `--no-backup`, pre-write payload dump, one confirmation panel (the text updater's `confirm_write` delegates to it) |
| `link_update_cli.py` | The whole link write step shared by `AI_NER/03` and `AI_reference_indexing/05`: provenance model from the checkpoint, batch pre-fetch, annotated links, gate and dump; asks for `--input` once `AI_NER/02b` has checked the newest file |
| `reconciliation_cli.py` | The whole reconciliation run shared by `AI_NER/02` and `AI_reference_indexing/03` |
| `checkpoint.py` | Atomic JSON checkpoints for resumable runs: a stored fingerprint of model, prompt and input decides resume vs. regenerate; `read_checkpoint_context()` is how a write step learns which model made the file it uploads |
| `artifacts.py` | The `.artifact.json` sidecar beside each output file: invalidated before generation, committed last with source and output hashes; `validated_model()` refuses mixed or tampered output before a write step builds a single PATCH |
| `run_context.py` | `model_context()`: the model and configuration a run *sends*, after the same clamping the client applies — what checkpoints and sidecars record |
| `outcomes.py` | `batch_exit_code()`: failed, missing, empty or incomplete requested items make a batch exit non-zero; `pool_until_quota()`: a thread pool that yields each job's result or error but stops — pending jobs cancelled, the error re-raised — on `QuotaExhaustedError` or Ctrl-C |
| `instrument.py` | The model/reasoning/prompt identity that offline sentiment annotation, shard merging and cache import compare |
| `log_redaction.py` | `configure_logging()`, called at the top of every entry point's `main()` and never at import: root logger, `httpx` held at WARNING, and credential redaction, which masks Omeka and provider keys in anything urllib3 or an SDK logs — Omeka only accepts credentials as query parameters and `requests` echoes the URL in its error messages |
| `console_utils.py` | `standard_progress()`, `key_value_table()`, `count_table()`, `stop_panel()` — one definition of the rich furniture every pipeline prints |
| `downloader.py` | `stream_download()` — streaming download via a `.part` temp file, used by the PDF and media downloaders |
| `prompt_loader.py` | Discovery and interactive selection for pipelines holding several `prompts/*.md` |
| `mistral_ocr.py` | Mistral Document AI: the pinned OCR model id, tables put back where the page only names them, Markdown→plain-text normalisation, block classification (body / apparatus / furniture) and the >50 MB split. Shared by `AI_ocr_extraction/02` and `AI_publication_extraction/02` |
| `pdf_downloader.py` | Shared Omeka PDF download step (`AI_ocr_extraction/01`, `AI_summary_issue/01`) |
| `pdf_utils.py` | `PdfPageSource` (parse once, serve many pages) and page counts |
| `reconciliation.py` | Fuzzy matching of extracted entities against authority records |

## Architecture rules

**All Omeka S access goes through `common/omeka_client.py`.** Never use raw
`requests` with Omeka credentials in a pipeline script, and never page through
`/api/items` by hand: `get_items()` / `iter_items()` take any search filter
(`resource_class_id`, `resource_template_id`, `modified_after`, `property[0][…]`),
`count_items()` reads the total from the header, `list_page()` serves samplers
and `get_items_by_ids()` batch-fetches. Do not modify `omeka_client.py` without
asking — every pipeline depends on it.

**Text-only pipelines route every LLM call through `common/llm_provider.py`.**
Never instantiate `openai.OpenAI()`, `google.genai.Client()`,
`mistralai.Mistral()`, or `anthropic.Anthropic()` in a text script. SDK adapters live in that module; the
dependency-free model catalogue and config defaults live in
`common/llm_registry.py`. Add models there first so every pipeline picks them up.

**Pipelines pick a model *tier*, not a list of keys.** `TEXT_ECONOMY_MODELS`,
`TEXT_EXTENDED_MODELS`, `TEXT_FULL_MODELS`, `TEXT_OPEN_MODELS` and
`DOCUMENT_MODELS` live in `llm_registry`; a pipeline's `ALLOWED_MODELS`
should be one of them. Retiring a model is then a one-line change instead of a
grep across five pipelines.

**The shared text default is `DEFAULT_TEXT_MODEL_KEY`.** It currently points to
the pinned `deepseek-v4-flash-0731` release. Text-only entry points use it when
`--model` is omitted; multimodal extraction stages do not pretend a text-only
model can consume their source media. `AI_summary` and publication citation
extraction pin `gpt-6-luna`. The historical throughput comparison was measured
with GPT-5.6 Luna (2.7 h versus DeepSeek 0731 at 31.5 h); GPT-6 Luna has not
yet been benchmarked here. A pipeline overriding the shared default must say why, in the module that
does it.

**Never set `temperature` in a pipeline.** It belongs to the vendor and lives once
in `MODEL_REGISTRY`: nothing at all for Gemini 3 / Gemma and Claude, `1.0` for DeepSeek V4 and Qwen3.8,
`0.7` for Qwen3.5, and the model-specific Mistral default. A pipeline picks a *tier*, so it cannot know
whose model the run will land on, and the values are not interchangeable — Google
and Alibaba both document a lowered temperature as a cause of looping, which here
means a transcript repeating a paragraph through a 90-minute interview or OCR
stalling on one line. `top_p` / `top_k` are never set either. Constrain output with
system-prompt rules and `generate_structured()` instead.

**`thinking_level` is a request for a depth, not for a rung.** Which of
`minimal`/`low`/`medium`/`high` a Google model accepts is per model and changes
between releases; the rest are a 400, not a soft preference. Declare the real set
in `MODEL_REGISTRY` as `supported_thinking_levels` (verified against the live API,
never inferred from the name) and let `clamp_thinking_level()` snap the request to
the nearest, rounding up on a tie. Gemini 3.7 Flash dropped `MINIMAL` and
`gemini-flash-latest` rolled onto it the same day, so every pipeline here — OCR,
HTR, audio, video, and all four text tiers — started failing on a level they had
all hardcoded. Keep asking for `minimal` to mean "as little as this model offers";
never branch on a model name to pick the rung.

**Prefer a pinned model id wherever a run's model gets written down.** The tiers
and `DOCUMENT_MODELS` offer `gemini-3.8-flash`, not the rolling
`gemini-flash`, because whatever a tier picks is what step 03 stamps into an
`iwac:*Model` annotation — and a rolling alias reports its own version as the
string "Gemini Flash Latest". `TEXT_FULL_MODELS` is pinned as well, although OCR
correction writes no annotation of its own.

**A pinned id is a request, not a guarantee.** Google retired
`gemini-3.7-flash` by answering it with Gemini 3.8 Flash: no error, only
`response.model_version` to tell, while every write step went on stamping 3.7.
`llm_registry.check_served_model()` compares the two on every Gemini response —
`build_gemini_client()` wraps `generate_content` with it and the text adapter
calls it — and on every Mistral OCR and Voxtral one. It raises
`ServedModelMismatchError`, a `QuotaExhaustedError`, so the run stops and keeps
what it saved. Never catch it to carry on. When a vendor announces such a
re-route (Gemini 4 Argon → Carbon on 2026-12-15), drop the key and alias its
names to the model that will answer, so a saved command still runs and records
the truth; move its authority item to `RETIRED_AI_MODEL_ITEM_IDS`.

**The system prompt is the cache prefix; keep it byte-identical.** Every
client caches the shared system prompt and nothing after it: OpenAI through an
explicit breakpoint plus `prompt_cache_key`, Anthropic through `cache_control`
on the system block, Mistral through `prompt_cache_key`, Gemini 3 and OpenRouter
backends implicitly. Gemini 4 opts out of automatic cache writes
(`cacheControl: {"mode": "OFF"}` via `http_options.extra_body`), because Google
bills automatic cache writes at 1.25× from 2027-01-12 without a per-block
breakpoint, which would surcharge every unique page or document. All of it
hinges on every request of a run sending the same bytes in the system prompt, so
per-item data (a title, a date, an ID) goes in the user prompt, never the system
prompt. OpenRouter gets no `prompt_cache_key`: `require_parameters` would route
only to backends that accept it.

**OpenRouter models carry a routing policy, not just a key.** Every request is
pinned to `data_collection: "deny"` and `require_parameters` via
`OPENROUTER_PROVIDER_PREFS` — the first because these pipelines send whole
archival documents to third-party backends, the second because `json_schema`
support varies by backend. Add models in `common/llm_registry.py`, never by
letting a pipeline pass an arbitrary `vendor/model` slug through.

**A self-hosted endpoint is deployment state, not catalogue state.** `PROVIDER_SELFHOSTED`
covers any OpenAI-compatible server you run yourself; `SelfHostedClient` resolves
`SELFHOSTED_LLM_BASE_URL` from the environment in `__init__`, exactly as every
other adapter resolves its key, and raises when it is unset. Never add a base-URL
field to `ModelOption` or `LLMConfig` and never let a pipeline pass one through —
the registry entry says *which model*, the environment says *where it is today*,
and on a cluster that answer changes with every job. The same rule is what keeps
this public repo free of private hostnames. Failing loudly at construction is
deliberate: `AI_sentiment_analysis/02` turns that into a *skipped* model rather
than a dead run, and CI imports the catalogue with no endpoint at all. Setup lives
in `serving/`. Note that the same weights reached two ways are two registry keys
(`qwen3.8-27b-selfhosted` / `qwen3.8-27b-openrouter`), as `gemma-4` /
`gemma-4-openrouter` already are: the route is half of what a provenance record
claims.

**Multimodal pipelines are the exception** and call provider SDKs directly, because
they need capabilities the shared provider does not expose. They must still use
`common/gemini_utils.build_gemini_client()` (or, on the OCR/HTR Claude path,
`common/claude_page_processor.build_claude_client()`) so transport calls have a finite
deadline, plus `common/rate_limiter.py`: call `wait()` before each request, and translate provider
errors with `is_quota_exhausted()` so daily-quota exhaustion raises
`QuotaExhaustedError` (save partial results, stop) instead of being retried like a
transient 429. The text adapters raise it themselves. Give `build_gemini_client()`
the key: that pins the Developer API, where `GOOGLE_GENAI_USE_VERTEXAI` alone
would send the key to Vertex AI.

**A dedicated ASR model is not a small chat model, and its guardrails are yours.**
`gemini-transcribe-1` (`AI_audio_summary/02c`, replacing `gemini-3.5-transcribe`)
is reached through the Interactions API — `client.interactions.create(..., api_version="v1beta")`,
not `generate_content()` — and three of its properties are only discoverable by
asking it. It rejects a system instruction outright (`400 Developer instruction
is not enabled for this model`), so no `prompts/` mode applies to it and none
should be offered. Thinking is not supported, so send no `thinking_level` at
all. And it **accepts any BCP-47 code in `language_codes` without validating
it** — `mos-BF` was accepted and answered normally — so asserting a language
the model cannot hear returns a fluent transcript rather than an error. The
supported-locale list (86 locales) is therefore checked client-side in `02c`,
and that check is load-bearing: the output of a wrong one goes into
`bibo:content` as collection full text and nothing downstream can distinguish
it from a real transcript. Verify such a claim against the live API before
writing it down, as `serving/`'s reasoning-level probe does.

## Omeka gotchas

For anything about the collection itself — resource classes, templates, property
semantics, the Hugging Face export and how Omeka fields map onto it — invoke the
`iwac-data` skill rather than inferring from the pipelines. It is the source of
truth for that, and it is where collection knowledge should be added. (Personal skill,
so it may be absent in a fresh clone; the rules below stand on their own.)

The rest of this section is destructive if got wrong, and none of it is apparent
from the code.

**PATCH the whole item, always.** Omeka treats RDF properties as one block: any
property missing from the payload is deleted. `isPartial=1` does not protect them.
Fetch with `get_item()`, mutate, send the full object back. Never trim fields to
reduce payload size — a timeout is the better problem to have.

**A write script must parse `argv`.** On 2026-08-02 `AI_NER/03_Omeka_update.py` had
no argument parser, so `--help` was not recognised as a request for help: the script
ran its real update and PATCHed 630 live items before it was killed. A script that
ignores arguments treats a typo as consent. Every entry point that PATCHes or POSTs
now goes through `common/write_guard.py` — argument parsing, `--dry-run`, a pre-write
payload dump, and a confirmation gate — and `tests/test_write_guard.py` fails if a new
write script skips it. Never run one of these scripts to "see what it does".

**A `None` property ID loses the value.** `get_property_id()` answers `None` for
an unknown term and for a failed request alike, and Omeka drops a value sent with
a null property while answering 200. Resolve IDs with
`iwac_config.require_property_ids()` before the confirmation, never inline in a
payload.

**`upsert_property_value()` drops `@annotation` and ignores `@language`.** It rebuilds
the value object from five keys when appending to a property that has no literal yet,
so value annotations (`iwac:summaryModel`, `iwac:ocrModel` — which AI model produced
the content) are silently lost; and it matches the *first* literal on a property
whatever its language, so calling it once per language makes the second write clobber
the first. `common/omeka_text_updater.apply_text_value()` handles both and is what the
`03` steps use — it no longer delegates to `upsert_property_value()` for exactly this
reason. Call `upsert_property_value()` directly only for a single untagged literal
whose annotation you re-attach yourself. Before any bulk write, dump the pre-write
payloads to JSON; that backup is the only route back.

**AI summaries go in `bibo:shortDescription`**, exported to Hugging Face as
`descriptionAI`. Not `dcterms:abstract`, which holds publisher abstracts on issues
and scholarly references. When unsure which property a pipeline should target, count
live field population per resource class through the API rather than trusting a
docstring.

**Since 2026-08-06 that property carries TWO literals**, tagged `@language` `fr` and
`en`, both annotated with the one model that produced them. The ~12,300 summaries
written before then carry no language tag at all, so the French `PropertyTarget` sets
`adopt_untagged=True` to claim and tag the existing literal instead of appending a
second French value beside it — never set that flag on more than one target of the
same property. The HF export carries them as `descriptionAI` and `descriptionAI_en`,
one value per language — so two literals of the *same* language on one item are a
bug this pipeline must not create: the export keeps one and drops the other.

**Every resource link a pipeline adds carries an `iwac:nerModel` annotation.**
`dcterms:subject` and `dcterms:spatial` links are indistinguishable from
hand-catalogued ones once written, so `omeka_link_updater` stamps each *added*
link with the model that proposed it (property 314, verified live 2026-09-02)
and leaves links already on the item untouched. The write steps recover the
model from the checkpoint the AI step left beside its CSV, and ask when that
key has no authority item — a registry key is not enough, because the route is
half of what the provenance claims (`gemma-4` vs `gemma-4-openrouter`).

**An AI-written authority description carries `iwac:descriptionModel`** (IWAC
vocabulary v1.5) on both its `fr` and `en` literals, pointing at the model
that drafted it. `AI_authority_curation/03_apply.py` writes it only where a
record has no description yet, and leaves it off any text the curator edited.

Instance-specific constants — property IDs, authority item sets, the `AI_MODEL_ITEMS`
model-provenance registry — belong in `common/iwac_config.py`, not inline in scripts.
Adding a model there means creating its Omeka authority item first (class 244,
template 3, item set 267, `dcterms:type` → "Notice d'autorité").

## Conventions

Prompts live beside their pipeline as `.md` files, loaded at runtime. Structured
extraction uses `generate_structured()` with a Pydantic schema rather than parsing
JSON by hand. Terminal output uses `rich`, via `common/console_utils.py` for
progress bars and the standard tables. Beyond that, match the surrounding code.

Scripts put the repo root on `sys.path` with one canonical line —
`sys.path.insert(0, str(Path(__file__).resolve().parent.parent))`. `insert`, not
`append`: with `append`, a same-named module earlier on the path shadows `common`. Logging
is set up by `configure_logging()` in `main()`, never by `logging.basicConfig`
or at import.
Text pipelines do not call `load_dotenv()` themselves — `llm_provider` loads it
on import and `OmekaClient.from_env()` again; multimodal scripts that read a
key before building any client still do. `main()` returns an exit code and the
`__main__` guard is `sys.exit(main())`; `tests/test_entry_points.py` fails on a
script that breaks this, the `sys.path` line or the sampling rule. A
library module never touches `sys.stdout` on import.

Incident history belongs in `CHANGELOG.md`, not beside the constant it
explains: the code states the rule, the changelog tells the story.
Record-level curation decisions — merges, splits, links removed, refusals,
acts left to the curator — go in `AI_authority_curation/decisions.csv`
(`decision_log.py`), which the curation scripts read before proposing or
writing. Work left
unfinished goes in `docs/PENDING.md` with what closes it; read it before adding
or promoting a model, and remove an entry once it is done.

Written output is calibrated to the task: a changelog entry, a README section or a
docstring covers the substance and stops. No filler sections, no redundant summary
of what was just said, no boilerplate — the prose in this file is the target register.

Delegate to a subagent only for a genuinely independent, wide investigation across
many pipelines. Not for work finishable in a handful of tool calls, and never to
verify or double-check a change — the test suite and `--dry-run` do that.
