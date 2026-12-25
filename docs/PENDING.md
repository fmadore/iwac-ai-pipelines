# Pending work

What is known to be unfinished, and what closes each item. Remove an entry when
it is done and record what happened in [CHANGELOG.md](../CHANGELOG.md); add one
whenever a change stops short of where it should end.

Last reviewed 2026-12-25.

## Models from Kalamu: compare, then promote

GPT-6.1 Terra, Mistral Large 4, GLM 5.3, GLM 5.3 Flash and DeepSeek V4.1 Flash
(all three on Mistral), and Claude Opus 5.5 and Fable 5.2 are registered,
called live (2026-11-14) and have authority items, but sit only in
`TEXT_FULL_MODELS`. Gemini 4 Hydrogen and Carbon also sit in
`DOCUMENT_MODELS` and the audio, video and issue-extraction menus. GPT-6 Sol
is superseded by 6.1 Sol and needs no item; GPT-6.1 Sol and GPT-6 Astra left
the tier for GPT-6.2 on 2026-12-05 but keep theirs. Gemini 4 Argon was
dropped on 2026-12-05. Closes when each has been
compared on real material and placed
([issue #20](https://github.com/fmadore/iwac-ai-pipelines/issues/20)):

- **Hydrogen against 3.8 Flash** for OCR and HTR, handwriting included, and
  for refusals: its model card reports more unjustified refusals than 3.8 Flash
  on multimodal prompts. The prices meet on 2027-01-01. Hydrogen and Carbon
  replaced Pro on 2026-11-17 without a side-by-side run; compare Carbon with
  3.1 Pro on a sample of hard pages before a bulk OCR or HTR run on it.
- **Voxtral Small Transcribe 3** is `02b`'s default and in preview; compare it
  with Gemini Transcribe 1 on the Hausa and French recordings before a bulk
  run, or compare Voxtral 3.1 instead: it entered public preview on 2026-12-21
  at the same price. Two things to see on the first files: `02b` stops when an
  answer names another model than the one asked for, which no Voxtral 3 answer
  has gone through yet; and Mistral gives no length limit for Small 3 (60
  minutes for Mini 3), so check that a recording over an hour is transcribed to
  its end.

## GPT-6.2: probe, then authority items

Registered 2026-12-05 in `TEXT_FULL_MODELS` only. Their ids, ladders and
prices come from launch coverage of the vendor's pages; nothing has called
them from this repo. (Gemini 4 Neon was probed and given item 242451 on
2026-12-08; only its latency against the 900 s deadline on long requests is
unmeasured.) Closes when:

1. **Probe each live.** GPT-6.2 Sol and Astra with one request per effort
   level, `none` included to confirm the 400. Correct the registry where the
   answer differs.
2. **Probe the other models that have no `none`**
   ([issue #30](https://github.com/fmadore/iwac-ai-pipelines/issues/30)):
   GPT-6.1 Sol, and on Mistral Large 4, GLM 5.3, GLM 5.3 Flash and DeepSeek
   V4.1 Flash. Since 2026-12-25 a request for `none` or `minimal` is sent as
   `low`, the lowest level the registry declares for each; no live call has
   confirmed it.
3. **Create their authority items** (class 244, template 3, item set 267) and
   add them to `AI_MODEL_ITEMS`, if either joins a stamping tier.
4. **Argon's item 217962** is in `RETIRED_AI_MODEL_ITEM_IDS`. Decide whether
   the Omeka record should say so (Google answers the id with Carbon from
   2026-12-15).

GPT-6.2 has no `flex` tier, nor will later OpenAI models:
`AI_summary/02 --service-tier flex` works only while it pins an earlier model.

## Mistral OCR tables: confirm live, then find the texts that lost one

OCR 4 returns a table beside the page and leaves only its name in the text, as
`tbl-0.html`. Until 2026-12-25 both OCR readers kept that name and dropped the
table. The fix follows Mistral's documentation; no live page has gone through
it. Closes when:

1. **One page with a table** has been read and its rows are in the `.txt`.
2. **Uploaded texts have been searched.** No public text names such a file, but
   private ones can only be seen with the API key. This counts them, and reads
   only:

   ```bash
   python -c "from common.omeka_client import OmekaClient; print(OmekaClient.from_env().count_items(**{'property[0][property]': 91, 'property[0][type]': 'in', 'property[0][text]': 'tbl-'}))"
   ```
3. **The documents concerned have been read again.** For newspapers, those whose
   `AI_ocr_extraction/OCR_Results/*.txt` contain `tbl-`; the script redoes them
   by itself, because its text rules have a new version. For publications,
   those whose `OCR_Results/<id>.json` has a `sidecar_version` below 3 and a
   page with a non-empty `tables`: `02_mistral_blocks_processor.py --item-id
   <id> --force`.

## OCR texts that Mistral partly read

From 2026-12-11 to 2026-12-25, `AI_ocr_extraction/02_gemini_ocr_processor.py
--recitation-fallback mistral` left no trace of the pages Mistral read. Such a
document counts as complete and as Gemini's, so a re-run skips it and step 03
names the wrong model. Only `AI_ocr_extraction/log/ocr_gemini_pdf.log` tells:
each of those pages is a line with `RECITATION recovered via`, and the next
`PDF <name>:` line after it names the document. Closes when the log has no such
line, or when each of those documents has been read again by one model
(`--force`) and uploaded again if it already was.

## Mistral Small answers that contradict themselves

Of the 412 articles Mistral Small marked *Non abordé*, 158 also carry a
subjectivité, and 13 of those a polarité, which the prompt rules out. No other
panel member did this. Since 2026-12-25 the schema rejects such an answer and
the model is asked again; the published ones are unchanged. Closes when this
finds none in the updated dataset (it needs `pandas`, `pyarrow` and
`huggingface_hub`):

```python
import pandas as pd
articles = pd.read_parquet("hf://datasets/fmadore/islam-west-africa-collection/articles/train-00000-of-00001.parquet")
p = "mistral_small_2603_"
absent = articles[articles[p + "centralite_islam_musulmans"] == "Non abordé"]
wrong = absent[(absent[p + "subjectivite_score"] != "") | (absent[p + "polarite"] != "Non applicable")]
wrong["o:id"].to_csv("ids.txt", index=False, header=False)
print(len(wrong), "of", len(absent))
```

The first command asks the model again, keeps its answers in the cache and
counts the records that would change; the second writes those same answers:

```bash
python AI_sentiment_analysis/01_sentiment_analysis.py --item-ids @ids.txt --models mistral_small_2603 --force-reanalyze --dry-run
python AI_sentiment_analysis/01_sentiment_analysis.py --item-ids @ids.txt --models mistral_small_2603 --rewrite
```

## Cache routing keys: confirm on a live run

Since 2026-12-05 OpenAI and Mistral requests carry `prompt_cache_key`.
Closes when a short NER or summary run on each shows cached input in
`usage.summary()`, and the figure is noted in the changelog entry. If Mistral's
hit rate is still nil, its caching may apply to the Conversations API only;
drop the key from `MistralClient` then.

## Annotations that name Gemini 3.7 Flash but were written by 3.8

Google answers `gemini-3.7-flash` with Gemini 3.8 Flash; found 2026-10-23,
start date unknown. No local output stamped with 3.7 was made after 3.8 shipped
(2026-09-02) except an OCR run that was never uploaded, but outputs made on
another machine or since deleted cannot be ruled out, and Omeka does not index
value annotations, so the affected items cannot be queried. Closes when Google's
deprecation date is known and every `iwac:*Model` → 111774 written after it has
been listed (from the HF mirror's provenance columns or a full scan) and
repointed to 195175 with the curator's approval.

## Claude Haiku 5.5 in the sentiment panel

In `PANEL` since 2026-10-22, promoted without a pilot. Its properties are in
IWAC vocabulary v1.6 (uploaded) and it annotated 16,617 of 16,618 eligible
articles on 2026-10-23. Left:

1. **Cost.** Read the 2026-10-23 spend from the Anthropic console and put the
   full-pass figure, thinking tokens included, in `PANEL_RECORD.md`'s cost
   table.
2. **Measure what the pilot would have.** `02_pilot_new_panel.py --repeats 3
   --sample-size 50` and `03_pilot_report.py` for its agreement and
   self-consistency, before a write-up leans on it.
3. **Bring the other five up to date.** The article class grew from 12,349 to
   16,715 items since their August passes, so about 4,300 articles carry
   Haiku's reading alone. Run each member with `--models` over class 36; the
   already-annotated guard skips what they have.

## Authority curation: before and after the first live pass

1. **Review the organisations pilot.** Twelve descriptions were drafted on
   2026-10-17 (`AI_authority_curation/output/organisations_20261017T182725`)
   and 35 pairs judged (`…181850`, one merge ready: AMOCI into AMSCI). Approve
   or edit them, then run more organisations before persons.
2. **Sort "Notices d'autorités à traiter".** Stubs in set 12826 (2,855 as of
   2026-11-20, fewer after subsequent NER rounds), most
   linked first, in runs of about 60 (`--kind unsorted --limit 60`, repeated).
   Decide what happens to the stubs no document links to
   (`unlinked_stubs.csv`): file them or delete them. The 7 already in set 266
   only need to leave the set: they are `ready` rows of the first run's
   `plan_sort.csv`. Two stubs can duplicate each other; the second is caught
   as a duplicate once the first has been filed.
3. **Wikidata for the rest.** After the organisations pilot, run
   `--task wikidata` over organisations (203 without a Wikidata item),
   subjects (156), events (131), places (189), then persons, where name-only
   matches are riskiest.
4. **Scholarly authors.** The 546 people named in references' author and
   editor lists need descriptions from professional sources, and ORCID and
   IdRef identifiers. That means the `wikicite` resolvers and an identifier
   write step, neither of which exists here yet. See the skill's last section.

## Dates

- **2026-10-23** (passed) — GPT-5 and GPT-5.1 snapshots shut down. Their keys
  resolve to `gpt-6-luna` / `gpt-6-sol`. Checked 2026-11-18: no script, prompt
  or README in the repository names them in a command; `LEGACY_CLI_MODEL_KEYS`
  is still accepted by `--model` in NER, summaries and both OCR-correction
  scripts. Drop it once no saved command outside the repository uses them.
- **2027-01-01** — Gemini 3.8 Flash goes from $0.75/$3.75 to $1.50/$7.50 per
  1M tokens. Re-estimate the cost of any bulk run that would cross that date,
  and update the registry description.

## Measurements owed

- **GPT-6 Luna throughput.** `AI_summary` pins it, but the published
  comparison (2.7 h versus DeepSeek 0731 at 31.5 h) was measured on GPT-5.6
  Luna. Re-run it and update `AI_summary/README.md` and `CLAUDE.md`.
- **Qwen3.8 polarité cross-check.** Only 1.9% of its 12,098 answers are
  negative. Compare them with the other five members on the same articles before
  a write-up leans on Qwen for that dimension
  (`AI_sentiment_analysis/PANEL_RECORD.md`).
- **Gemma 4 31B corpus cost.** The ~$8–12 figure is projected from three calls.
  Measure the 2026-08-14/15 pass against the OpenRouter credits endpoint and
  replace the row in `PANEL_RECORD.md`.
- **DeepSeek V4 Pro reasoning levels.** The registry accepts five
  (`minimal` … `xhigh`); `common/README.md` says it accepts only `high` and
  `xhigh`. Probe the OpenRouter route with `serving/probe_reasoning.py` and
  correct whichever is wrong.
- **Mistral OCR confidence threshold.** `LOW_CONFIDENCE_PAGE_AVERAGE` (0.90)
  in `AI_publication_extraction/02` was set from two clean synthetic pages
  (0.96 and 0.98). Calibrate it on the first scanned documents of the backlog:
  read the lowest-scoring pages, set the value, and re-flag the sidecars from
  their stored scores. Also confirm on the bill whether block confidence costs
  more than plain OCR. The test calls were billed one page each.

## Code changes that need a decision

- **Credentials sent to any URL.** `OmekaClient.get_resource(url)` adds the
  Omeka key pair to whatever URL it is given. It should refuse a host other
  than `OMEKA_BASE_URL`'s. `CLAUDE.md` asks for approval before touching
  `omeka_client.py`.
- **Gemini structured output.** google-genai now documents
  `response_json_schema` (full JSON Schema) beside `response_schema`, which is
  converted to Google's OpenAPI subset. Switching is only worth it once Gemma 4
  on the Gemini route has been checked against it.
- **Message Batches for bulk passes.** Anthropic, OpenAI and Mistral bill
  batch requests at half price. The Haiku sentiment pass (16,617 articles) and
  bulk NER would qualify; the cost is a submit/poll/collect step in place of
  the thread pool, and checkpoints keyed by request ID.
- **Upload ledger for the other write steps.** `AI_summary/03` no longer
  overwrites a summary a curator corrected in Omeka (`UploadLedger` in
  `common/omeka_text_updater.py`). The OCR, OCR-correction, publication, audio
  and YouTube `03` steps write `bibo:content` without it, so rerunning one over
  an old output folder still replaces hand-corrected full text. Adopt the same
  `check` / `on_result` pair in each; the decision is whether full text that
  predates the ledger should be held back by default, as summaries are.
- **Mistral Large 3 and Ministral 14B authority items.** Both left the
  summary, NER and reference-indexing menus on 2026-10-06 because nothing in
  Omeka names them. Create the items and add them to `AI_MODEL_ITEMS` if either
  should return; the guard test then allows it.
- **Voxtral Mini 2602 provenance.** The two Voxtral 3 models have authority
  items (217972, 217973); `voxtral-mini-2602` has none, so its transcripts can
  only be uploaded with `--no-model-annotation`. Create one if it is still used.

## Before the paper's release

- **Cite the article.** Once it has a DOI, add `preferred-citation` to
  `CITATION.cff` and replace "forthcoming" in the README.
- **Version DOI.** 1.4.0 was tagged on 2026-11-18 and its Zenodo version DOI is
  `10.5281/zenodo.24364145`; cite that one, not the concept DOI, for the runs
  the paper reports.

## Test coverage owed

Line coverage of `common/` is 88% (`pytest --cov=common` with `pytest-cov`).
`ffmpeg_utils.py` is the lowest at 59%: splitting and probing are tested, where
ffmpeg is installed; finding ffmpeg and converting a video are not. Closes when
those two have a test with the external call faked, as
`tests/test_gemini_page_processor.py` does for Gemini and
`tests/test_mistral_ocr.py` for the Mistral OCR request.
