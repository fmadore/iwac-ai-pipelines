# OCR Extraction

Extract text from PDF scans using Gemini, Claude, or Mistral Document AI.

## Why This Tool?

Traditional OCR tools struggle with historical documents, poor scan quality, and complex layouts like newspaper columns. AI vision models handle document structure, French typography, de-hyphenation, and column reading order on scans where traditional OCR breaks down.

## How It Works

```
Omeka S → Download PDFs → AI OCR processing → Update database with extracted text
```

1. **Download** (`01_omeka_pdf_downloader.py`): Fetch PDFs from Omeka S collection
2. **Extract** (`02_gemini_ocr_processor.py` or `02_mistral_ocr_processor.py`): AI reads each page
3. **Update** (`03_omeka_content_updater.py`): Store extracted text in Omeka S

## Quick Start

```bash
python 01_omeka_pdf_downloader.py   # Download PDFs from item set
python 02_gemini_ocr_processor.py   # Extract text (or use Mistral version)
python 03_omeka_content_updater.py  # Update Omeka S items
```

Step 02 skips a PDF whose text is already complete under the same model, prompt
and settings, so running it again after a stop continues where it left off.
`--force` reads everything again.

Step 03 reads the OCR model from the `.artifact.json` sidecars step 02 wrote
(recorded as an `iwac:ocrModel` annotation) and refuses a folder that mixes
models. `--model` only cross-checks it. Preview first with `--dry-run`; skip the
confirmation with `--yes`:

```bash
python 03_omeka_content_updater.py --model gemini-3.8-flash --dry-run
```

Pages are always sent at `HIGH` media resolution, the most a PDF page accepts
(`ULTRA_HIGH` is image-only and a 400 on a PDF part), on the inline request and
the Files API fallback alike: 1,096 tokens a page against 536 at the default.
Archival newspaper scans are dense enough for the difference to show.

## Provider Comparison

| Provider | Approach | Best For |
|----------|----------|----------|
| **Gemini** | Vision model with custom prompts | French typography, column layouts, guided extraction |
| **Claude** | Sonnet 5.5 through the same page loop and prompt | A second reading of the same pages |
| **Mistral** | Dedicated OCR endpoint (OCR 4) | Fast whole-document extraction, lowest cost per page |

### Mistral OCR

Uses Mistral's dedicated Document AI endpoint with the pinned release `mistral-ocr-4-1` (from `common/mistral_ocr.py`, never the rolling `mistral-ocr-latest`: step 03 stamps the model into an `iwac:ocrModel` annotation, so a run must be able to name it). The whole PDF is sent in a **single call** — files over the 50 MB upload cap are split by page range and stitched back — and the model's Markdown output is normalised to plain text so `bibo:content` stays consistent with the Gemini path (no `#`, `**`, image placeholders, or table pipes). A table becomes one line per row, with a tab between cells. Optional `--rpm` throttling is available:

```bash
python 02_mistral_ocr_processor.py          # whole batch, paid-tier speed
python 02_mistral_ocr_processor.py --rpm 30 # space requests to 30/minute
```

### Gemini Models

| Model | Speed | Quality | Cost | Notes |
|-------|-------|---------|------|-------|
| Gemini 3.8 Flash (`gemini-3.8-flash`) | Fast | Good | Low | Recommended for most documents |
| Gemini 4 Hydrogen (`gemini-4-hydrogen`) | Fast | Gemini 4 fast tier | $1.50/$7.50 per 1M | Its model card reports more unjustified refusals than 3.8 Flash |
| Gemini 4 Neon (`gemini-4-neon`) | Medium | Between Hydrogen and Carbon | $3/$15 per 1M | 900 s request deadline |
| Gemini 4 Carbon (`gemini-4-carbon`) | Slower | Highest | $4/$20 per 1M | Complex layouts, poor scans; 900 s request deadline |

**Recommendation**: Start with Gemini 3.8 Flash or Hydrogen. Switch to Carbon for poor scans or complex layouts.

### Claude Sonnet 5.5

`02_gemini_ocr_processor.py --model claude-sonnet-5-5` runs the same page loop,
system prompt and output format through `common/claude_page_processor.py`, with
`ANTHROPIC_API_KEY`. Each page goes in as the same single-page PDF Gemini
receives; Claude honours its crop box, so a two-up scan split by cropping reads
as one page. Effort is `low`, the lowest Sonnet has. Differences from Gemini:
no media-resolution setting, no Files API fallback (a page over 22 MB fails),
and a refusal skips the page rather than falling back to another model, since
step 03 would stamp Sonnet on text it did not write. One 168-page Arabic book
cost about $2.70.

Gemma 4 is not offered: Google serves it on the Gemini API only on a free tier
whose content it uses to improve its products, and its OpenRouter route cannot
take PDF pages through this script.

### Gemini through Vertex AI

Set `GOOGLE_GENAI_USE_VERTEXAI=1` and `GOOGLE_CLOUD_PROJECT` to run the same
Gemini models on a Google Cloud project instead of a `GEMINI_API_KEY`. The
script prints the route it uses. Vertex AI has no Files API, so every page is
sent inline, whatever its size. `.env.example` lists the variables.

## Output

Extracted text is saved to `OCR_Results/` as `.txt` files, one per PDF. Files include page markers:

```
[extracted text of page 1]

--- Page 2 ---
[extracted text]
```

The first page carries no marker; every later page is introduced by
`--- Page N ---`. Pages that yield no text contribute nothing, so a marker is
never followed by a placeholder.

A document with a page that failed, was cut off, or was read by another model is
saved in `OCR_Results/partial/` instead, and step 03 does not upload it.

## Limitations

**Copyright detection**: Gemini may refuse to process pages it identifies as copyrighted material (RECITATION error). The script logs these, does not send them again, and continues with the next page. `--recitation-fallback mistral` has Mistral OCR read them (it needs `MISTRAL_API_KEY`). The document then stays in `partial/`, and its sidecar lists those pages: step 03 records one model per text, and this one has two. To upload a text, run the whole PDF through another model.

**Column reading order**: Multi-column layouts are generally handled well, but unusual arrangements may produce out-of-order text.

**Image-heavy pages**: Pages with mostly images and little text may return sparse results.

**Handwritten text**: This pipeline is optimised for printed text. Use `AI_htr_extraction/` for handwritten documents.

**Non-Latin scripts**: Arabic text extraction works but may need prompt adjustments.

## Configuration

Create `.env` in project root:

```bash
OMEKA_BASE_URL=https://your-instance.com/api
OMEKA_KEY_IDENTITY=your_key
OMEKA_KEY_CREDENTIAL=your_credential

GEMINI_API_KEY=your_key      # For Gemini OCR
ANTHROPIC_API_KEY=your_key   # For Claude Sonnet 5.5
MISTRAL_API_KEY=your_key     # For Mistral OCR
```

## Customization

Edit `ocr_system_prompt.md` to adjust extraction behaviour:
- Reading order rules (columns, sidebars, captions)
- French typography spacing (`:`, `;`, `!`, `?`)
- De-hyphenation rules
- What to preserve vs. normalise

## Troubleshooting

| Problem | Solution |
|---------|----------|
| RECITATION errors | Rerun with another model (Gemini 4 Carbon or Claude Sonnet 5.5), or see *Copyright detection* above |
| A PDF is skipped | Its text is already complete under these settings; `--force` reads it again |
| Empty output files | Check that the PDF is not corrupted or password-protected |
| Page too large | Script auto-uploads large files; no action needed |
| Out-of-order text | Adjust reading order rules in prompt |
| API rate limits (transient) | Built-in retry with backoff handles this automatically |
| Quota or credit exhausted | Pipeline stops immediately and saves partial results; run the same command again after the reset or top-up |
| "Another model answered" | The provider answered with a different model than the one asked for, so nothing more is sent; choose a model it still serves |

## Rate Limiting

The Gemini free tier has strict limits (5 RPM, 100 requests/day). The script handles this automatically:

- **Quota exhaustion**: When daily quota is hit, the pipeline stops immediately and saves any partial results — no wasted retries
- **Proactive throttling**: Use `--rpm` to space requests and avoid hitting limits:
  ```bash
  python 02_gemini_ocr_processor.py --rpm 5   # Free tier: 5 requests/minute
  ```
- **Transient 429s**: Retried with exponential backoff + jitter (5s base delay)

## Performance

- **Processing speed**: ~20-40 seconds per page
- **Cost**: ~$0.54 per 450-page document (Gemini 3.6 Flash, measured before the 3.7 swap)
- **Token usage**: 1,096 tokens per page at `HIGH` media resolution (vs. 536 at the default `MEDIUM`)

## Publication workflow

See the [pipeline contract](../docs/PIPELINE_CONTRACTS.md) for inputs, outputs,
resume identity, incomplete-output handling and Omeka write semantics, and the
[publication guide](../docs/PUBLICATION.md) for legacy-artifact migration and
release validation.
