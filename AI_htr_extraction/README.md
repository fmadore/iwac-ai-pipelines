# Handwritten Text Recognition (HTR)

Transcribe handwritten manuscripts in French, Arabic, or other languages using Gemini or Claude.

## Why This Tool?

Handwritten documents — letters, manuscripts, and field notes — are often the least accessible items in an archive, because traditional OCR fails on handwriting. AI vision models can read varied handwriting styles, recognise multiple scripts, and handle mixed-language documents.

## How It Works

```
PDF scans → Page-by-page PDF processing → AI transcription → Text output
```

The script extracts individual pages from each PDF and sends them directly to Gemini or Claude with language-specific instructions, saving the transcribed text. No image conversion is needed.

## Quick Start

1. Place PDF files in the `PDF/` folder
2. Run the script:
   ```bash
   python gemini_htr_processor.py
   # or skip the prompts:
   python gemini_htr_processor.py --model gemini-4-carbon --language arabic --rpm 5
   ```
3. Select language mode (French, Arabic, or Multilingual)
4. Select model (Gemini 3.8 Flash, Gemini 4 Hydrogen, Neon or Carbon, or Claude Sonnet 5.5)
5. Find transcriptions in `OCR_Results/`

Pages are always sent at `HIGH` media resolution, the most a PDF page accepts
(`ULTRA_HIGH` is image-only and a 400 on a PDF part), because stroke detail is
what distinguishes letters in handwriting. The inline request and the Files API
fallback carry the same resolution.

A page that fails is reported in the run summary and left out of the transcript.
It is never represented by an `[ERROR: ...]` placeholder in the text: that string
would otherwise be uploaded to Omeka as page content. A document with a failed
or truncated page goes to `partial/` instead and is not uploadable.

A PDF whose transcript is already complete under the same model, language prompt
and settings is skipped, so running the script again after a stop continues
where it left off. `--force` reads everything again.

There is no `03` step here. Copy each finished `.txt` **together with its
`.txt.artifact.json` sidecar** into `AI_ocr_extraction/OCR_Results/` and run
`AI_ocr_extraction/03_omeka_content_updater.py`, which writes `bibo:content`
with the `iwac:ocrModel` annotation. Step 03 reads the model from the sidecars,
so it refuses a `.txt` without one, and refuses a folder that mixes models: move
any OCR output from another model out of `OCR_Results/` first.

## Language Modes

| Mode | Script Direction | Best For |
|------|------------------|----------|
| **French** | Left-to-right | French manuscripts, European handwriting |
| **Arabic** | Right-to-left | Arabic manuscripts, traditional orthography |
| **Multilingual** | Auto-detected | Mixed scripts, other languages |

Each mode uses a specialised prompt (`htr_system_prompt_*.md`) with language-specific rules.

## Supported Models

| Model | Speed | Accuracy | Best For |
|-------|-------|----------|----------|
| `gemini-3.8-flash` | Faster | Good | Clear handwriting, bulk processing |
| `gemini-4-hydrogen` | Fast | Gemini 4 fast tier | Bulk processing; reports more unjustified refusals than 3.8 Flash on multimodal prompts |
| `gemini-4-neon` | Medium | Between Hydrogen and Carbon | Not yet benchmarked on handwriting |
| `gemini-4-carbon` | Slower | Highest | Difficult scripts, faded ink |
| `claude-sonnet-5-5` | Medium | Not yet benchmarked on handwriting | A second reading; needs `ANTHROPIC_API_KEY` |

Claude runs on the same page loop at its lowest effort. It has no RECITATION
fallback: a refused page is skipped and listed as failed.

## Output

Transcriptions are saved to `OCR_Results/` as `.txt` files with page markers for multi-page documents.

**Multilingual mode** includes a header:
```
[LANGUAGE DETECTED: Russian]
[WRITING SYSTEM: Cyrillic]
[TEXT DIRECTION: Left-to-right]

[transcribed text]
```

## Limitations

**Handwriting variability**: Results depend heavily on handwriting legibility. Hasty or idiosyncratic scripts produce lower accuracy.

**Faded or damaged documents**: Very faint text or damaged pages may be partially or incorrectly transcribed.

**Mixed scripts**: Documents mixing Latin, Arabic, and other scripts in the same line may have inconsistent results.

**No spell-checking**: The model transcribes what it sees, including the writer's spelling errors.

**Marginalia and annotations**: Side notes may be missed or transcribed out of order depending on layout complexity.

## Requirements

### Configuration

Create `.env` in project root:

```bash
GEMINI_API_KEY=your_key
ANTHROPIC_API_KEY=your_key   # only for claude-sonnet-5-5
```

## Customization

Edit the prompt files to adjust transcription behaviour:
- `htr_system_prompt_french.md` — French de-hyphenation, spacing rules
- `htr_system_prompt_arabic.md` — Right-to-left handling, ligatures
- `htr_system_prompt_multilingual.md` — Auto-detection protocol

## Troubleshooting

| Problem | Solution |
|---------|----------|
| Empty transcriptions | Try a different model (Gemini 4 Carbon for difficult scripts) |
| Safety/copyright blocks | Check logs; some content may be filtered |
| Wrong language detected | Use specific language mode instead of Multilingual |
| Quota or credit exhausted | Pipeline stops immediately and saves partial results; run the same command again after the reset or top-up |
| Transient rate limits | Retried automatically with exponential backoff |

## Publication workflow

See the [pipeline contract](../docs/PIPELINE_CONTRACTS.md) for inputs, outputs,
resume identity, incomplete-output handling and Omeka write semantics, and the
[publication guide](../docs/PUBLICATION.md) for legacy-artifact migration and
release validation.
