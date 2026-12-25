# OCR Post-Correction

Fix errors in machine-generated OCR text using AI, with optional coordinate preservation for ALTO XML.

## Why This Tool?

Raw OCR output contains systematic errors: `rn` misread as `m`, `li` as `d`, encoding artifacts like `cafÃ©`. These errors compound in downstream tasks like named entity recognition and full-text search. AI correction fixes character-level errors while preserving historical spelling and document structure.

## How It Works

Two correction approaches are available:

### Plain Text Correction
```
Raw OCR text → AI correction → Clean text
```
Fixes errors and reconstructs paragraphs. Best for display and search.

### ALTO XML Correction
```
ALTO XML → AI correction (token-aligned) → ALTO XML with coordinates preserved
```
Corrects text while maintaining word-level coordinates. Essential when coordinates matter for display or annotation.

## Quick Start

### Plain Text Workflow

```bash
python 01_extract_ocr_text.py      # Extract the raw OCR (extracttext:extracted_text) from Omeka S; --item-set-id N skips the prompt
python 02_correct_ocr_text.py      # Apply AI corrections
python 03_update_database.py       # Write bibo:content (--dry-run to preview; backups/ holds the pre-write copy)
```

Note the round trip: step 01 reads the *raw* OCR that the ExtractText module
stored under `extracttext:extracted_text`, and step 03 writes the corrected
text to `bibo:content`, the property the archive searches and exports. The raw
OCR is left untouched, so the original remains available for comparison.

Step 03 asks for confirmation before writing; `--dry-run` reports what would
change without PATCHing, and `--yes` skips the prompt. It writes no
`iwac:ocrModel` annotation of its own: correction rewrites text another model
OCR'd, and the existing literal is mutated in place so the original OCR
provenance survives.

### ALTO XML Workflow

```bash
# Place ALTO XML files in ALTO/ folder
python 02_correct_alto_xml.py --model gemini-3.8-flash
# Corrected files saved to ALTO_Corrected/
```

## Supported Models

The main choices; `--help` lists every key `--model` accepts.

| Model | Speed | Best For |
|-------|-------|----------|
| `gemini-3.8-flash` | Fast | Bulk processing; spends more tokens by design |
| `gemini-4-hydrogen` | Fast | Gemini 4 fast tier; $1.50/$7.50 per 1M |
| `gemini-4-neon` | Medium | Gemini 4 between Hydrogen and Carbon; $3/$15 per 1M |
| `gemini-4-carbon` | Slowest | Google's strongest model, for complex documents; $4/$20 per 1M |
| `gpt-6-luna` | Fast | General use |
| `gpt-6.1-terra` | Medium | Half GPT-6.2 Sol's price |
| `gpt-6.2-sol` | Slower | Higher quality |
| `gpt-6.2-astra` | Slowest | OpenAI's most capable tier; $8/$40 per 1M |
| `mistral-large-4` | Medium | European languages; 1M context |
| `ministral-14b` | Fast | Budget option |
| `mistral-small` | Fast | Hybrid reasoning, between the two above |
| `qwen3.5-moe` | Fast | Cheapest bulk option (via OpenRouter) |
| `qwen3.5-dense` | Fast | Dense 27B sibling of the above (via OpenRouter) |
| `deepseek-v4-flash-0731` | Fast | Default and cheapest bulk option (via OpenRouter) |
| `deepseek-v4-pro` | Slowest | Hardest scans; reasons at `high` by default (via OpenRouter) |

The April `deepseek-v4-flash` preview is **no longer selectable** — every DeepSeek Flash run goes to the dated 0731 release. Its registry entry survives for the archive only, so annotations it already wrote stay attributable.

The OpenRouter models share one `OPENROUTER_API_KEY`.

## What Gets Corrected

**Fixed**:
- Character recognition errors: `Tlie` → `The`, `rn` → `m`
- Encoding issues: `cafÃ©` → `café`
- Obvious OCR artifacts: `gouvernernent` → `gouvernement`

**Preserved**:
- Historical spellings: `connexion`, `shew`, `to-day`
- Original language (no translation)
- Document structure and formatting

## ALTO XML: Coordinate Preservation

The ALTO correction enforces strict token alignment:

```xml
<!-- Before -->
<String CONTENT="Tlie" HPOS="100" VPOS="50" WIDTH="40"/>
<String CONTENT="gouvernernent" HPOS="145" VPOS="50" WIDTH="120"/>

<!-- After: only CONTENT changes -->
<String CONTENT="The" HPOS="100" VPOS="50" WIDTH="40"/>
<String CONTENT="gouvernement" HPOS="145" VPOS="50" WIDTH="120"/>
```

**Limitation**: Token count must match. A line whose correction would merge (`ilest` → `il est`) or split words is kept as it was, with a warning, to preserve coordinates.

A file is written to `ALTO_Corrected/` only when every request for it
succeeded. A failed or truncated request fails the file and nothing is written
for it; quota exhaustion stops the run; the script exits 1 when any file failed.
Rerun to retry: ALTO has no resume, so the whole folder is processed again.

## Limitations

**Silent errors**: Unlike garbled OCR, AI corrections appear as fluent text. Errors may be harder to spot.

**Over-correction**: Historical or unusual spellings may be "corrected" to modern forms despite instructions to preserve them.

**Token alignment (ALTO)**: Cannot merge or split words without breaking coordinate mapping.

**Context window**: Very long documents are chunked (`--max-length`, default 200,000 characters), potentially losing cross-page context.

**Output limit**: A model that runs out of output room mid-answer is reported as
a failure, never saved: the corrected text would otherwise end mid-sentence and
step 03 would upload it. Rerun that file with a smaller `--max-length`.

## Configuration

Create `.env` in project root:

```bash
OMEKA_BASE_URL=https://your-instance.com/api
OMEKA_KEY_IDENTITY=your_key
OMEKA_KEY_CREDENTIAL=your_credential

OPENROUTER_API_KEY=your_key   # the default model (DeepSeek V4 Flash 0731)
GEMINI_API_KEY=your_key
OPENAI_API_KEY=your_key
MISTRAL_API_KEY=your_key
```

## Customization

- `ocr_correction_prompt.md` — Plain text correction rules
- `alto_correction_prompt.md` — Token-aligned ALTO correction rules

## Troubleshooting

| Problem | Solution |
|---------|----------|
| Token count mismatch | Script falls back to original; check for merged/split words |
| Historical spellings changed | Adjust prompt with more examples |
| ALTO namespace errors | Script auto-detects v2/v3/v4; check XML validity |
| "stopped before finishing its answer" | The output limit was reached; rerun with a smaller `--max-length` (ALTO: smaller `--max-lines`) |
| API rate limits | Both processors stop on quota exhaustion and exit nonzero. Text reruns skip files only when source, prompt/model/settings and output hashes match; use `--force` to regenerate. ALTO reruns process every file again. |

## Publication workflow

See the [pipeline contract](../docs/PIPELINE_CONTRACTS.md) for inputs, outputs,
resume identity, incomplete-output handling and Omeka write semantics, and the
[publication guide](../docs/PUBLICATION.md) for legacy-artifact migration and
release validation.
