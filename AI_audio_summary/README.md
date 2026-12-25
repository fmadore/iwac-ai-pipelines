# Audio Transcription

Transcribe audio and video recordings using Google Gemini Transcribe 1,
Google Gemini, or Mistral Voxtral.

## Why This Tool?

Oral histories, interviews, sermons, and radio broadcasts contain irreplaceable information that remains unsearchable as audio. Transcription unlocks this content for full-text search, quotation, and analysis. This pipeline handles multilingual recordings, speaker changes, and non-speech events.

## How It Works

```
Omeka S or local files → Download media → AI transcription → Update database
```

1. **Download** (`01_omeka_media_downloader.py`): Fetch audio/video from Omeka S
2. **Transcribe**: Generate transcripts using one of:
   - `02c_AI_transcribe_audio_gemini_transcribe.py` — **Google Gemini Transcribe
     1** (dedicated speech-to-text; word timestamps, detected languages, custom
     vocabulary, and speaker labels). The default for verbatim work.
   - `02_AI_transcribe_audio.py` — Google Gemini (prompt-based, multimodal). The
     only route to translation and Hausa segmentation.
   - `02b_AI_transcribe_audio_voxtral.py` — Mistral Voxtral (dedicated transcription model with diarization)
3. **Update** (`03_omeka_transcription_updater.py`): Store transcripts in Omeka S
   as `bibo:content`, annotated with the model that produced them. Only the
   transcript is uploaded — each file's metadata header stays on disk, because
   `bibo:content` is the archive's indexed full text. A recording with a segment
   still marked `TRANSCRIPTION FAILED` is held back until `02 --resume` fills it
   (or `--include-incomplete` is passed), and so is an item with an audio or
   video file that has no transcription yet

## Quick Start

```bash
python 01_omeka_media_downloader.py                    # Download from Omeka S item set
python 02c_AI_transcribe_audio_gemini_transcribe.py    # Transcribe (default)
python 03_omeka_transcription_updater.py               # Update Omeka S (--dry-run to preview)
```

The other two transcribers, when the default will not do:

```bash
python 02_AI_transcribe_audio.py             # translation, Hausa segmentation, unlisted languages
python 02b_AI_transcribe_audio_voxtral.py    # Voxtral, each recording in one request
python 03_omeka_transcription_updater.py   # Voxtral Transcribe 3 output is annotated like the rest
```

Or process local files by placing them in `Audio/` and running step 2.

## Provider Comparison

| Feature | Gemini Transcribe 1 (`02c_`) | Gemini (`02_`) | Voxtral (`02b_`) |
|---------|------------------------------|---------------|-------------------|
| **Approach** | Dedicated speech-to-text | Prompt-based multimodal | Dedicated transcription model |
| **Prompt** | **None accepted** (hard 400) | Any file in `prompts/` | None |
| **Speaker diarization** | Native, up to 8 speakers (≤ 15 min) | Via prompt instructions | Native `--no-diarize` toggle |
| **Timestamps** | Word-level (up to 8 h), JSON sidecar | Asked for in the prompt | Segment-level, JSON sidecar |
| **Custom vocabulary** | Up to 1,000 terms (`--custom-vocabulary`) | Via prompt | None |
| **Language selection** | 86 BCP-47 locales, validated locally | Via prompt (any language) | `--language` flag (en, fr, de, ha, sw) |
| **Max audio length** | 15 min with diarization, 8 h without | Up to 9.5 h per request (Files API); 20-min segments by default | Depends on the model, see [Voxtral](#voxtral) |
| **Audio splitting** | Automatic above the cap (15-min default) | Optional (`--split`, 20-min segments) | Not needed |
| **Transcription modes** | Verbatim (default) or `--smart` | Multiple prompts (verbatim, translation, segmentation) | Single mode (verbatim) |
| **Output files** | `.txt` + `.json` (word timings + language) | `.txt` only | `.txt` + `.json` (with timestamps) |
| **Cost** | $1.25/1M audio in + $7.50/1M out (~$0.19/hour) | ~$0.50-15/hour depending on model | $0.004/min (~$0.24/hour) by default |

**Use Gemini Transcribe 1** for transcription of French, Hausa, Arabic or
English. It is the only route here that gives force-aligned word-level timings,
and its speaker labels come from a diarizer rather than from asking a chat
model to notice speaker changes.

**Use Gemini** when you need translation into French or English, Hausa
segmentation, a custom prompt, or a language `02c_` has no locale for — which,
in this collection, is most of the local ones.

**Use Voxtral** for a multi-speaker recording over 15 minutes that you want
diarized without splitting.

## Language coverage — read this before choosing `02c_`

`gemini-transcribe-1` documents 86 BCP-47 locales. Set against the thirteen
languages catalogued in this collection (`LANGUAGE_LABELS_BY_CODE` in
`common/iwac_config.py`):

| Catalogued | Locale |
|---|---|
| Français, Haoussa, Arabe, Anglais | `fr-FR`, `ha-NG`, `ar-EG`, `en-US`/`en-GB` |
| Allemand, Italien, Espagnol, Slovène | `de-DE`, `it-IT`, `es-ES`, `sl-SI` |
| **Mooré, Dioula, Ewé, Kabyè, Dendi** | **none** |

The five with no locale are the West African ones. They are not a rounding error
here: the sibling YouTube corpus is 8 Mooré-dominant items in 44, all of them
catalogued `Français`.

**The API does not enforce that list.** Every unsupported code tried against it —
`mos-BF`, `dyu-CI`, `ee-GH`, `kbp-TG` — was accepted and answered normally, with
no warning and no error. So `--language` is validated inside `02c_` against
`SUPPORTED_LOCALES` before a request is built. Without that check, asserting
Mooré returns a fluent, plausible, French-ish transcript, and nothing downstream
can tell it from a real one.

Omitting `--language` is safe and often better: the model auto-detects, and
switches when speakers code-switch.

## Verbatim vs smart (`02c_` only)

| | verbatim (default) | smart (`--smart`) |
|---|---|---|
| Output | word for word, fillers kept | disfluencies removed, auto-formatted |
| Word timestamps | yes (up to 8 h without diarization) | **rejected** (400) |
| Speaker labels | yes (up to 15 min) | **rejected** (400) |
| Cap per request | 15 min (diarized) / 8 h (`--no-diarize`) | 8 hours |

The two are mutually exclusive at the API, so `--smart` combined with either
option fails at start-up rather than after the upload.

**Compare these two on a whole recording, not on a sample.** The obvious
experiment gets it backwards. One 6-minute chunk of item 15894 made smart look
decisive — 7.5 punctuation marks per 100 words against 0.0, ~10% more words, and
it kept an English code-switch ("no going back") the verbatim pass dropped. Run
both over the full 65 minutes and the difference reverses and shrinks to nothing:

| item 15894, full recording | verbatim (default) | smart |
|---|---:|---:|
| Words | 10,133 | 10,120 |
| Punctuation marks per 100 words | **3.8** | 2.8 |
| Segments with no punctuation at all | 4 of 11 | 6 of 14 |

So verbatim stays the default: it costs nothing measurable and adds word timings
and speaker turns that smart cannot produce at all.

**Neither mode punctuates reliably on this material.** Roughly 40% of segments
come back as an unbroken wall of text with no sentence boundary anywhere, in
both modes, varying segment to segment rather than by mode; Hausa's hooked
characters (ƙ ɗ ɓ ƴ) appear just as unevenly. The words are right where the
punctuation is missing — this is a transcript, not an edition — but a reader or
a search index gets less from it than the word count suggests. Known limitation,
not diagnosed.

**On noise it loops, and `02c_` collapses the loop.** Where a recording has no
voice or barely audible audio, the model can repeat one phrase hundreds of
times: item 15852 has one ten-word phrase 651 times over three minutes, 5,900 of
its 10,400 words. The word timings give it away — 38.8 words a second, where
nothing a person said in that item ran above 9. A run of at least 20 words
repeated at more than 10 words a second (`LOOP_WORDS_PER_SECOND`) is cut to its
first copy followed by `[…]`; the raw words stay in the JSON sidecar, each
collapse is listed there under `collapsed_loops`, and the header counts them.
The rate is the test, never the repeat count: dhikr, takbir and chanted
responses repeat for real in this archive and run at a speaking rate. The
marker is a gap, not a repair — what was said under the loop was never
transcribed. Without diarization the body is the model's own text and is not
collapsed: the loop stays in it, and the header (`Loops left in text`) and the
sidecar (`loops_left_in_text`) say so. A near-empty stretch, on the other hand,
is usually right: the model writes little where there is nothing to hear.

## Transcription Modes (Gemini only)

| Mode | Output | Best For |
|------|--------|----------|
| **Full Transcription** | Verbatim with timestamps | Oral histories, academic research |
| **Full Translation (English)** | Translated to English | Multilingual recordings |
| **Full Translation (French)** | Translated to French | Francophone research output |
| **Hausa Segmentation** | Segment summaries + keywords | Quick analysis, cataloging |

Select mode interactively or edit prompt files in `prompts/`.

## Supported Formats

**Audio**: MP3, WAV, M4A, FLAC, OGG, WebM, AAC
**Video**: MP4, MKV, AVI, MOV, WMV, FLV (auto-converted to audio)

## Model Selection

### Gemini Transcribe 1

| Model | Cap per request | Diarization | Cost |
|-------|-----------------|-------------|------|
| `gemini-transcribe-1` | 15 min (diarized), 8 h (`--no-diarize` or `--smart`) | Yes, up to 8 speakers | $1.25/1M audio in + $7.50/1M out (~$0.19/hour) |

Speaker attribution for three or more voices is documented as experimental.
The model id is pinned rather than rolling, which is what lets step 03 stamp
it: authority item 247229, registered in `AI_MODEL_ITEMS` as
`gemini-transcribe-1` (its predecessor `gemini-3.5-transcribe`, item 113077,
stays registered for earlier transcripts).

Pass `--custom-vocabulary "Ouagadougou,Tijaniyya"` (or `--custom-vocabulary @vocab.txt`)
to bias recognition toward up to 1,000 domain terms, proper nouns or acronyms.

#### Rate limits and throttling

Audio input is metered at 25 tokens per second (~1,500 tokens per minute).
`gemini-transcribe-1` GA raises the Tier 1 allowance to **1,000,000 input
tokens per minute** (150 RPM, 1,500 RPD), removing the 10,000 TPM preview
bottleneck that previously throttled `gemini-3.5-transcribe` between every
segment.

If a tier's per-minute limit is still hit, `02c_` reads the stated wait from
the 429 via `common/rate_limiter.retry_delay_seconds()` and sleeps it, reusing
the upload it already made rather than re-sending the audio. A genuine daily
quota exhaustion still stops the run and saves what completed.

### Gemini

| Model | Speed | Quality | Cost |
|-------|-------|---------|------|
| `gemini-flash-lite-latest` | Fastest | Good | ~$0.20-1/hour |
| `gemini-3.8-flash` | Faster | Good | ~$0.50-2/hour |
| `gemini-4-hydrogen` | Fast | Gemini 4 fast tier | $1.50/$7.50 per 1M tokens |
| `gemini-4-carbon` | Slower | Highest | $4/$20 per 1M tokens |

Use Flash-Lite for clean, single-speaker recordings on a budget, Flash or Hydrogen for general use, Carbon for noisy audio or multiple speakers. Gemini 4 writes at most 32K tokens per request on Carbon (64K on Hydrogen); google-genai sends the follow-up requests itself and returns the whole transcript, each follow-up billed as a request of its own and none paced by the rate limiter. `--split` still keeps a long recording's requests, and any one failure, small.

### Voxtral

| Model | Longest recording Mistral documents | Diarization | Cost |
|-------|-------------|-------------|------|
| `voxtral-small-transcribe-3-0` (default) | None given | Yes (on by default) | $0.004/min |
| `voxtral-mini-transcribe-3-0` | 60 minutes | Yes (on by default) | $0.0035/min |
| `voxtral-mini-2602` | About 3 hours | Yes (on by default) | $0.003/min |

`--model` picks one. The first is the most accurate, the second cheaper for
large batches, and the third the previous generation. Language can be
auto-detected or specified explicitly.

## Long Audio Handling

### Gemini Transcribe 1

When speaker diarization is enabled (the default), 15 minutes is a hard
per-request limit. Anything longer is split automatically into
`--segment-minutes` pieces (default 15, clamped to whatever the active cap
allows) before upload, and a file whose duration cannot be probed is split
rather than gambled with.

With `--no-diarize` or `--smart`, a single request handles up to **8 hours**
(including word-level timestamps in verbatim mode). Any undiarized request over
15 minutes is submitted asynchronously with `background=True` and polled via
`client.interactions.get(..., api_version="v1beta")` until completion so
multi-hour recordings do not hit the synchronous HTTP timeout.

When a file is split, two things are corrected client-side because the API
restarts both in every request:

- **Word offsets are shifted** by each segment's start position, so the sidecar
  reports positions in the whole recording rather than three transcripts that
  each begin at zero.
- **Speaker ids are namespaced per segment** (`seg2-spk:0`). `spk:0` in one
  segment and `spk:0` in the next are not evidence of the same person, and
  merging them would invent a continuity the diarizer never claimed. Diarization
  identity does not carry across a split.

A segment that fails withholds the whole file rather than writing a transcript
missing its middle — that gap is invisible once the text is a single Omeka value.

### Gemini

Gemini can transcribe up to **9.5 hours** of audio per request. Audio is sent
**inline** (capped at 20 MB total) for small files, and automatically uploaded
via the **Files API** for anything larger — so segments are not limited by the
20 MB inline cap.

For long recordings, enable splitting into 20-minute segments:

```bash
python 02_AI_transcribe_audio.py --split                 # 20-min segments (default)
python 02_AI_transcribe_audio.py --split --segment-minutes 45   # longer segments
python 02_AI_transcribe_audio.py --no-split --prompt 2   # unattended: no menu, no "split?" question
```

Twenty-minute segments mean fewer split points — and fewer boundary
artifacts — than shorter chunks, while keeping per-segment retries cheap.
Splitting also allows recovery if segments fail: failed segments are marked
and can be retried with `--resume`.

### Voxtral

Nothing is split: each recording is one request. `02b_` warns when a recording
is longer than Mistral documents for the model ([table above](#voxtral)), and
over one hour for the default model, which has no documented length. Check then
that the transcript reaches the end.

## Provenance

Every value step 3 writes carries an `iwac:transcriptionModel` annotation naming
the model behind it, so a transcript's origin survives outside the header on
disk. The model is read from the transcripts' own `Generated using:` line, and
`--model` overrides it.

Only some of what this pipeline produces can be named that way. An annotation
points at an Omeka authority item, and some of the models here have none:

| Header | Annotated as | Why |
|---|---|---|
| `Google gemini-transcribe-1` | Gemini Transcribe 1 | Pinned release, item 247229 (the `02c_` default) |
| `Google gemini-3.5-transcribe` | Gemini 3.5 Transcribe | Item 113077, kept for earlier `02c_` transcripts |
| `Google gemini-3.8-flash` | Gemini 3.8 Flash | Pinned release, item 195175 |
| `Google gemini-4-hydrogen` | Gemini 4 Hydrogen | Pinned release, item 217961 |
| `Google gemini-4-carbon` | Gemini 4 Carbon | Pinned release, item 217963 |
| `Google gemini-3.7-flash` | Gemini 3.7 Flash | Item 111774, for transcripts made before Google began answering 3.7 with 3.8 |
| `Mistral voxtral-small-transcribe-3-0` | Voxtral Small Transcribe 3 | Pinned release, item 217972 (the Voxtral default) |
| `Mistral voxtral-mini-transcribe-3-0` | Voxtral Mini Transcribe 3 | Pinned release, item 217973 |
| `Google gemini-pro-latest` | — | Older transcripts only. Rolling alias: reports its version as "Gemini Pro Latest", so a run through it cannot say which release answered |
| `Google gemini-flash-lite-latest` | — | Same |
| `Mistral voxtral-mini-2602` | — | No authority item yet |

So the default transcriber (`02c_`) needs no flag: its header names a pinned id
with an authority item, and the annotation is written without being asked for.
The Gemini transcriber (`02_`) defaults to the pinned `gemini-3.8-flash` for the
same reason; its rolling aliases stay on offer for a run that does not go to Omeka.

For the three that cannot be cited, pass `--no-model-annotation` to upload the
text without provenance, or `--model <key>` to assert the pinned release an
alias resolved to on the day the run happened. Whichever it is, it is a flag the
operator passes on purpose: the step stops rather than writing text whose model
nothing records.

One annotation covers the whole batch, so a `Transcriptions/` folder holding two
models' output is refused. Move each model's transcripts into their own folder
and run the step once per folder.

## Output Format

### Gemini Transcribe 1

Two files per recording, as with Voxtral.

**Text file** (`_transcription.txt`) — speaker turns, no timestamps in the body:

```
Transcription of: entretien_2024.wav
Generated using: Google gemini-transcribe-1
Mode: verbatim
Language: fr-FR
Timestamps: ON
Diarization: ON
Detected Languages: fr
==================================================

[Speaker spk:0]
Bonjour, je m'appelle Fatoumata Traoré et je suis membre de la communauté
musulmane de Ouagadougou.

[Speaker spk:1]
Merci beaucoup madame. Pouvez-vous nous parler de la construction de la grande
mosquée en 1990.
```

Clock positions stay out of the body by default because that file becomes
`bibo:content`, the archive's indexed full text — a timestamp there is indexed
as though someone had said it. `--timestamps-in-text` prefixes each turn with
its position when a navigable reading copy is what you want.

**JSON file** (`_transcription.json`) — the word timings, and the settings that
produced them:

```json
{
  "file": "entretien_2024.wav",
  "model": "gemini-transcribe-1",
  "mode": "verbatim",
  "language_codes": ["fr-FR"],
  "timestamps": true,
  "diarization": true,
  "segments": 1,
  "duration_seconds": 22.34,
  "text": "[Speaker spk:0]
Bonjour, je m'appelle Fatoumata Traoré...",
  "words": [
    {"text": "Bonjour,", "speaker": "spk:0", "start": 0.1, "end": 1.0, "language_code": "fr"},
    {"text": "je", "speaker": "spk:0", "start": 1.0, "end": 1.2, "language_code": "fr"}
  ],
  "speakers": ["spk:0", "spk:1"],
  "detected_languages": ["fr"]
}
```

### Gemini

```
Transcription of: interview_2024.mp3
Generated using: Google gemini-4-carbon
==================================================

[00:00:01] Speaker 1: Welcome to today's interview...
[00:01:23] Speaker 2: Thank you for having me...
[laughter]
[00:02:15] Speaker 1: Let's begin with...
```

When the audio is split (`--split`), each block is prefixed with a header
giving its position in the original recording — `[Segment <n>/<total> |
<start>–<end>]`, with the start time computed from the segment length. The
final segment shows `–end`:

```
[Segment 1/3 | 00:00:00–00:20:00]
[00:00:01] Speaker 1: Welcome to today's interview...

[Segment 2/3 | 00:20:00–00:40:00]
...

[Segment 3/3 | 00:40:00–end]
...
```

A segment that fails is marked `[Segment <n>/<total> | <start>–<end>] TRANSCRIPTION FAILED` and can be re-run with `--resume` (which preserves the header). Until it is, step 03 holds the recording back: joined into one `bibo:content` value, a missing twenty minutes would be invisible and the marker would be indexed as speech. `03 --include-incomplete` uploads it anyway.

### Voxtral

Two files are saved per transcription:

**Text file** (`_transcription.txt`) — readable transcript with speaker labels:

```
Transcription of: interview_2024.mp3
Generated using: Mistral voxtral-small-transcribe-3-0
Language: auto-detected
Diarization: ON
==================================================

[Speaker speaker_0]
Welcome to today's interview. We're here with...

[Speaker speaker_1]
Thank you for having me. I'm happy to be here...
```

**JSON file** (`_transcription.json`) — structured data with timestamps and speaker IDs:

```json
{
  "file": "interview_2024.mp3",
  "model": "voxtral-small-transcribe-3-0",
  "text": "Welcome to today's interview...",
  "language": "en",
  "segments": [
    {
      "start": 0.0,
      "end": 5.2,
      "text": "Welcome to today's interview.",
      "speaker_id": "speaker_0"
    }
  ],
  "usage": {
    "prompt_audio_seconds": 3600,
    "prompt_tokens": 1200,
    "total_tokens": 1200
  }
}
```

## Limitations

**Speaker identification**: Both models label speaker changes but don't identify individuals by name.

**Background noise**: Heavy background noise, overlapping speech, or poor recording quality reduces accuracy.

**Accents and dialects**: Regional accents or code-switching may be transcribed with varying accuracy.

**Overlapping speech**: Voxtral typically transcribes one speaker when speech overlaps.

**API constraints**: Voxtral's `language` and `timestamp_granularities` parameters are mutually exclusive — when a specific language is set, segment timestamps are disabled. Gemini Transcribe 1's `smart` mode is likewise incompatible with timestamps and diarization, and diarization caps requests at 15 minutes.

**No prompt on `02c_`**: `gemini-transcribe-1` rejects a system instruction outright (`400 Developer instruction is not enabled for this model`). Translation, Hausa segmentation and any custom mode therefore stay on `02_`, which is a multimodal chat model and can be told what to do.

**Local languages on `02c_`**: Mooré, Dioula, Ewé, Kabyè and Dendi have no locale, and the API will not say so — see *Language coverage* above.

**Provenance**: step 03 annotates only what it can name. `02c_`, pinned Gemini and Voxtral 3 output carries `iwac:transcriptionModel`; `voxtral-mini-2602` output and anything produced through a rolling alias must be uploaded with `--no-model-annotation`, and its model then survives only in the on-disk transcript header. See *Provenance* above.

## Requirements

`pydub` (audio splitting) is installed with the project. FFmpeg is needed for
splitting and video conversion and must be installed separately. The shared `common/ffmpeg_utils.py` module auto-discovers it via `FFMPEG_PATH`/`FFPROBE_PATH` env vars, `PATH`, or common Windows install locations. To install ffmpeg:

```bash
# Windows
winget install Gyan.FFmpeg
# macOS
brew install ffmpeg
# Linux
apt install ffmpeg
```

## Configuration

Create `.env` in project root:

```bash
GEMINI_API_KEY=your_key      # For Gemini transcription
MISTRAL_API_KEY=your_key     # For Voxtral transcription

# For Omeka S integration
OMEKA_BASE_URL=https://your-instance.org
OMEKA_KEY_IDENTITY=your_key
OMEKA_KEY_CREDENTIAL=your_credential
```

## Customization

Create custom transcription modes (Gemini only) by adding `.md` files to `prompts/`:
- Name with number prefix: `4_my_custom_prompt.md`
- The script auto-detects new prompts

## Troubleshooting

| Problem | Solution |
|---------|----------|
| Segment failed (Gemini) | Use `--resume --split` to retry only failed segments |
| pydub not installed | `pip install pydub` (required for splitting and video conversion) |
| ffmpeg not found | Install ffmpeg or set `FFMPEG_PATH`/`FFPROBE_PATH` in `.env`. See `common/ffmpeg_utils.py` for discovery logic |
| Poor transcription quality | Try Gemini 4 Carbon, reduce background noise, or specify `--language` |
| `does not support <code>` on `02c_` | The locale is not in the model's table; omit `--language` to auto-detect |
| `smart mode rejects timestamps` | Pass `--smart` on its own, or drop it to keep timestamps and speakers |
| Fluent transcript of the wrong language | Almost certainly a local language `02c_` cannot hear — re-run on `02_` |
| Quota exhausted | Pipeline stops immediately and saves completed transcriptions; wait for daily reset |
| Video not converting | Verify ffmpeg is found (`get_ffmpeg_paths()`) and the video format is in `VIDEO_FORMATS` |

## Publication workflow

See the [pipeline contract](../docs/PIPELINE_CONTRACTS.md) for inputs, outputs,
resume identity, incomplete-output handling and Omeka write semantics, and the
[publication guide](../docs/PUBLICATION.md) for legacy-artifact migration and
release validation.
