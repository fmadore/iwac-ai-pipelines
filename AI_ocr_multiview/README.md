# Multiview OCR

One transcription of a newspaper article photographed in several overlapping
views. In a bound volume the inner margin of each page is hidden by the
binding, so these PDFs hold a full view whose columns are cut at the fold,
then close-ups of the hidden margins. A close-up of the gutter often shows two
different columns side by side, so text read straight across it joins words
that never met (`disc` + `teurs`).

```
Zotero collection → PDF/ → page readings → merged article (+ support check) → Zotero note
```

1. **Collect** (`01_zotero_pdf_collector.py`): copies each item's PDF from
   Zotero's local storage through its local API (Zotero 7, "Allow other
   applications on this computer to communicate with Zotero"), with a
   `manifest.json` of title, date and publication.
2. **Read and merge** (`02_multiview_ocr.py`), with two approaches:
   - `single`: one request with the whole PDF and the article's title.
   - `twostep`: each view read on its own at line level, cuts marked `[…]`
     and nothing joined across a fold (`prompts/page_addendum.md`); then one
     request with the whole PDF *and* those readings.

   Both merges use `AI_ocr_extraction/ocr_system_prompt.md` plus
   `prompts/consolidation_addendum.md`, at `HIGH` media resolution. A word the
   fold cuts in every view is completed when its visible letters allow only
   one word; a whole hidden word or more becomes `[…]`. A sidebar belonging to
   the article follows the body after `[Encadré]`, and the legible text of a
   reproduced document (a facsimile of a letter or minute) after `[Fac-similé]`.

3. **Write back**: each merged text becomes a child note of its Zotero item,
   tagged `IWAC OCR`, written through the Zotero MCP server's local write
   access rather than a script of this repo.

```bash
python 01_zotero_pdf_collector.py --group 2271561 --collection WPEJYI53
python 02_multiview_ocr.py --model gemini-4-neon --thinking-level low --approach both --limit 5
```

`--approach both` writes `OCR_Results/<model>/comparison.md`. Outputs already
current for the same PDF, model, prompts and thinking level are reused;
`--force` regenerates.

## The support check

`support_check.py` lists every word of a merged text that no page reading
contains, line breaks undone but `[…]` cuts never bridged. A gap between two
views is where a model writes a plausible word; this finds it without a second
model. Since completions of fold-cut words are asked for, those words are
listed too: the list is what to audit. A listed word is a lead, not proof: the
page step may have misread what the merge got right. "Dropped" is the converse:
page words the merge lost, which includes other articles that appear in the
photographs.

## Models and configuration

`02_multiview_ocr.py` accepts the Gemini document tier (`gemini-3.8-flash`,
`gemini-4-hydrogen`, `gemini-4-neon`, `gemini-4-carbon`) and reads
`GEMINI_API_KEY` from `.env` in the repository root. See
[the pipeline contracts](../docs/PIPELINE_CONTRACTS.md) for resume identity and
outputs.
