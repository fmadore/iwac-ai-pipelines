# NotebookLM Exporter

Export newspaper articles from Omeka S to Markdown files optimized for [Google NotebookLM](https://notebooklm.google.com/).

## Why NotebookLM?

NotebookLM is an AI research assistant that can analyze, summarize, and answer questions about uploaded documents. By exporting IWAC articles to NotebookLM, you can:

- Ask questions across multiple newspaper issues
- Find connections between articles and themes
- Generate audio overviews of your research materials
- Explore people, places, and events mentioned in the collection

## How It Works

```
Omeka S collection → Export to Markdown → Upload to NotebookLM → AI-assisted research
```

The script fetches articles from Omeka S and formats them for NotebookLM's ingestion, automatically splitting large collections into multiple files.

## Quick Start

```bash
python omeka_items_to_md.py
```

Choose from three export modes:
1. **Whole IWAC collection** — All predefined item sets, organized by country
2. **Single Item Set** — One collection by ID
3. **Subject lookup** — All articles referencing a specific authority

Or use command line:
```bash
python omeka_items_to_md.py all              # Whole collection (or --all)
python omeka_items_to_md.py 60638            # Single item set
python omeka_items_to_md.py subject:12345    # Subject lookup (or --subject 12345)
python omeka_items_to_md.py --help
```

A target the script does not recognise is an error, not a fall-through to the
interactive menu.

## Markdown layout

Each file opens with an H1 naming its source, and every article below it is an
H2 — so NotebookLM segments on headings that mean something, and split exports
say which part they are:

```markdown
# Item Set: L'Observateur (ID 60638) — Part 1 of 3

## Le CERFI forme 68 jeunes à Kaya
**Journal :** L'Observateur | **Date :** 2018-04-03 | **Pays :** Burkina Faso | **Item :** [2233](https://islam.zmo.de/afrique_ouest/item/iwac-article-0000003)

Article text…

---
```

The **Item** link is what makes a NotebookLM citation checkable: it resolves
straight to the record in the archive.

### Optional AI summaries

```bash
python omeka_items_to_md.py 60638 --with-summaries
```

Adds each article's stored summary (`bibo:shortDescription`, written by
[`AI_summary/`](../AI_summary/)) as a labelled `**Résumé (IA) :**` line above
the body. It is read from the item JSON the exporter already fetches, so it
costs **no extra API call and no model call** — this script never generates
text.

Off by default on purpose: it puts machine-written prose into a corpus whose
value is that it's primary sources, and NotebookLM will cite the summary as
readily as the newspaper. The label is there so a grounded answer leaning on
one is visibly doing so. Interactive runs are asked; scripted runs must pass
the flag.

## Output

Files are saved to `extracted_articles/`:

```
extracted_articles/
├── Benin/
│   ├── L_Observateur_60638_articles.md
│   └── La_Croix_du_Benin_61062_articles.md
├── Burkina Faso/
│   └── ...
└── <subject title>/                  # subject mode: one file per publisher
    ├── L_Observateur_articles.md
    └── Le_Pays_articles.md
```

Large collections (>250 articles) are automatically split:
```
L_Observateur_60638_articles_part1.md
L_Observateur_60638_articles_part2.md
```

## Using with NotebookLM

1. Export articles using this script
2. Open [NotebookLM](https://notebooklm.google.com/)
3. Create a new notebook
4. Upload the `.md` files as sources
5. Start asking questions about your collection

**Tips**:
- Upload multiple part files for large collections
- Use specific questions referencing dates, people, or places
- Try the "Audio Overview" feature for podcast-style summaries

## Limitations

**File size**: NotebookLM has a ~500k word limit per source. The script auto-splits at 250 articles to stay within limits.

**Article types only**: Exports `bibo:Article` items; issues and other item types are skipped.

**Text content only**: Images and media attachments are not included.

**Omeka S dependency**: Requires API access to an Omeka S instance with the IWAC collection.

## Configuration

Create `.env` in project root:

```bash
OMEKA_BASE_URL=https://your-instance.com/api
OMEKA_KEY_IDENTITY=your_key
OMEKA_KEY_CREDENTIAL=your_credential
```

## Customization

Edit `COUNTRY_ITEM_SETS` in the script to modify which item sets belong to which country for whole-collection exports.

Adjust `MAX_ITEMS_PER_FILE` to change the split threshold (default: 250).

## Troubleshooting

| Problem | Solution |
|---------|----------|
| Missing environment variables | Check `.env` contains all Omeka credentials |
| Empty output files | Verify item set contains `bibo:Article` items |
| Large exports timing out | Export individual item sets instead |

## Publication workflow

See the [pipeline contract](../docs/PIPELINE_CONTRACTS.md) for inputs, outputs,
resume identity, incomplete-output handling and Omeka write semantics, and the
[publication guide](../docs/PUBLICATION.md) for legacy-artifact migration and
release validation.
