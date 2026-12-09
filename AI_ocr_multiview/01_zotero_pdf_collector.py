"""Copy a Zotero collection's PDFs into PDF/, with a manifest of their metadata.

The articles this pipeline reads are not in Omeka yet: they sit in a Zotero
group library awaiting processing. Zotero's local API (Zotero 7, enabled under
Settings → Advanced → "Allow other applications on this computer to
communicate with Zotero") lists the collection and names each attachment's
file in local storage, so nothing is downloaded and no API key is needed.

Each PDF is copied as ``PDF/<item key>.pdf``; ``PDF/manifest.json`` maps the
key to title, date, publication and source path for step 02, which names the
article in its request.

Usage:
    python 01_zotero_pdf_collector.py --group 2271561 --collection WPEJYI53
"""

import argparse
import json
import logging
import shutil
import sys
import urllib.parse
import urllib.request
from pathlib import Path
from urllib.request import url2pathname

from rich.console import Console

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.console_utils import count_table
from common.log_redaction import configure_logging

console = Console()
script_dir = Path(__file__).resolve().parent
LOG_FILE = script_dir / "log" / "zotero_collector.log"
LOCAL_API = "http://localhost:23119/api"
PAGE = 100


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Copy a Zotero collection's PDFs into PDF/.")
    parser.add_argument("--group", required=True, help="Zotero group library id")
    parser.add_argument("--collection", required=True, help="Collection key")
    parser.add_argument("--pdf-dir", type=Path, default=script_dir / "PDF")
    return parser.parse_args()


def get_json(path: str, **params) -> list:
    query = urllib.parse.urlencode({"format": "json", **params})
    with urllib.request.urlopen(f"{LOCAL_API}{path}?{query}", timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def collection_items(group: str, collection: str) -> list:
    items, start = [], 0
    while True:
        page = get_json(f"/groups/{group}/collections/{collection}/items/top", limit=PAGE, start=start)
        items.extend(page)
        if len(page) < PAGE:
            return items
        start += PAGE


def pdf_attachments(group: str, item_key: str) -> list[Path]:
    paths = []
    for child in get_json(f"/groups/{group}/items/{item_key}/children"):
        enclosure = child.get("links", {}).get("enclosure", {})
        href = enclosure.get("href", "")
        if enclosure.get("type") == "application/pdf" and href.startswith("file:"):
            paths.append(Path(url2pathname(urllib.parse.urlparse(href).path)))
    return paths


def main() -> int:
    args = parse_args()
    configure_logging(log_file=LOG_FILE, terminal=False)
    args.pdf_dir.mkdir(parents=True, exist_ok=True)

    try:
        items = collection_items(args.group, args.collection)
    except OSError as exc:
        console.print(f"[red]✗[/] Zotero's local API did not answer ({exc}). Is Zotero running with it enabled?")
        return 1

    manifest, skipped = {}, []
    for item in items:
        data = item["data"]
        key = data["key"]
        pdfs = pdf_attachments(args.group, key)
        if len(pdfs) != 1 or not pdfs[0].is_file():
            skipped.append(f"{key} ({len(pdfs)} PDF attachments)")
            continue
        shutil.copy2(pdfs[0], args.pdf_dir / f"{key}.pdf")
        manifest[key] = {
            "title": data.get("title", ""),
            "date": data.get("date", ""),
            "publication": data.get("publicationTitle", ""),
            "source": str(pdfs[0]),
            "zotero": f"https://www.zotero.org/groups/{args.group}/items/{key}",
        }

    (args.pdf_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    for line in skipped:
        console.print(f"[yellow]⚠[/] skipped {line}")
    logging.info("Copied %d PDFs from collection %s; skipped %d", len(manifest), args.collection, len(skipped))
    console.print(count_table([
        ("Items in collection", str(len(items))),
        ("PDFs copied", str(len(manifest))),
        ("Skipped", str(len(skipped))),
    ], title="Zotero collection"))
    return 0 if not skipped else 1


if __name__ == "__main__":
    sys.exit(main())
