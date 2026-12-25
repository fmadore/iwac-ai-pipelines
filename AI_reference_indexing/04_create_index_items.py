#!/usr/bin/env python3
"""
Batch-create new authority items in Omeka S from reviewed unreconciled terms.

The user reviews the unreconciled CSV (from step 3) and adds an "Action" column
with values "create" or "skip". This script creates Omeka items for "create" rows.

Each authority type has its own item set, resource template, and resource class:
  - subject (topics)   → item set 1,   template 3, class 244
  - spatial            → item set 268, template 6, class 9
  - association (orgs) → item set 854, template 7, class 96
  - individu (people)  → item set 266, template 5, class 94
  - event              → item set 2,   template 2, class 54

Before anything is created, and in a dry run too, each term is looked for among
the titles and alternatives of every authority set, the unsorted stubs
included. One record of that name in the target set is the record: the term is
mapped to it. Any other record of that name — a place when --type is subject, a
stub to file with AI_authority_curation/05_sort.py, two namesakes — is left for
you to review, and the run exits 1.

Usage:
    python 04_create_index_items.py --input-csv output/..._unreconciled_subject.csv --type subject
    python 04_create_index_items.py --input-csv output/..._unreconciled_spatial.csv --type spatial
    python 04_create_index_items.py --input-csv output/..._unreconciled_subject.csv --type association
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import logging
from collections import Counter
from datetime import datetime
import uuid
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Mapping, Sequence

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich import box


console = Console()

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.omeka_client import OmekaClient, OmekaRequestError  # noqa: E402
from common.iwac_config import (  # noqa: E402
    AUTHORITY_ITEM_SET_ID,
    AUTHORITY_RECORD_TYPE_ITEM_ID,
    DCTERMS_ALTERNATIVE_PROPERTY_ID,
    DCTERMS_TITLE_PROPERTY_ID,
    DCTERMS_TYPE_PROPERTY_ID,
    UNSORTED_AUTHORITY_ITEM_SET_ID,
    item_api_url,
)
from common.console_utils import standard_progress  # noqa: E402
from common.write_guard import WriteGuard, add_write_guard_args  # noqa: E402
from common.log_redaction import configure_logging
from common.checkpoint import JsonCheckpoint, fingerprint

OUTPUT_DIR = os.path.join(SCRIPT_DIR, "output")

# Authority type → (item_set_id, resource_template_id, resource_class_id)
AUTHORITY_TYPE_CONFIG = {
    "subject":     {"item_set": 1,   "resource_template": 3, "resource_class": 244},
    "spatial":     {"item_set": 268, "resource_template": 6, "resource_class": 9},
    "association": {"item_set": 854, "resource_template": 7, "resource_class": 96},
    "individu":    {"item_set": 266, "resource_template": 5, "resource_class": 94},
    "event":       {"item_set": 2,   "resource_template": 2, "resource_class": 54},
}

#: Every set that holds authority records, unsorted stubs included.
AUTHORITY_ITEM_SETS = sorted(
    {config["item_set"] for config in AUTHORITY_TYPE_CONFIG.values()}
    | {AUTHORITY_ITEM_SET_ID, UNSORTED_AUTHORITY_ITEM_SET_ID}
)


def build_item_payload(term: str, authority_type: str, base_url: str) -> dict:
    """Build the Omeka S JSON payload for a new authority item.

    Uses the correct item set, resource template, and resource class
    based on the authority type. All authority items also get
    dcterms:type → "Notice d'autorité" (linked authority-record type item,
    customvocab:6). ``base_url`` is the OmekaClient API base URL, used to
    build the linked item's ``@id``.
    """
    config = AUTHORITY_TYPE_CONFIG[authority_type]
    return {
        "o:item_set": [{"o:id": config["item_set"]}],
        "o:resource_class": {"o:id": config["resource_class"]},
        "o:resource_template": {"o:id": config["resource_template"]},
        "dcterms:title": [
            {
                "type": "literal",
                "property_id": DCTERMS_TITLE_PROPERTY_ID,
                "property_label": "Title",
                "is_public": True,
                "@value": term,
            }
        ],
        "dcterms:type": [
            {
                "type": "customvocab:6",
                "property_id": DCTERMS_TYPE_PROPERTY_ID,
                "property_label": "Type",
                "is_public": True,
                "@id": item_api_url(base_url, AUTHORITY_RECORD_TYPE_ITEM_ID),
                "value_resource_id": AUTHORITY_RECORD_TYPE_ITEM_ID,
                "value_resource_name": "items",
            }
        ],
    }


def read_reviewed_rows(input_csv: str) -> list[dict[str, str]]:
    """Read the reviewed CSV, raising when the reviewer's columns are absent."""
    with open(input_csv, "r", encoding="utf-8-sig") as handle:  # Excel saves a BOM
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        if "Action" not in fieldnames:
            raise ValueError("CSV missing 'Action' column. Add 'create' or 'skip' per row.")
        if "Unreconciled Value" not in fieldnames:
            raise ValueError("CSV missing 'Unreconciled Value' column.")
        return list(reader)


def partition_by_action(rows: Sequence[Mapping[str, str]]) -> tuple[list, list]:
    """Split reviewed rows into the create and skip buckets."""
    def action(row: Mapping[str, str]) -> str:
        return row.get("Action", "").strip().lower()

    return (
        [row for row in rows if action(row) == "create"],
        [row for row in rows if action(row) == "skip"],
    )


def records_named(client: OmekaClient, term: str, item_sets: Sequence[int]) -> dict[int, dict[str, Any]]:
    """The records of *item_sets* that carry *term* as title or alternative, by ID."""
    found = {}
    for property_id in (DCTERMS_TITLE_PROPERTY_ID, DCTERMS_ALTERNATIVE_PROPERTY_ID):
        for item in client.search_items_by_property(
            property_id, term, per_page=10, **{"item_set_id[]": list(item_sets)}
        ):
            found[int(item["o:id"])] = item
    return found


def create_authority_items(
    client: OmekaClient,
    to_create: Sequence[Mapping[str, str]],
    authority_type: str,
    *,
    guard: WriteGuard,
) -> tuple[list[dict[str, str]], Counter]:
    """Create one item per reviewed term that has none yet.

    Returns the ``term → o:id`` mapping, records already there included, and
    the outcomes: ``created`` (``would_create`` in a dry run), ``existing``,
    ``to_review``, ``errors``.

    Raises:
        ValueError: an earlier run posted this term and never learned the
            result. Only the curator can tell whether Omeka has it.
    """
    mapping: list[dict[str, str]] = []
    outcomes: Counter = Counter()
    target_set = AUTHORITY_TYPE_CONFIG[authority_type]["item_set"]
    other_sets = [item_set for item_set in AUTHORITY_ITEM_SETS if item_set != target_set]
    output_dir = Path(OUTPUT_DIR)
    journal = None
    mapping_file = None
    writer = None
    if not guard.dry_run:
        output_dir.mkdir(parents=True, exist_ok=True)
        journal = JsonCheckpoint.open(
            output_dir / f"authority_{authority_type}_{fingerprint(client.base_url)[:12]}.json",
            {"base_url": client.base_url, "authority_type": authority_type, "version": 1},
        )
        mapping_path = output_dir / f"newly_created_items_{authority_type}_{datetime.now():%Y%m%dT%H%M%S}_{uuid.uuid4().hex[:8]}.csv"
        mapping_file = mapping_path.open("x", encoding="utf-8", newline="")
        writer = csv.DictWriter(mapping_file, fieldnames=["term", "o:id"])
        writer.writeheader()
        mapping_file.flush()
        os.fsync(mapping_file.fileno())
        console.print(f"[dim]Durable mapping: {mapping_path}[/]")
    with (mapping_file if mapping_file is not None else nullcontext()), standard_progress(console) as progress:
        task = progress.add_task(
            "[cyan]Checking authority items...[/]" if guard.dry_run
            else "[cyan]Creating authority items...[/]",
            total=len(to_create),
        )
        for row in to_create:
            progress.advance(task)
            term = row["Unreconciled Value"].strip()
            if not term:
                outcomes["errors"] += 1
                continue
            payload = build_item_payload(term, authority_type, client.base_url)
            operation = fingerprint(payload)
            try:
                own = records_named(client, term, [target_set])
                others = {} if own else records_named(client, term, other_sets)
            except OmekaRequestError as exc:
                outcomes["errors"] += 1
                console.print(f"  [red]✗[/] Not checked, so not created: {term} ({exc})")
                continue
            if len(own) == 1:
                item_id = next(iter(own))
                outcomes["existing"] += 1
                console.print(f"  [green]✓[/] Already there: {term} → ID {item_id}")
            elif own or others:
                outcomes["to_review"] += 1
                named = ", ".join(map(str, sorted(own or others)))
                where = f"{len(own)} records of set {target_set}" if own else "another authority set"
                console.print(f"  [yellow]⚠[/] To review: {term} is the name of {named}, in {where}")
                continue
            elif guard.dry_run:
                outcomes["would_create"] += 1
                console.print(f"  [cyan]would create:[/] {term}")
                continue
            else:
                if state := journal.entries.get(operation):
                    raise ValueError(f"Unresolved prior creation of {term!r} ({state}); reconcile the journal before retrying")
                journal.mark(operation, "pending")
                result = client.create_item(payload)
                if not result:
                    outcomes["errors"] += 1
                    console.print(f"  [red]✗[/] Failed: {term}")
                    continue
                item_id = int(result["o:id"])
                outcomes["created"] += 1
                console.print(f"  [green]✓[/] Created: {term} → ID {item_id}")
            mapping.append({"term": term, "o:id": str(item_id)})
            if not guard.dry_run:
                journal.mark(operation, str(item_id))
                writer.writerow(mapping[-1])
                mapping_file.flush()
                os.fsync(mapping_file.fileno())
    return mapping, outcomes


def main() -> int:
    parser = argparse.ArgumentParser(description="Create new index items from reviewed unreconciled CSV")
    parser.add_argument("--input-csv", required=True, help="Path to reviewed unreconciled CSV with Action column")
    parser.add_argument(
        "--type", required=True,
        choices=list(AUTHORITY_TYPE_CONFIG.keys()),
        help="Authority type (determines item set, resource template, and class)",
    )
    add_write_guard_args(parser, default_backup_dir=Path(OUTPUT_DIR))
    args = parser.parse_args()
    configure_logging(logging.WARNING)
    guard = WriteGuard.from_args(args, default_backup_dir=Path(OUTPUT_DIR))

    type_config = AUTHORITY_TYPE_CONFIG[args.type]

    console.print(Panel(
        "[bold]Reference Indexing — Step 4[/bold]\n"
        "Batch-create new authority items in Omeka S",
        title="Create Index Items",
        border_style="cyan",
    ))

    client = OmekaClient.from_env()

    if not os.path.exists(args.input_csv):
        console.print(f"[red]✗[/] File not found: {args.input_csv}")
        return 1

    try:
        rows = read_reviewed_rows(args.input_csv)
    except (OSError, ValueError) as exc:
        console.print(f"[red]✗[/] {exc}")
        return 1

    to_create, to_skip = partition_by_action(rows)

    config_table = Table(title="Configuration", box=box.ROUNDED)
    config_table.add_column("Setting", style="dim")
    config_table.add_column("Value", style="green")
    config_table.add_row("Input file", os.path.basename(args.input_csv))
    config_table.add_row("Type", args.type)
    config_table.add_row("Target item set", str(type_config["item_set"]))
    config_table.add_row("Resource template", str(type_config["resource_template"]))
    config_table.add_row("Resource class", str(type_config["resource_class"]))
    config_table.add_row("Terms to create", str(len(to_create)))
    config_table.add_row("Terms to skip", str(len(to_skip)))
    config_table.add_row("No action specified", str(len(rows) - len(to_create) - len(to_skip)))
    console.print(config_table)
    console.print()

    if not to_create:
        console.print("[yellow]No terms marked 'create'. Nothing to do.[/]")
        return 0

    if not guard.confirm(
        console,
        action=f"Create {args.type} authority items",
        base_url=client.base_url,
        item_count=len(to_create),
        details=[f"Item set:      {type_config['item_set']}"],
        title="About to create Omeka items",
    ):
        return 1

    try:
        _, outcomes = create_authority_items(client, to_create, args.type, guard=guard)
    except ValueError as exc:
        console.print(f"[red]✗[/] Stopped: {exc}")
        return 1

    # Summary
    unsettled = outcomes["errors"] + outcomes["to_review"]
    console.print()
    summary = Table(title="Creation Summary", box=box.ROUNDED)
    summary.add_column("Metric", style="dim")
    summary.add_column("Count", justify="right")
    if guard.dry_run:
        summary.add_row("Would create", f"[cyan]{outcomes['would_create']}[/]")
    else:
        summary.add_row("Created", f"[green]{outcomes['created']}[/]")
    summary.add_row("Already there", f"[green]{outcomes['existing']}[/]")
    summary.add_row("To review", f"[yellow]{outcomes['to_review']}[/]" if outcomes["to_review"] else "[dim]0[/]")
    summary.add_row("Errors", f"[red]{outcomes['errors']}[/]" if outcomes["errors"] else "[dim]0[/]")
    summary.add_row("Skipped", f"[dim]{len(to_skip)}[/]")
    console.print(summary)

    console.print()
    if guard.dry_run:
        console.print(Panel(
            f"[cyan]Dry run — nothing was created.[/]\n\n"
            f"A live run would create [cyan]{outcomes['would_create']}[/] {args.type} "
            f"authority items in set {type_config['item_set']}",
            title="Step 4 Dry Run",
            border_style="cyan",
        ))
        return int(unsettled > 0)
    console.print(Panel(
        f"[green]✓[/] Created [cyan]{outcomes['created']}[/] new {args.type} authority items "
        f"in set {type_config['item_set']}",
        title="Step 4 Complete",
        border_style="green",
    ))
    return int(unsettled > 0)


if __name__ == "__main__":
    sys.exit(main())
