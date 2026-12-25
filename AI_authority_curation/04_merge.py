#!/usr/bin/env python3
"""
Merge approved duplicate authorities: repoint every link, keep the names.

Reads ``plan_merges.csv`` and, for each row whose ``approve`` is ``yes``, folds
the ``loser_id`` record into ``survivor_id`` (swap the two columns to merge the
other way):

1. Every item that links to the loser, through any property, is found: Omeka's
   property search takes "any property" when none is named. A search that fails
   or comes back short aborts that merge, because a half-finished scan reads
   exactly like "no more links".
2. Each linking item is PATCHed whole with the link pointed at the survivor, and
   no property may end up naming the survivor twice: a property that already
   links to the survivor keeps that link and drops the loser's, and a survivor
   link the item already held twice is reduced to one. Annotations on kept
   links are kept.
   A link to a place sits in ``dcterms:spatial`` and a link to any other kind
   in ``dcterms:subject``: on each repointed item, links to the survivor in the
   wrong one of the two move to the right one (``moved_property``).
3. The loser's names become ``dcterms:alternative`` values on the survivor,
   unless it already carries them; dates in parentheses are not names.
4. Every PATCHed item is fetched again and checked: no link to the loser, no
   property naming the survivor twice, no other value lost. Then the search is
   run again. Only a loser with no link left and no failed check is reported
   **safe to delete**. Deleting it is the curator's act, never this script's;
   the log also lists any field the loser holds that the survivor lacks, to
   copy by hand before deleting.

Identifiers are never touched: the survivor is PATCHed whole and keeps its
own, and the loser keeps its own until it is deleted. A record's ``iwac-``
identifier is its public URL, so the log names both (``survivor_iwac_id``,
``loser_iwac_id``): deleting the loser makes its URL a 404.

Only items are repointed. Item sets and media that link to the loser (a
newspaper's set names its country) are listed in the log and on screen, in a
dry run too, and the loser is not safe to delete until the curator has
repointed them: Omeka drops the links to a record it deletes.

Usage:
    python AI_authority_curation/04_merge.py --dry-run
    python AI_authority_curation/04_merge.py --run output/organisations_20261017T160000
"""
from __future__ import annotations

import argparse
import copy
import csv
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set
from urllib.parse import urlencode

from rich.console import Console

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.console_utils import count_table, standard_progress  # noqa: E402
from common.iwac_config import iwac_identifier, require_property_ids  # noqa: E402
from common.log_redaction import configure_logging  # noqa: E402
from common.omeka_client import OmekaClient  # noqa: E402
from common.omeka_text_updater import open_backup  # noqa: E402
from common.write_guard import WriteGuard, add_write_guard_args  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from curation_core import (  # noqa: E402
    TOPICAL_TERMS,
    kind_of,
    missing_alternatives,
    move_topical_links,
    repeated_links,
    repoint_links,
)
import decision_log  # noqa: E402

logger = logging.getLogger(__name__)
console = Console()
OUTPUT_DIR = Path(__file__).resolve().parent / "output"
APPROVED = {"yes", "y", "oui", "o"}


class ScanFailed(RuntimeError):
    pass


def newest_run(output_dir: Path) -> Optional[Path]:
    runs = sorted((p for p in output_dir.glob("*_*") if (p / "manifest.json").exists()),
                  key=lambda p: p.stat().st_mtime)
    return runs[-1] if runs else None


def value_count(item: Dict[str, Any]) -> int:
    return sum(len(v) for k, v in item.items()
               if ":" in k and not k.startswith("o:") and isinstance(v, list))


def _links_to(target: int) -> Dict[str, Any]:
    """The search for resources that link to *target*. No property named: any will do."""
    return {"property[0][property]": "", "property[0][type]": "res", "property[0][text]": target}


def linking_items(client: OmekaClient, target: int) -> Set[int]:
    """Every item that links to *target*, through any property."""
    try:
        expected = client.count_items(**_links_to(target))
        found = {int(item["o:id"]) for item in client.iter_items(**_links_to(target))}
    except Exception as exc:  # noqa: BLE001 - any failure aborts this merge
        raise ScanFailed(f"search for items linking to {target} failed: {exc}") from exc
    if len(found) != expected:
        raise ScanFailed(f"search for items linking to {target} returned {len(found)} of {expected}")
    return found


def linking_elsewhere(client: OmekaClient, target: int) -> List[str]:
    """The item sets and media that link to *target*, which this script leaves as they are."""
    found: List[str] = []
    for path, label in (("item_sets", "item set"), ("media", "media")):
        listed = client.get_resource(f"{client.base_url}/{path}?{urlencode({**_links_to(target), 'per_page': 100})}")
        if not isinstance(listed, list):
            raise ScanFailed(f"search for {path} linking to {target} failed")
        found += [f"{label} {resource['o:id']}" for resource in listed]
    return found


def alternative_value(name: str, property_id: int) -> Dict[str, Any]:
    return {"type": "literal", "property_id": property_id, "property_label": "Alternative Title",
            "is_public": True, "@value": name}


def merge_one(client: OmekaClient, survivor_id: int, loser_id: int, property_ids: Dict[str, int],
              guard: WriteGuard, sink) -> Dict[str, Any]:
    survivor, loser = client.get_item(survivor_id), client.get_item(loser_id)
    if not survivor or not loser:
        return {"status": "not_found"}
    links = linking_items(client, loser_id) - {loser_id}
    elsewhere = linking_elsewhere(client, loser_id)
    names = missing_alternatives(survivor, loser)
    extra_fields = sorted(k for k in loser if ":" in k and not k.startswith("o:")
                          and loser.get(k) and not survivor.get(k))

    kind = kind_of(survivor)
    report = {"linking_items": len(links), "retargeted": 0, "dropped": 0, "moved_property": 0,
              "alternatives_added": len(names),
              "survivor_iwac_id": iwac_identifier(survivor) or "",
              "loser_iwac_id": iwac_identifier(loser) or "",
              "loser_fields_survivor_lacks": " ".join(extra_fields),
              "links_to_repoint_by_hand": ", ".join(elsewhere), "check_failures": 0}
    # The survivor is visited even when it does not link to the loser: it
    # gains the loser's names.
    for item_id in sorted(links | {survivor_id}):
        item = client.get_item(item_id)
        if not item:
            report["check_failures"] += 1
            continue
        original = copy.deepcopy(item)
        retargeted, dropped = repoint_links(item, loser_id, survivor_id, client.base_url)
        moved = 0
        if kind and item_id != survivor_id:
            moved, merged_away = move_topical_links(item, survivor_id, kind, property_ids)
            dropped += merged_away
        added = 0
        if item_id == survivor_id and names:
            item.setdefault("dcterms:alternative", []).extend(
                alternative_value(n, property_ids["dcterms:alternative"]) for n in names)
            added = len(names)
        if not (retargeted or dropped or added or moved):
            continue
        report["moved_property"] += moved
        report["retargeted"] += retargeted
        report["dropped"] += dropped
        if guard.dry_run:
            continue
        if sink is not None:
            sink(original)
        if not client.update_item(item_id, item):
            report["check_failures"] += 1
            continue
        after = client.get_item(item_id) or {}
        still_linked = any(isinstance(v, dict) and v.get("value_resource_id") == loser_id
                           for k, vs in after.items() if isinstance(vs, list) for v in vs)
        twice = repeated_links(after, [survivor_id])
        if still_linked or twice or value_count(after) != value_count(original) - dropped + added:
            report["check_failures"] += 1

    if not guard.dry_run:
        remaining = linking_items(client, loser_id) - {loser_id}
        report["links_left_on_loser"] = len(remaining)
        if remaining:
            report["check_failures"] += 1
        report["safe_to_delete"] = "no" if report["check_failures"] or elsewhere else "yes"
    report["status"] = ("would_merge" if guard.dry_run else
                        "merged, verified" if not report["check_failures"] else "merged, CHECK FAILED")
    return report


def main(argv: Optional[List[str]] = None) -> int:
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, help="Run folder (default: newest)")
    add_write_guard_args(parser)
    args = parser.parse_args(argv)

    run_dir = args.run or newest_run(OUTPUT_DIR)
    plan = run_dir / "plan_merges.csv" if run_dir else None
    if plan is None or not plan.exists():
        console.print("[red]No plan_merges.csv found.[/]")
        return 1
    with plan.open(encoding="utf-8-sig", newline="") as handle:
        rows = [r for r in csv.DictReader(handle) if (r.get("approve") or "").strip().lower() in APPROVED]
    for row in [r for r in rows if r["status"] == "invalid"]:
        console.print(f"[yellow]Skipping {row['survivor_id']}/{row['loser_id']}: approved but invalid[/]")
    rows = [r for r in rows if r["status"] != "invalid"]
    rows = decision_log.keep_unrefused("plan_merges", rows, decision_log.load(), console)
    for row in [r for r in rows if r["status"] == "rejected"]:
        console.print(f"[yellow]{row['survivor_id']}/{row['loser_id']}: the reviewer judged these "
                      "two different entities; merging on your approval.[/]")
    losers = [int(r["loser_id"]) for r in rows]
    survivors = {int(r["survivor_id"]) for r in rows}
    clash = sorted(set(losers) & survivors) or sorted({x for x in losers if losers.count(x) > 1})
    if clash:
        console.print(f"[red]Records both kept and merged away, or merged twice: {clash}. "
                      "Chain merges one run at a time.[/]")
        return 1
    if not rows:
        console.print("Nothing approved to merge.")
        decision_log.record_refusals([plan], f"output/{run_dir.name}", console, dry_run=args.dry_run)
        return 0

    guard = WriteGuard.from_args(args, default_backup_dir=run_dir / "backups")
    client = OmekaClient.from_env()
    try:
        property_ids = require_property_ids(client, ("dcterms:alternative", *TOPICAL_TERMS))
    except LookupError as exc:
        console.print(f"[red]{exc}[/]")
        return 1
    if not guard.confirm(console, action="Merge duplicate authorities (repoint links, keep names)",
                         base_url=client.base_url, item_count=len(rows),
                         details=["Losers are left in place for you to delete by hand."],
                         title="About to merge in Omeka"):
        return 1

    results: List[Dict[str, Any]] = []
    with open_backup(guard.backup_dir if guard.backup_enabled else None,
                     label="authority_merge", dry_run=guard.dry_run) as sink, \
            standard_progress(console) as progress:
        task = progress.add_task("[cyan]Merging…", total=len(rows))
        for row in rows:
            survivor_id, loser_id = int(row["survivor_id"]), int(row["loser_id"])
            try:
                report = merge_one(client, survivor_id, loser_id, property_ids, guard, sink)
            except ScanFailed as exc:
                report = {"status": f"aborted: {exc}"}
            results.append({"survivor_id": survivor_id, "loser_id": loser_id, **report})
            progress.advance(task)

    columns = ["survivor_id", "loser_id", "status", "safe_to_delete", "linking_items", "retargeted",
               "dropped", "moved_property", "alternatives_added", "links_left_on_loser",
               "links_to_repoint_by_hand", "check_failures",
               "loser_fields_survivor_lacks", "survivor_iwac_id", "loser_iwac_id"]
    log_path = run_dir / f"merged_{'dryrun_' if guard.dry_run else ''}{datetime.now():%Y%m%dT%H%M%S}.csv"
    with log_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)
    tally: Dict[str, int] = {}
    for result in results:
        tally[result["status"]] = tally.get(result["status"], 0) + 1
    console.print(count_table(sorted(tally.items()), title=guard.mode_label))
    if not guard.dry_run:
        safe = [r["loser_id"] for r in results if r.get("safe_to_delete") == "yes"]
        unsafe = [r["loser_id"] for r in results if r.get("safe_to_delete") == "no"]
        if safe:
            console.print(f"[green]Safe to delete by hand (nothing links to them any more): {safe}[/]")
        if unsafe:
            console.print(f"[red]Do NOT delete yet: links are left or a check failed for {unsafe}. "
                          "See the log.[/]")
    for r in results:
        if r.get("links_to_repoint_by_hand"):
            console.print(f"[yellow]{r['loser_id']} is also linked from {r['links_to_repoint_by_hand']}. "
                          f"Point those at {r['survivor_id']} by hand before deleting it.[/]")
    named = [f"{r['loser_id']} ({r['loser_iwac_id']})" for r in results if r.get("loser_iwac_id")]
    if named:
        console.print(f"[yellow]Public URLs that stop resolving once the loser is deleted: "
                      f"{', '.join(named)}. Swap survivor and loser if the loser's is the one cited.[/]")
    console.print(f"Log: [cyan]{log_path}[/]")
    if not guard.dry_run:
        source = f"output/{run_dir.name}"
        titles = {(int(r["survivor_id"]), int(r["loser_id"])): (r.get("survivor_title") or "",
                                                                  r.get("loser_title") or "") for r in rows}
        done = []
        for r in results:
            if r["status"] != "merged, verified":
                continue
            pair = (r["survivor_id"], r["loser_id"])
            survivor_title, loser_title = titles.get(pair, ("", ""))
            done.append(decision_log.Decision(decision_log.today(), "merge", pair, loser_title, "done",
                                              "curator via plan", f"{loser_title} merged into {survivor_title}",
                                              source))
            left = r["links_to_repoint_by_hand"]
            done.append(decision_log.Decision(
                decision_log.today(), "delete", (pair[1],), loser_title, "pending", "curator",
                f"merged loser; first point {left} at {pair[0]}" if left else "merged loser, no links left",
                source))
        recorded = decision_log.append(done + decision_log.refusals_from_plan(plan, source))
        if recorded:
            console.print(f"{recorded} decision(s) recorded in decisions.csv; deletions left to you: "
                          "decision_log.py pending")
    return 0 if all(str(r["status"]) in ("would_merge", "merged, verified") for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
