"""A merge must leave every ``iwac-`` identifier where it was: it is the record's public URL."""

import copy
import importlib.util
import sys
from pathlib import Path

PIPELINE = Path(__file__).resolve().parent.parent / "AI_authority_curation"
sys.path.insert(0, str(PIPELINE))

from common.write_guard import WriteGuard  # noqa: E402

BASE = "https://islam.zmo.de/api"


def _load(filename):
    spec = importlib.util.spec_from_file_location(filename.replace(".py", ""), PIPELINE / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def identifiers(*values):
    return [{"type": "uri", "property_id": 10, "@id": "https://www.wikidata.org/wiki/Q1515", "is_public": True}] + [
        {"type": "literal", "property_id": 10, "@value": v, "is_public": True} for v in values]


def link(rid):
    return {"type": "resource:item", "property_id": 3, "value_resource_id": rid, "@id": f"{BASE}/items/{rid}"}


class FakeClient:
    base_url = BASE

    def __init__(self, items):
        self.items = items
        self.patched = {}

    def get_item(self, item_id):
        return copy.deepcopy(self.items.get(item_id))

    def iter_items(self, **query):
        target = query["property[0][text]"]
        return ({"o:id": i} for i, item in self.items.items()
                if any(v.get("value_resource_id") == target for v in item.get("dcterms:subject", [])))

    def count_items(self, **query):
        return len(list(self.iter_items(**query)))

    def get_resource(self, url):
        return []  # no item set or media links to it

    def update_item(self, item_id, payload):
        self.patched[item_id] = copy.deepcopy(payload)
        self.items[item_id] = copy.deepcopy(payload)
        return True


def test_merge_keeps_both_identifiers_and_reports_the_url_that_dies():
    merge = _load("04_merge.py")
    survivor = {"o:id": 1, "o:title": "Alpha", "dcterms:title": [{"@value": "Alpha"}],
                "dcterms:identifier": identifiers("iwac-index-0000001")}
    loser = {"o:id": 2, "o:title": "Alfa", "dcterms:title": [{"@value": "Alfa"}],
             "dcterms:identifier": identifiers("iwac-index-0000002")}
    article = {"o:id": 3, "o:title": "Article", "dcterms:subject": [link(2)]}
    client = FakeClient({1: survivor, 2: loser, 3: article})

    report = merge.merge_one(client, 1, 2, {"dcterms:alternative": 17, "dcterms:subject": 3, "dcterms:spatial": 40},
                             WriteGuard(dry_run=False, assume_yes=True), None)

    assert report["survivor_iwac_id"] == "iwac-index-0000001"
    assert report["loser_iwac_id"] == "iwac-index-0000002"
    assert report["status"] == "merged, verified"
    assert 2 not in client.patched, "the loser is never written"
    assert client.patched[1]["dcterms:identifier"] == survivor["dcterms:identifier"]
    assert client.patched[3]["dcterms:subject"][0]["value_resource_id"] == 1
