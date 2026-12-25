"""What the authority write steps check before they write or call a record deletable."""

import copy
import csv
import importlib.util
import json
import sys
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

from common.iwac_config import require_property_ids
from common.omeka_client import OmekaRequestError
from common.write_guard import WriteGuard

_ROOT = Path(__file__).resolve().parent.parent


def _load(relative):
    path = _ROOT / relative
    name = "authority_writes_" + path.stem.replace("-", "_")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


merge = _load("AI_authority_curation/04_merge.py")
create = _load("AI_reference_indexing/04_create_index_items.py")

PROPERTIES = {"dcterms:subject": 3, "dcterms:spatial": 40, "dcterms:alternative": 17}


def link(rid, pid=3):
    return {"type": "resource:item", "property_id": pid, "value_resource_id": rid}


def record(rid, title, item_set=854, **values):
    return {"o:id": rid, "o:title": title, "o:item_set": [{"o:id": item_set}],
            "dcterms:title": [{"type": "literal", "property_id": 1, "@value": title}],
            **{term.replace("_", ":", 1): v for term, v in values.items()}}


class FakeOmeka:
    """Items and item sets in memory, answering the "links to" search as Omeka does."""

    base_url = "https://omeka.test/api"

    def __init__(self, items, item_sets=(), property_ids=PROPERTIES):
        self.items = {item["o:id"]: item for item in items}
        self.item_sets = list(item_sets)
        self.property_ids = property_ids
        self.patched = []

    def get_property_id(self, term):
        return self.property_ids.get(term)

    def get_item(self, item_id):
        return copy.deepcopy(self.items.get(item_id))

    def update_item(self, item_id, data):
        self.patched.append(item_id)
        self.items[item_id] = copy.deepcopy(data)
        return True

    @staticmethod
    def _linking(resources, target):
        return [r for r in resources if any(
            isinstance(v, dict) and v.get("value_resource_id") == target
            for values in r.values() if isinstance(values, list) for v in values)]

    def _search(self, query):
        assert (query["property[0][property]"], query["property[0][type]"]) == ("", "res")
        return self._linking(self.items.values(), int(query["property[0][text]"]))

    def count_items(self, **query):
        return len(self._search(query))

    def iter_items(self, **query):
        return iter(copy.deepcopy(self._search(query)))

    def get_resource(self, url):
        parts = urlsplit(url)
        query = parse_qs(parts.query, keep_blank_values=True)
        assert query["property[0][property]"] == [""]
        target = int(query["property[0][text]"][0])
        return self._linking(self.item_sets, target) if parts.path.endswith("/item_sets") else []


@pytest.fixture
def merge_run(tmp_path, monkeypatch):
    """A run folder with one approved merge: 2 (Alfa) into 1 (Alpha)."""
    monkeypatch.setattr(merge.decision_log, "REGISTRY", tmp_path / "decisions.csv")
    run = tmp_path / "run"
    run.mkdir()
    (run / "plan_merges.csv").write_text(
        "approve,status,survivor_id,loser_id,survivor_title,loser_title\nyes,ready,1,2,Alpha,Alfa\n",
        encoding="utf-8-sig")

    def go(client, *argv):
        monkeypatch.setattr(merge.OmekaClient, "from_env", staticmethod(lambda: client))
        status = merge.main(["--run", str(run), *argv])
        (log,) = run.glob("merged_dryrun_*.csv" if "--dry-run" in argv else "merged_2*.csv")
        with log.open(encoding="utf-8", newline="") as handle:
            (row,) = csv.DictReader(handle)
        return status, row

    return go


# --- property ids --------------------------------------------------------------

def test_every_term_that_does_not_resolve_is_named():
    client = FakeOmeka([])
    assert require_property_ids(client, ["dcterms:subject"]) == {"dcterms:subject": 3}
    with pytest.raises(LookupError, match="dcterms:date, foaf:birthday"):
        require_property_ids(client, ["dcterms:date", "dcterms:subject", "foaf:birthday"])


@pytest.mark.parametrize("script, plan, header, row", [
    ("03_apply.py", "plan_descriptions.csv",
     "approve,status,authority_id,description_fr,description_en,draft_fr,draft_en,model",
     "yes,ready,1,Une association.,,Une association.,,"),
    ("04_merge.py", "plan_merges.csv", "approve,status,survivor_id,loser_id", "yes,ready,1,2"),
    ("05_sort.py", "plan_sort.csv", "approve,status,authority_id,target", "yes,ready,1,persons"),
    ("07_create.py", "plan_create.csv", "approve,status,kind,title,alternatives,description_fr",
     "yes,ready,persons,Alpha,,"),
])
def test_a_failed_property_lookup_stops_the_run_before_any_write(tmp_path, monkeypatch, script, plan, header, row):
    """Omeka drops a value whose property is null, and answers 200."""
    module = _load(f"AI_authority_curation/{script}")
    (tmp_path / plan).write_text(f"{header}\n{row}\n", encoding="utf-8-sig")
    client = FakeOmeka([record(1, "Alpha"), record(2, "Alfa")], property_ids={})
    monkeypatch.setattr(module.OmekaClient, "from_env", staticmethod(lambda: client))
    monkeypatch.setattr(module.WriteGuard, "confirm", lambda *a, **k: pytest.fail("asked for confirmation"))
    try:
        assert module.main(["--run", str(tmp_path)]) == 1
    except LookupError as exc:
        assert "Could not resolve" in str(exc)
    assert client.patched == []


# --- merging -------------------------------------------------------------------

def test_a_merge_finds_links_through_any_property_and_clears_the_loser(merge_run):
    client = FakeOmeka([record(1, "Alpha"), record(2, "Alfa"),
                        record(10, "Article", 5, dcterms_subject=[link(2)]),
                        record(11, "Book", 5, dcterms_publisher=[link(2, 5)])])
    status, log = merge_run(client, "--yes")
    assert status == 0
    assert client.items[10]["dcterms:subject"][0]["value_resource_id"] == 1
    assert client.items[11]["dcterms:publisher"][0]["value_resource_id"] == 1
    assert [v["@value"] for v in client.items[1]["dcterms:alternative"]] == ["Alfa"]
    assert (log["status"], log["linking_items"], log["safe_to_delete"]) == ("merged, verified", "2", "yes")
    assert log["links_to_repoint_by_hand"] == ""
    (deletion,) = merge.decision_log.pending(merge.decision_log.load())
    assert deletion.records == (2,) and deletion.note == "merged loser, no links left"


def test_a_loser_an_item_set_still_links_to_is_not_deletable(merge_run, capsys):
    """Omeka deletes the values that point at a deleted record, a newspaper's country included."""
    newspaper = {"o:id": 900, "dcterms:spatial": [link(2, 40)]}
    client = FakeOmeka([record(1, "Alpha"), record(2, "Alfa")], item_sets=[newspaper])

    status, log = merge_run(client, "--dry-run")
    assert status == 0 and client.patched == []
    assert log["links_to_repoint_by_hand"] == "item set 900"

    status, log = merge_run(client, "--yes")
    assert (status, log["status"], log["safe_to_delete"]) == (0, "merged, verified", "no")
    assert "item set 900" in " ".join(capsys.readouterr().out.split())
    (deletion,) = merge.decision_log.pending(merge.decision_log.load())
    assert deletion.note == "merged loser; first point item set 900 at 1"


@pytest.mark.parametrize("fault", ["short", "error", "item_sets"])
def test_an_incomplete_search_aborts_the_merge(merge_run, monkeypatch, fault):
    client = FakeOmeka([record(1, "Alpha"), record(2, "Alfa"), record(10, "Article", 5, dcterms_subject=[link(2)])])
    if fault == "short":
        monkeypatch.setattr(client, "iter_items", lambda **query: iter([]))
    elif fault == "error":
        def refuse(**query):
            raise OmekaRequestError("503")
        monkeypatch.setattr(client, "count_items", refuse)
    else:
        monkeypatch.setattr(client, "get_resource", lambda url: None)
    status, log = merge_run(client, "--yes")
    assert status == 1 and log["status"].startswith("aborted") and client.patched == []


# --- the registry and the plans ------------------------------------------------

def test_a_registry_saved_by_excel_is_still_read(tmp_path):
    registry = tmp_path / "decisions.csv"
    registry.write_text("date,action,records,value,status,decided_by,note,source\n"
                        "2026-10-21,merge,1 2,Alfa,rejected,curator,,\n", encoding="utf-8-sig")
    (decision,) = merge.decision_log.load(registry)
    assert decision.records == (1, 2)


def test_plan_rows_link_to_the_records_they_name():
    plan = _load("AI_authority_curation/06_ner_plan.py")
    rows = [{"authority_id": 7}, {"record_a": 8, "record_b": 9}, {"title": "new"}]
    plan.add_page_urls(rows, "https://omeka.test/api")
    page = "https://omeka.test/afrique_ouest/item/"
    assert rows == [{"authority_id": 7, "url": page + "7"},
                    {"record_a": 8, "record_b": 9, "url_a": page + "8", "url_b": page + "9"}, {"title": "new"}]


# --- creating records from reviewed terms --------------------------------------

class NameSearch(FakeOmeka):
    """Answers a title or alternative search, scoped to item sets."""

    def __init__(self, items):
        super().__init__(items)
        self.created = []

    def search_items_by_property(self, property_id, value, per_page=1, **params):
        if value == "Panne":
            raise OmekaRequestError("503")
        term = {1: "dcterms:title", 17: "dcterms:alternative"}[property_id]
        return [i for i in self.items.values()
                if i["o:item_set"][0]["o:id"] in params["item_set_id[]"]
                and any(v["@value"] == value for v in i.get(term, []))]

    def create_item(self, payload):
        self.created.append(payload["dcterms:title"][0]["@value"])
        return {"o:id": 1000 + len(self.created)}


@pytest.mark.parametrize("dry_run", [True, False])
def test_a_term_that_already_has_a_record_is_never_created(tmp_path, monkeypatch, dry_run):
    monkeypatch.setattr(create, "OUTPUT_DIR", str(tmp_path))
    alias = [{"type": "literal", "property_id": 17, "@value": "Aïd"}]
    client = NameSearch([
        record(20, "Aïd el-Fitr", 1, dcterms_alternative=alias),
        record(21, "Sahel", 268), record(22, "Ébauche", 12826),
        record(23, "Foi", 1), record(24, "Foi", 1),
    ])
    rows = [{"Unreconciled Value": term} for term in ("Aïd", "Sahel", "Ébauche", "Foi", "Panne", "Zakat")]
    mapping, outcomes = create.create_authority_items(client, rows, "subject", guard=WriteGuard(dry_run=dry_run))

    new = "would_create" if dry_run else "created"
    assert outcomes == {"existing": 1, "to_review": 3, "errors": 1, new: 1}
    assert client.created == ([] if dry_run else ["Zakat"])
    expected = [{"term": "Aïd", "o:id": "20"}] + ([] if dry_run else [{"term": "Zakat", "o:id": "1001"}])
    assert mapping == expected
    if dry_run:
        assert list(tmp_path.iterdir()) == []
    else:
        with next(tmp_path.glob("newly_created_items_*.csv")).open(encoding="utf-8", newline="") as handle:
            assert list(csv.DictReader(handle)) == expected


def test_the_creation_step_reads_excel_files_and_reports_what_is_unsettled(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(create, "OUTPUT_DIR", str(tmp_path / "out"))
    client = NameSearch([record(21, "Sahel", 268)])
    monkeypatch.setattr(create.OmekaClient, "from_env", staticmethod(lambda: client))
    reviewed = tmp_path / "reviewed.csv"

    def run(term, *argv):
        reviewed.write_text(f"Unreconciled Value,Count,Action\n{term},3,create\n", encoding="utf-8-sig")
        monkeypatch.setattr(sys, "argv", ["04", "--input-csv", str(reviewed), "--type", "subject", *argv])
        return create.main()

    assert run("Zakat", "--dry-run") == 0
    assert run("Sahel", "--dry-run") == 1
    assert run("Zakat", "--yes") == 0 and client.created == ["Zakat"]

    # A creation whose result never came back stops the run, without a traceback.
    client.create_item = lambda payload: None
    assert run("Hadj", "--yes") == 1
    assert "pending" in json.loads(next((tmp_path / "out").glob("authority_*.json")).read_text(encoding="utf-8"))["entries"].values()
    capsys.readouterr()
    assert run("Hadj", "--yes") == 1
    assert "Unresolved prior creation" in " ".join(capsys.readouterr().out.split())
