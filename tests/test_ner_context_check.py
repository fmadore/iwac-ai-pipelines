"""AI_NER/02b: the context check may only choose among the ids it was offered."""

import csv
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

from common.reconciliation import build_authority_dict
from common.reconciliation_cli import AuthorityDicts

_ROOT = Path(__file__).resolve().parent.parent


def _load():
    spec = importlib.util.spec_from_file_location("ner_context_check", _ROOT / "AI_NER" / "02b_context_check.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


check = _load()


class FakeClient:
    def __init__(self, items_by_set):
        self.items_by_set = items_by_set

    def get_items(self, item_set_id):
        return self.items_by_set.get(int(item_set_id), [])


def _item(item_id, title, *alternatives):
    data = {"o:id": item_id, "dcterms:title": [{"@value": title}]}
    if alternatives:
        data["dcterms:alternative"] = [{"@value": a} for a in alternatives]
    return data


def _dicts():
    places = FakeClient({268: [_item(444, "Université de Ouagadougou"), _item(14061, "Yirgou")]})
    subjects = FakeClient({266: [_item(1, "Abdoulaye Ouédraogo"), _item(2, "Abdoulaye Ouédraogo")],
                           854: [_item(579, "Commission Nationale d'Organisation du Pèlerinage (Burkina Faso)")]})
    spatial = build_authority_dict(places, ["268"])
    subject = build_authority_dict(subjects, ["266", "854"], country="Burkina Faso")
    return AuthorityDicts(*spatial, *subject)


def test_entries_follow_step_02_including_redirects_and_ambiguity():
    row = {"Spatial AI": "Yirgou|Mars", "Subject AI": "Abdoulaye Ouédraogo|Université de Ouagadougou|"
           "Commission Nationale d'Organisation du Pèlerinage|CNOP"}
    entries = check.article_entries(row, _dicts(), {"place": {}, "subject": {"cnop": [579, 753, 654, 1]}})
    got = [(e.term, e.where, e.status, e.candidates) for e in entries]
    assert got == [
        ("Yirgou", "place", "match", [14061]),
        ("Abdoulaye Ouédraogo", "subject", "ambiguous", [1, 2]),
        ("Université de Ouagadougou", "place", "match", [444]),
        ("Commission Nationale d'Organisation du Pèlerinage", "subject", "match", [579]),
        ("CNOP", "subject", "approximate", [579, 753, 654]),
    ]


def test_approximate_candidates_stay_in_their_own_field(tmp_path):
    """A place term is never offered a subject record, nor the reverse."""
    base = tmp_path / "run"
    header = "Unreconciled Value,Item ID\n"
    (tmp_path / "run_potential_reconciliation_subject_and_topic.csv").write_text(
        header + "Kano,9999\n", encoding="utf-8")
    (tmp_path / "run_potential_reconciliation_spatial.csv").write_text(
        header + "Tidjaniya,8888\n", encoding="utf-8")
    approximate = check.load_approximate(base)
    assert approximate == {"place": {"tidjaniya": [8888]}, "subject": {"kano": [9999]}}

    entries = check.article_entries({"Spatial AI": "Kano", "Subject AI": "Tidjaniya"}, _dicts(), approximate)
    assert entries == []


def test_choices_outside_the_candidates_are_refused():
    entries = [check.Entry(1, "Yirgou", "place", "match", [14061]),
               check.Entry(2, "Abdoulaye Ouédraogo", "subject", "ambiguous", [1, 2]),
               check.Entry(3, "CNOP", "subject", "approximate", [579]),
               check.Entry(4, "AIB", "subject", "match", [99])]
    decisions = [check.EntryDecision(n=1, choice=13757, reason="the clashes"),
                 check.EntryDecision(n=2, choice=2, reason="the imam of the text"),
                 check.EntryDecision(n=4, choice=None, reason="byline")]
    outcomes = check.apply_decisions(entries, decisions)
    assert [(o["choice"], o["change"]) for o in outcomes] == [
        (14061, "keep"), (2, "add"), (None, "none"), (None, "drop")]
    assert outcomes[0]["reason"].startswith("refused id 13757")
    assert outcomes[2]["reason"] == "no decision returned"
    assert check.checked_ids(outcomes) == {"place": [14061], "subject": [2]}


def test_checked_file_keeps_the_provenance_of_the_ner_run(tmp_path):
    from common.omeka_link_updater import provenance_model_key
    source = tmp_path / "country_x_processed_claude_haiku_5_5.csv"
    source.write_text("o:id\n", encoding="utf-8")
    (tmp_path / (source.name + ".checkpoint.json")).write_text(json.dumps(
        {"version": 1, "context": {"model_key": "claude-haiku-5-5"}, "entries": {}}), encoding="utf-8")
    for suffix in ("_checked", "_checked_sample"):
        checked = tmp_path / f"country_x_processed_claude_haiku_5_5_reconciled{suffix}.csv"
        assert provenance_model_key(checked) == "claude-haiku-5-5"


def test_a_re_described_candidate_changes_the_request_that_keys_reuse():
    """The journal key hashes the request itself, so new evidence is re-checked."""
    entry = check.Entry(n=1, term="Yirgou", where="place", status="match", candidates=[14061])
    row = {"o:id": "7", "Title": "T", "bibo:content": "texte"}
    before = check.user_prompt(row, "Burkina Faso", [entry], {14061: {"title": "Yirgou", "description": "village"}})
    after = check.user_prompt(row, "Burkina Faso", [entry], {14061: {"title": "Yirgou", "description": "commune"}})
    assert before != after


def test_a_pilot_has_its_own_file_and_its_decisions_are_reused(tmp_path, monkeypatch):
    reconciled = tmp_path / "run_reconciled.csv"
    reconciled.write_text(
        "o:id,Title,bibo:content,Spatial AI,Subject AI,Spatial AI Reconciled ID,Subject AI Reconciled ID\n"
        "1,A,texte,Yirgou,,14061,\n2,B,texte,Yirgou,,14061,\n", encoding="utf-8")
    asked = []

    class FakeLLM:
        usage = SimpleNamespace(requests=0)

        def generate_structured(self, prompt, request, schema):
            asked.append(json.loads(request)["article"]["id"])
            return check.ArticleDecisions(decisions=[check.EntryDecision(n=1, choice=None, reason="byline")])

    monkeypatch.setattr(check.OmekaClient, "from_env",
                        staticmethod(lambda: SimpleNamespace(get_items_by_ids=lambda ids: {})))
    monkeypatch.setattr(check, "build_dictionaries", lambda *a, **k: _dicts())
    monkeypatch.setattr(check, "build_llm_client", lambda *a, **k: FakeLLM())

    def ids(name):
        with (tmp_path / name).open(encoding="utf-8", newline="") as handle:
            return [row["o:id"] for row in csv.DictReader(handle)]

    args = ["--input", str(reconciled), "--model", "claude-haiku-5-5"]
    assert check.main([*args, "--limit", "1"]) == 0
    sample = ids("run_reconciled_checked_sample.csv")
    assert len(sample) == 1 and not (tmp_path / "run_reconciled_checked.csv").exists()

    assert check.main(args) == 0
    assert ids("run_reconciled_checked.csv") == ids("run_context_decisions.csv") == ["1", "2"]
    assert ids("run_reconciled_checked_sample.csv") == sample
    assert sorted(asked) == ["1", "2"]
