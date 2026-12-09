import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("support_check", ROOT / "AI_ocr_multiview" / "support_check.py")
support_check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(support_check)

PAGES = """[Colonne 1]
A l'origine de cette disc[…]
de, l'opposition entre le Cons[…]
[Colonne 2]
[…]teurs. Cet état de fait provo-
que le courroux d'une partie de la
communauté musul
mane
"""


def test_line_breaks_are_undone_but_cuts_are_not_bridged():
    vouched = support_check.supported_words(PAGES)
    assert "provoque" in vouched
    assert "musulmane" in vouched
    assert "discteurs" not in vouched
    assert "colonne" not in vouched


def test_a_word_bridging_a_gap_is_reported():
    merged = "A l'origine de cette discorde […] Cet état de fait provoque le courroux d'une partie de la communauté musulmane"
    report = support_check.check(merged, [PAGES])
    assert report.unsupported == {"discorde": 1}
    assert report.gaps == 1


def test_a_faithful_merge_reports_nothing_unsupported():
    merged = "A l'origine de cette disc […] teurs. Cet état de fait provoque le courroux."
    report = support_check.check(merged, [PAGES])
    assert report.unsupported_count == 0
    assert "opposition" in report.dropped
