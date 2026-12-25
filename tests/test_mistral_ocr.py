"""Tests for the shared Mistral Document AI helpers.

The block classifier is the part worth pinning down: it decides what reaches
``bibo:content``, and its rules were derived from two real IWAC documents whose
layouts disagree. In a 2009 Cahiers du CERLESHS article the footnotes came back
labelled ``footer``; in a 1992 Ouagadougou thesis the same apparatus came back
as ``references``. A classifier that trusted either label alone would have
silently dropped the notes from one of the two.
"""

import pytest
import re
from pathlib import Path

from common.mistral_ocr import (
    MISTRAL_OCR_MODEL,
    ClassifiedBlock,
    classify_blocks,
    find_running_furniture,
    is_page_number,
    markdown_to_plain_text,
    render_plain_text,
)


def block(btype, content, *, y=100):
    return {
        "type": btype,
        "content": content,
        "top_left_x": 10,
        "top_left_y": y,
        "bottom_right_x": 500,
        "bottom_right_y": y + 20,
    }


def page(index, blocks):
    return {"index": index, "blocks": blocks}


# --- the pinned model id ---------------------------------------------------


def test_model_id_is_pinned_not_a_rolling_alias():
    """``mistral-ocr-latest`` resolves to 4.1 today and to something else later.

    Whatever ran is stamped into an ``iwac:ocrModel`` annotation, so the id has
    to name a release. Same reasoning that retired ``gemini-flash-latest``.
    """
    assert MISTRAL_OCR_MODEL == "mistral-ocr-4-1"
    assert "latest" not in MISTRAL_OCR_MODEL


# --- markdown normalisation ------------------------------------------------


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("## Résumé", "Résumé"),
        ("**gras**", "gras"),
        ("![img-0.jpeg](img-0.jpeg)", ""),
        ("[Triaud](http://x.org)", "Triaud"),
        ("<https://islam.zmo.de>", "https://islam.zmo.de"),
        ("> citation", "citation"),
        ("---", ""),
    ],
)
def test_markdown_syntax_is_stripped(raw, expected):
    assert markdown_to_plain_text(raw) == expected


def test_inline_latex_becomes_unicode_superscripts():
    """Footnote markers arrive as ``$^{7}$`` and must match the ¹ ² ³ elsewhere."""
    assert markdown_to_plain_text("texte$^{7}$") == "texte⁷"
    assert markdown_to_plain_text("XX$^{e}$ siècle") == "XXᵉ siècle"


def test_markdown_table_becomes_tab_separated():
    md = "| Nom | Date |\n| --- | --- |\n| DIPAMA | 2008 |"
    assert markdown_to_plain_text(md) == "Nom\tDate\nDIPAMA\t2008"


def test_html_table_becomes_tab_separated():
    """``table_format='html'`` is requested, so HTML has to survive the pass."""
    html = "<table><tr><th>Nom</th><th>Date</th></tr><tr><td>DIPAMA</td><td>2008</td></tr></table>"
    assert markdown_to_plain_text(html) == "Nom\tDate\nDIPAMA\t2008"


def test_html_table_cells_keep_their_words_and_characters():
    """Every space inside a cell used to become a tab, so one cell read as several."""
    html = ("<table><tr><td>Ouagadougou (Burkina Faso)</td><td>12 500 &amp; 3</td></tr>"
            "<tr><td>Pèlerins\n  du Hadj<br/>1990</td><td>1&nbsp;200</td></tr></table>")
    assert markdown_to_plain_text(html) == (
        "Ouagadougou (Burkina Faso)\t12 500 & 3\nPèlerins du Hadj 1990\t1 200"
    )


@pytest.mark.parametrize("table", [
    "<table><tr><th></th><th>1990</th><th>1991</th></tr><tr><td>Imams</td><td>3</td><td>4</td></tr></table>",
    "|| 1990 | 1991 |\n| --- | --- | --- |\n| Imams | 3 | 4 |",
])
def test_an_empty_first_cell_keeps_its_column(table):
    assert markdown_to_plain_text(table) == "\t1990\t1991\nImams\t3\t4"


def test_a_table_caption_is_a_line_of_its_own():
    html = "Avant\n\n<table><caption>Tableau 1</caption><tr><td>a</td><td>b</td></tr></table>"
    assert markdown_to_plain_text(html) == "Avant\n\nTableau 1\na\tb"


@pytest.mark.parametrize("raw,expected", [
    ("R&amp;D &lt;sic&gt; &#233;t&#xe9;", "R&D <sic> été"),
    ("http://x.org/?id=1&copy=2&section=3", "http://x.org/?id=1&copy=2&section=3"),
    ("&inconnu; &amp;lt;", "&inconnu; &lt;"),
])
def test_entities_are_decoded_once_and_only_when_complete(raw, expected):
    assert markdown_to_plain_text(raw) == expected


def test_empty_input_is_empty_output():
    assert markdown_to_plain_text("") == ""
    assert markdown_to_plain_text(None) == ""


# --- page furniture --------------------------------------------------------


@pytest.mark.parametrize("text", ["2", "- 12 -", "[iv]", "  33  ", "xiv", "XII", "lxxxix", "- ٣٤ -"])
def test_folio_numbers_are_recognised(text):
    assert is_page_number(text)


@pytest.mark.parametrize("text", ["Id.", "² Id.", "Ibid.", "Dim.", "Dix", "dix", "Mil", "MM.", "C.", "D.", "il", "12m"])
def test_short_words_of_roman_letters_are_not_folio_numbers(text):
    assert not is_page_number(text)


@pytest.mark.parametrize(
    "text",
    [
        "² Pour mieux cerner les contours du réformisme islamique cf. Triaud",
        "CAHIERS DU CERLESHS TOME XXIV",
        "",
    ],
)
def test_substantive_text_is_not_a_folio_number(text):
    assert not is_page_number(text)


def test_running_head_is_detected_by_repetition_not_position():
    pages = [page(i, [block("header", "Le wahhabisme au Burkina Faso")]) for i in range(10)]
    assert find_running_furniture(pages)


def test_a_footnote_is_never_running_furniture():
    """Footnotes differ page to page, so repetition can never catch them."""
    pages = [page(i, [block("footer", f"note {i} sur Triaud")]) for i in range(10)]
    assert find_running_furniture(pages) == set()


def test_numbered_boilerplate_notes_survive():
    """Notes differing only by a page number must not collapse onto one key.

    Folding digits for the sake of matching "Titre — 12" to "Titre — 13" would
    also match "Ibid., p. 12" to "Ibid., p. 45", and a thesis citing that way
    would lose every one of those notes.
    """
    pages = [page(i, [block("footer", f"Ibid., p. {i * 7}")]) for i in range(10)]
    assert find_running_furniture(pages) == set()
    roles = {b.role for b in classify_blocks(pages) if b.type == "footer"}
    assert roles == {"apparatus"}


@pytest.mark.parametrize("note", ["Id.", "¹ Ibid.", "1. Ibidem", "Op. cit."])
def test_a_note_that_only_repeats_the_source_is_kept_on_every_page(note):
    """It comes back word for word, as a running head does, and is apparatus."""
    pages = [page(i, [block("header", "Issa CISSE"), block("footer", note)]) for i in range(10)]
    assert find_running_furniture(pages) == {"issa cisse"}
    assert {b.role for b in classify_blocks(pages) if b.type == "footer"} == {"apparatus"}


def test_long_repeated_text_is_not_treated_as_a_running_head():
    long_note = "Sur ce point voir " + "Triaud " * 30
    pages = [page(i, [block("footer", long_note)]) for i in range(10)]
    assert find_running_furniture(pages) == set()


def test_short_documents_are_not_pruned_on_coincidence():
    pages = [page(i, [block("header", "Titre")]) for i in range(2)]
    assert find_running_furniture(pages) == set()


# --- classification --------------------------------------------------------


def test_footnotes_in_page_feet_are_kept_as_apparatus():
    """The CERLESHS article's layout: citations labelled ``footer``.

    The newspaper pipeline drops every foot from page 2 on, which would have
    deleted 7,388 characters of citations from that one article.
    """
    pages = [
        page(0, [block("text", "corps")]),
        page(1, [block("text", "corps"), block("footer", "² Triaud, Sociétés africaines, 1983")]),
    ]
    roles = {b.content: b.role for b in classify_blocks(pages)}
    assert roles["² Triaud, Sociétés africaines, 1983"] == "apparatus"


def test_reference_blocks_are_apparatus():
    """The thesis layout: the same citations labelled ``references``."""
    pages = [page(0, [block("references", "KAFANDO (T.), Afrique et Développement, 1986")])]
    assert classify_blocks(pages)[0].role == "apparatus"


def test_folio_numbers_are_dropped_from_page_feet():
    pages = [page(0, [block("text", "corps")]), page(1, [block("footer", "12")])]
    roles = [b.role for b in classify_blocks(pages) if b.type == "footer"]
    assert roles == ["furniture"]


def test_running_heads_are_dropped_after_the_first_page():
    pages = [page(i, [block("header", "Issa CISSE"), block("text", f"corps {i}")]) for i in range(8)]
    classified = classify_blocks(pages)
    headers = [b for b in classified if b.type == "header"]
    assert headers[0].role == "body", "page 1 head is front matter"
    assert all(b.role == "furniture" for b in headers[1:])


def test_first_page_furniture_is_kept_as_front_matter():
    """Page 1's head and foot hold the byline and the journal citation.

    The foot is labelled ``apparatus`` rather than ``body`` — on page 1 it is
    as often the ``*`` note on the title as it is the journal line — but what
    matters here is that it is kept either way.
    """
    pages = [
        page(0, [block("footer", "CAHIERS DU CERLESHS TOME XXIV, N° 33, 2009, pp. 1-33")]),
        page(1, [block("text", "corps")]),
    ]
    first = classify_blocks(pages)[0]
    assert first.is_kept
    assert "CAHIERS" in render_plain_text(classify_blocks(pages))


def test_first_page_running_head_is_kept():
    """A head repeating through the document is still front matter on page 1."""
    pages = [page(i, [block("header", "Issa CISSE"), block("text", "corps")]) for i in range(8)]
    assert classify_blocks(pages)[0].role == "body"


def test_image_placeholders_never_reach_the_text():
    pages = [page(0, [block("image", "![img-0.jpeg](img-0.jpeg)")])]
    assert classify_blocks(pages)[0].role == "furniture"


def test_unknown_future_label_is_kept_rather_than_dropped():
    """A label a later release invents must not silently lose its text."""
    pages = [page(0, [block("marginalia", "note marginale")])]
    assert classify_blocks(pages)[0].role == "body"


# --- rendering -------------------------------------------------------------


def test_render_drops_furniture_and_keeps_apparatus():
    blocks = [
        ClassifiedBlock(0, "text", "corps", "body"),
        ClassifiedBlock(0, "footer", "12", "furniture"),
        ClassifiedBlock(0, "references", "KAFANDO (T.), 1986", "apparatus"),
    ]
    text = render_plain_text(blocks)
    assert "corps" in text
    assert "KAFANDO" in text
    assert "12" not in text


def test_render_numbers_pages_from_the_source_document():
    """A split upload must still report the page numbers a reader would see."""
    blocks = [
        ClassifiedBlock(0, "text", "première", "body"),
        ClassifiedBlock(7, "text", "huitième", "body"),
    ]
    text = render_plain_text(blocks)
    assert "--- Page 8 ---" in text
    assert "--- Page 1 ---" not in text, "the first page carries no marker"


def test_render_returns_empty_when_everything_is_furniture():
    blocks = [ClassifiedBlock(0, "footer", "12", "furniture")]
    assert render_plain_text(blocks) == ""


# --- Provenance: no pipeline may run the rolling OCR alias -------------------

_ROOT = Path(__file__).resolve().parent.parent
_OCR_SCRIPTS = sorted(
    path for path in _ROOT.glob("AI_*/*.py") if "mistral" in path.name.lower()
)


def test_no_pipeline_script_uses_the_rolling_mistral_ocr_alias():
    """Step 03 stamps ``iwac:ocrModel`` with a pinned release; a script that
    ran ``mistral-ocr-latest`` would annotate text with a model it cannot name."""
    assert _OCR_SCRIPTS, "expected at least one Mistral pipeline script"
    # A quoted literal is a model id being sent; prose may name the alias to
    # explain why it is not used.
    offenders = [
        str(path.relative_to(_ROOT))
        for path in _OCR_SCRIPTS
        if re.search(r"""["']mistral-ocr-latest["']""", path.read_text(encoding="utf-8"))
    ]
    assert offenders == [], f"rolling OCR alias in: {offenders}"


def test_ocr_extraction_render_pages_keeps_first_page_furniture_only():
    import importlib.util
    import sys

    script = _ROOT / "AI_ocr_extraction" / "02_mistral_ocr_processor.py"
    spec = importlib.util.spec_from_file_location("ocr_mistral_processor", script)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    pages = [
        {"index": 0, "markdown": "# Titre\n\nCorps de la page une.", "header": "Le Pays, 3 mai 1994", "footer": "p. 1"},
        {"index": 1, "markdown": "Suite du texte.", "header": "Le Pays", "footer": "2"},
        {"index": 2, "markdown": "", "header": "Le Pays", "footer": "3"},
    ]
    text = module.render_pages(pages)

    assert text.startswith("Le Pays, 3 mai 1994")
    assert "Corps de la page une." in text and text.count("p. 1") == 1
    assert "--- Page 2 ---" in text and "Suite du texte." in text
    assert "Page 3" not in text and "[Empty page" not in text


# --- splitting oversized PDFs ------------------------------------------------

def _blank_pdf(path, pages):
    from pypdf import PdfWriter

    writer = PdfWriter()
    for _ in range(pages):
        writer.add_blank_page(width=200, height=200)
    with path.open("wb") as handle:
        writer.write(handle)
    return path


def test_a_pdf_under_the_cap_is_sent_whole(tmp_path):
    from common.mistral_ocr import split_pdf_for_upload

    path = _blank_pdf(tmp_path / "small.pdf", 3)
    (part,) = split_pdf_for_upload(path)
    assert (part.first_page_index, part.page_count) == (0, 3)
    assert part.data == path.read_bytes()


def test_an_oversized_pdf_is_split_into_contiguous_parts_covering_every_page(tmp_path):
    import io

    from pypdf import PdfReader

    from common.mistral_ocr import split_pdf_for_upload

    path = _blank_pdf(tmp_path / "large.pdf", 10)
    parts = split_pdf_for_upload(path, target_bytes=path.stat().st_size // 4)

    assert len(parts) > 1
    expected_start = 0
    for part in parts:
        assert part.first_page_index == expected_start
        assert len(PdfReader(io.BytesIO(part.data)).pages) == part.page_count
        expected_start += part.page_count
    assert expected_start == 10


# --- Batch results ---------------------------------------------------------


def _ocr_body(n_pages, *, text="corps"):
    return {
        "model": MISTRAL_OCR_MODEL,
        "usage_info": {"pages_processed": n_pages},
        "pages": [
            {"index": i, "markdown": f"{text} {i}", "images": [], "dimensions": None,
             "blocks": [block("text", f"{text} {i}")]}
            for i in range(n_pages)
        ],
    }


def _line(custom_id, body=None, *, status=200, error=None):
    return {"custom_id": custom_id, "error": error,
            "response": None if error else {"status_code": status, "body": body}}


def _manifest():
    return {
        "job_id": "job-1",
        "model": MISTRAL_OCR_MODEL,
        "batch_input_file": "in",
        "documents": {
            "100": {"pdf": "100.pdf", "source_sha256": "a", "pages": 5, "warnings": ["split"],
                    "parts": [
                        {"custom_id": "100::1", "file_id": "f1", "first_page_index": 0, "page_count": 3},
                        {"custom_id": "100::2", "file_id": "f2", "first_page_index": 3, "page_count": 2},
                    ]},
            "200": {"pdf": "200.pdf", "source_sha256": "b", "pages": 2, "warnings": [],
                    "parts": [{"custom_id": "200::1", "file_id": "f3", "first_page_index": 0, "page_count": 2}]},
        },
    }


def test_batch_parts_are_stitched_with_source_page_numbers():
    from common.mistral_ocr import assemble_batch_results

    results, errors = assemble_batch_results(_manifest(), [
        _line("100::2", _ocr_body(2, text="fin")),
        _line("100::1", _ocr_body(3)),
        _line("200::1", _ocr_body(2)),
    ])
    assert errors == {}
    doc = results["100"]
    assert [p["index"] for p in doc.pages] == [0, 1, 2, 3, 4]
    assert doc.pages[3]["markdown"] == "fin 0"
    assert doc.parts == 2 and doc.warnings == ["split"]
    assert doc.pages_billed == 5
    # Same shape the direct path hands to classify_blocks.
    assert render_plain_text(classify_blocks(doc.pages)).startswith("corps 0")


TABLE = "<table><tr><th>Ville</th><th>Pèlerins</th></tr><tr><td>Bobo Dioulasso</td><td>120</td></tr></table>"


def _table_body():
    """A page as the endpoint returns it under ``table_format``: a reference, and the table apart."""
    reference = "[tbl-0.html](tbl-0.html)"
    body = _ocr_body(1)
    body["pages"][0].update(
        markdown=f"Avant\n\n{reference}\n\nAprès",
        tables=[{"id": "tbl-0.html", "content": TABLE, "format": "html"}],
        blocks=[block("text", "Avant"), {**block("table", reference), "table_id": "tbl-0.html"},
                block("text", "Après")],
    )
    return body


def _one_document_manifest():
    return {"model": MISTRAL_OCR_MODEL, "documents": {"200": {"pdf": "200.pdf", "parts": [
        {"custom_id": "200::1", "file_id": "f3", "first_page_index": 0, "page_count": 1}]}}}


def test_a_table_replaces_its_reference_in_the_markdown_and_in_its_block():
    """Read as an ordinary link, the reference left ``tbl-0.html`` in the text and lost the table."""
    from common.mistral_ocr import assemble_batch_results

    results, errors = assemble_batch_results(_one_document_manifest(), [_line("200::1", _table_body())])
    assert errors == {}
    (ocr_page,) = results["200"].pages
    expected = "Avant\n\nVille\tPèlerins\nBobo Dioulasso\t120\n\nAprès"
    assert markdown_to_plain_text(ocr_page["markdown"]) == expected
    assert render_plain_text(classify_blocks([ocr_page])) == expected
    assert results["200"].warnings == []


def test_a_table_that_is_not_returned_is_reported_and_leaves_no_file_name():
    from common.mistral_ocr import assemble_batch_results

    body = _table_body()
    body["pages"][0]["tables"] = []
    results, _ = assemble_batch_results(_one_document_manifest(), [_line("200::1", body)])
    (warning,) = results["200"].warnings
    assert "page 1" in warning and "tbl-0.html" in warning
    assert markdown_to_plain_text(results["200"].pages[0]["markdown"]) == "Avant\n\nAprès"


def test_a_batch_answered_by_another_model_is_refused_whole():
    from common.mistral_ocr import assemble_batch_results
    from common.rate_limiter import ServedModelMismatchError

    rerouted = {**_ocr_body(2), "model": "mistral-ocr-5-0"}
    with pytest.raises(ServedModelMismatchError):
        assemble_batch_results(_manifest(), [
            _line("100::1", _ocr_body(3)), _line("100::2", _ocr_body(2)), _line("200::1", rerouted),
        ])


@pytest.mark.parametrize("bad_line", [
    _line("100::2", error={"message": "boom"}),
    _line("100::2", {"detail": "nope"}, status=422),
    _line("100::2", _ocr_body(1)),       # one page short of its range
    None,                                  # no output at all
])
def test_a_document_with_any_failed_part_is_never_returned(bad_line):
    from common.mistral_ocr import assemble_batch_results

    outputs = [_line("100::1", _ocr_body(3)), _line("200::1", _ocr_body(2))]
    if bad_line is not None:
        outputs.append(bad_line)
    results, errors = assemble_batch_results(_manifest(), outputs)
    assert "100" not in results and "100" in errors
    assert "200" in results


def test_batch_and_direct_requests_share_one_set_of_options():
    import inspect

    from common import mistral_ocr

    source = inspect.getsource(mistral_ocr.MistralOcrClient)
    assert source.count("**OCR_REQUEST_OPTIONS") == 2
    assert "include_blocks=True" not in source


# ---------------------------------------------------------------------------
# The OCR request and its retry, with the Mistral client faked
# ---------------------------------------------------------------------------


class _FakeFiles:
    def __init__(self):
        self.uploads = 0
        self.deleted = []

    def upload(self, *, file, purpose):
        self.uploads += 1
        return type("Uploaded", (), {"id": "file-1"})()

    def delete(self, *, file_id):
        self.deleted.append(file_id)


class _FakeOcr:
    def __init__(self, *, failures=0, served=MISTRAL_OCR_MODEL, billed=1):
        self.failures = failures
        self.served = served
        self.billed = billed
        self.documents = []

    def process(self, *, model, document, **options):
        self.documents.append(document)
        if self.failures:
            self.failures -= 1
            raise ConnectionError("transient")
        usage = type("Usage", (), {"pages_processed": self.billed})()
        return type("Response", (), {"pages": [{"index": 0, "markdown": "text"}],
                                     "model": self.served, "usage_info": usage})()


def _fake_ocr_client(monkeypatch, files, ocr_api=None):
    from common import mistral_ocr
    from common.mistral_ocr import MistralOcrClient

    monkeypatch.setattr("common.retry.time.sleep", lambda _s: None)
    ocr = MistralOcrClient.__new__(MistralOcrClient)
    ocr.client = type("Client", (), {"files": files, "ocr": ocr_api or _FakeOcr()})()
    ocr.model = MISTRAL_OCR_MODEL
    ocr.logger = mistral_ocr.LOGGER
    ocr.rate_limiter = mistral_ocr.RateLimiter(None)
    return ocr


def test_the_uploaded_file_is_named_by_id_and_a_retry_does_not_upload_again(monkeypatch):
    from common.mistral_ocr import PdfPart

    files = _FakeFiles()
    ocr = _fake_ocr_client(monkeypatch, files, _FakeOcr(failures=1, billed=1))

    pages, billed = ocr._process_part(PdfPart(data=b"%PDF", first_page_index=4, page_count=1), "doc.pdf")

    assert ocr.client.ocr.documents == [{"type": "file", "file_id": "file-1"}] * 2
    assert files.uploads == 1
    assert files.deleted == ["file-1"]
    assert pages[0]["index"] == 4
    assert billed == 1


def test_a_reroute_to_another_model_stops_the_run_and_still_deletes_the_upload(monkeypatch):
    from common.mistral_ocr import PdfPart
    from common.rate_limiter import ServedModelMismatchError

    files = _FakeFiles()
    ocr_api = _FakeOcr(served="mistral-ocr-5-0")
    ocr = _fake_ocr_client(monkeypatch, files, ocr_api)

    with pytest.raises(ServedModelMismatchError):
        ocr._process_part(PdfPart(data=b"%PDF", first_page_index=0, page_count=1), "doc.pdf")
    assert len(ocr_api.documents) == 1  # not retried: a reroute is not transient
    assert files.deleted == ["file-1"]


def test_a_single_page_keeps_its_header_its_footer_and_its_table(monkeypatch):
    """It stands in for a page Gemini would have transcribed whole."""
    ocr = _fake_ocr_client(monkeypatch, _FakeFiles())
    served = {"index": 0, "header": "Sidwaya, 3 mai 1994", "markdown": "Corps\n\n[tbl-0.html](tbl-0.html)",
              "footer": "(AIB)", "tables": [{"id": "tbl-0.html", "content": TABLE, "format": "html"}]}
    monkeypatch.setattr(ocr, "_process_part", lambda part, name: ([served], 1))
    assert ocr.process_page_bytes(b"%PDF") == (
        "Sidwaya, 3 mai 1994\n\nCorps\n\nVille\tPèlerins\nBobo Dioulasso\t120\n\n(AIB)"
    )


def test_billed_pages_are_summed_and_unknown_when_any_part_is_silent():
    from common.mistral_ocr import _sum_billed

    assert _sum_billed([3, 2]) == 5
    assert _sum_billed([3, None]) is None
    assert _sum_billed([]) is None


# --- Confidence --------------------------------------------------------------


def test_the_request_asks_for_block_confidence():
    from common.mistral_ocr import OCR_REQUEST_OPTIONS

    assert OCR_REQUEST_OPTIONS["confidence_scores_granularity"] == "block"


def test_block_confidence_follows_the_block_and_drops_unknown_fields():
    scored = block("text", "corps")
    scored["confidence_scores"] = {
        "average_content_confidence_score": 0.99,
        "minimum_content_confidence_score": 0.93,
        "block_type_confidence_score": 0.92,
        "word_confidence_scores": [],
    }
    first, second = classify_blocks([page(0, [scored, block("text", "sans score")])])
    assert first.confidence == {
        "average_content_confidence_score": 0.99,
        "minimum_content_confidence_score": 0.93,
        "block_type_confidence_score": 0.92,
    }
    assert second.confidence is None


def test_low_confidence_pages_use_the_average_and_reader_numbering():
    from common.mistral_ocr import low_confidence_pages

    pages = [
        {"index": 0, "confidence_scores": {"average_page_confidence_score": 0.97,
                                           "minimum_page_confidence_score": 0.31}},
        {"index": 1, "confidence_scores": {"average_page_confidence_score": 0.72,
                                           "minimum_page_confidence_score": 0.10}},
        {"index": 2},
    ]
    assert low_confidence_pages(pages, 0.90) == [2]


def test_ocr_client_has_a_finite_timeout(monkeypatch):
    import mistralai.client

    seen = {}

    class Recorder:
        def __init__(self, **kwargs):
            seen.update(kwargs)

    monkeypatch.setattr(mistralai.client, "Mistral", Recorder)
    from common.mistral_ocr import OCR_REQUEST_TIMEOUT_SECONDS, MistralOcrClient

    MistralOcrClient("key")
    assert seen["timeout_ms"] == int(OCR_REQUEST_TIMEOUT_SECONDS * 1000)
