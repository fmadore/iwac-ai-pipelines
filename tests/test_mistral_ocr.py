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


def test_empty_input_is_empty_output():
    assert markdown_to_plain_text("") == ""
    assert markdown_to_plain_text(None) == ""


# --- page furniture --------------------------------------------------------


@pytest.mark.parametrize("text", ["2", "- 12 -", "[iv]", "  33  ", "xiv"])
def test_folio_numbers_are_recognised(text):
    assert is_page_number(text)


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
    # Same shape the direct path hands to classify_blocks.
    assert render_plain_text(classify_blocks(doc.pages)).startswith("corps 0")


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
    def __init__(self, signed_url_failures=0):
        self.signed_url_failures = signed_url_failures
        self.uploads = 0
        self.deleted = []

    def upload(self, *, file, purpose):
        self.uploads += 1
        return type("Uploaded", (), {"id": "file-1"})()

    def get_signed_url(self, *, file_id):
        if self.signed_url_failures:
            self.signed_url_failures -= 1
            raise ConnectionError("transient")
        return type("Signed", (), {"url": f"https://signed/{file_id}"})()

    def delete(self, *, file_id):
        self.deleted.append(file_id)


class _FakeOcr:
    def __init__(self):
        self.document_urls = []

    def process(self, *, model, document, **options):
        self.document_urls.append(document["document_url"])
        return type("Response", (), {"pages": [{"index": 0, "markdown": "text"}]})()


def _fake_ocr_client(monkeypatch, files):
    from common import mistral_ocr
    from common.mistral_ocr import MistralOcrClient

    monkeypatch.setattr("common.retry.time.sleep", lambda _s: None)
    ocr = MistralOcrClient.__new__(MistralOcrClient)
    ocr.client = type("Client", (), {"files": files, "ocr": _FakeOcr()})()
    ocr.model = MISTRAL_OCR_MODEL
    ocr.logger = mistral_ocr.LOGGER
    ocr.rate_limiter = mistral_ocr.RateLimiter(None)
    return ocr


def test_retry_after_failed_signed_url_fetches_it_again(monkeypatch):
    from common.mistral_ocr import PdfPart

    files = _FakeFiles(signed_url_failures=1)
    ocr = _fake_ocr_client(monkeypatch, files)

    pages = ocr._process_part(PdfPart(data=b"%PDF", first_page_index=4, page_count=1), "doc.pdf")

    assert ocr.client.ocr.document_urls == ["https://signed/file-1"]
    assert files.uploads == 1  # the upload is not repeated
    assert files.deleted == ["file-1"]
    assert pages[0]["index"] == 4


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
