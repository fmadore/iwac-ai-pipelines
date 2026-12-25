"""Tests for the shared Gemini page-by-page PDF loop.

These pin the behaviours that differed between the OCR and HTR copies before
they were unified — each difference had lost something in one of the two.
"""

import io
from unittest.mock import MagicMock, patch

import pytest
from rich.console import Console

from common.gemini_page_processor import (
    BLANK_PAGE_MARKER,
    TRUNCATION_MARKER,
    GeminiPageProcessor,
    PageFallback,
    PageNotRead,
    PagePolicy,
    _join_pages,
    is_blank_page,
    process_pdf_batch,
)
from common import gemini_utils
from common.gemini_utils import INLINE_REQUEST_LIMIT_BYTES
from common.rate_limiter import QuotaExhaustedError


def quiet_console():
    return Console(file=io.StringIO(), force_terminal=False)


def make_response(text=None, finish_reason="FinishReason.STOP", has_parts=True):
    """Build a Gemini response stub with one candidate."""
    part = MagicMock(text=text, thought=False)
    candidate = MagicMock()
    candidate.finish_reason = finish_reason
    candidate.content = MagicMock(parts=[part] if has_parts else []) if has_parts else None
    response = MagicMock(candidates=[candidate])
    return response


def fake_page_source(page_count):
    """Stand in for PdfPageSource without touching a real PDF."""
    source = MagicMock()
    source.__len__.return_value = page_count
    source.page_bytes.return_value = b"%PDF"
    return source


def make_processor(response=None, policy=None, side_effect=None):
    client = MagicMock()
    if side_effect is not None:
        client.models.generate_content.side_effect = side_effect
    else:
        client.models.generate_content.return_value = response
    processor = GeminiPageProcessor(
        client,
        "gemini-flash-latest",
        gemini_utils.types.GenerateContentConfig(),
        policy or PagePolicy(user_prompt="Transcribe."),
        console=quiet_console(),
    )
    return processor, client


# ---------------------------------------------------------------------------
# finish_reason handling
# ---------------------------------------------------------------------------

def test_normal_page_returns_text():
    processor, _ = make_processor(make_response("page text"))
    assert processor.process_page_inline(b"%PDF", 1) == "page text"


def test_max_tokens_salvages_partial_text():
    """HTR used to discard truncated pages; partial transcription is valuable."""
    processor, _ = make_processor(make_response("half a page", "FinishReason.MAX_TOKENS"))

    result = processor.process_page_inline(b"%PDF", 1)

    assert result == "half a page" + TRUNCATION_MARKER


@pytest.mark.parametrize("reason", ["RECITATION", "MAX_TOKENS"])
def test_an_answer_without_text_is_final(reason):
    """The Files API used to send the page a second time, for the same answer."""
    processor, client = make_processor(make_response(None, f"FinishReason.{reason}"))

    with pytest.raises(PageNotRead):
        processor.process_page(b"%PDF", 1)

    assert client.models.generate_content.call_count == 1
    client.files.upload.assert_not_called()


def test_recitation_hook_can_recover_the_page():
    """HTR's reframed-prompt fallback survives as the on_blocked hook."""
    policy = PagePolicy(user_prompt="Transcribe.", on_blocked=lambda content, num: "recovered")
    processor, _ = make_processor(make_response(None, "FinishReason.RECITATION"), policy=policy)

    assert processor.process_page_inline(b"%PDF", 1) == "recovered"


# ---------------------------------------------------------------------------
# inline vs upload routing
# ---------------------------------------------------------------------------

def test_large_pages_skip_the_inline_path():
    """HTR gated on 20MB — above the API's own cap, so oversized pages 400'd."""
    processor, client = make_processor(make_response("text"))
    oversized = b"x" * (INLINE_REQUEST_LIMIT_BYTES + 1)

    with patch.object(processor, "process_page_inline") as inline, \
         patch.object(processor, "process_page_upload", return_value="uploaded") as upload:
        assert processor.process_page(oversized, 1) == "uploaded"

    inline.assert_not_called()
    upload.assert_called_once()


def test_small_pages_try_inline_first():
    processor, _ = make_processor(make_response("text"))

    with patch.object(processor, "process_page_inline", return_value="inline") as inline, \
         patch.object(processor, "process_page_upload") as upload:
        assert processor.process_page(b"%PDF", 1) == "inline"

    inline.assert_called_once()
    upload.assert_not_called()


def test_failed_inline_falls_back_to_upload():
    processor, _ = make_processor(make_response("text"))

    with patch.object(processor, "process_page_inline", return_value=None), \
         patch.object(processor, "process_page_upload", return_value="uploaded") as upload:
        assert processor.process_page(b"%PDF", 1) == "uploaded"

    upload.assert_called_once()


def test_vertex_ai_never_uploads_whatever_the_page_size():
    """Vertex AI has no Files API; the SDK raises on ``files.upload`` there."""
    processor, client = make_processor(None, side_effect=RuntimeError("empty"))
    client.vertexai = True

    assert processor.process_page(b"%PDF", 1) is None
    assert processor.process_page(b"x" * (INLINE_REQUEST_LIMIT_BYTES + 1), 2) is None

    assert client.models.generate_content.call_count == 2
    client.files.upload.assert_not_called()


def test_media_resolution_is_set_on_the_part():
    policy = PagePolicy(user_prompt="Transcribe.", media_resolution="HIGH")
    processor, _ = make_processor(make_response("text"), policy=policy)

    part = processor._build_part(b"%PDF")

    assert part.media_resolution.level.value == "MEDIA_RESOLUTION_HIGH"


def test_uploaded_page_keeps_the_resolution():
    """Sending the File object itself carried no resolution: every page that
    fell back to the Files API was read at the default MEDIUM, silently."""
    policy = PagePolicy(user_prompt="Transcribe.", media_resolution="HIGH")
    processor, client = make_processor(make_response("text"), policy=policy)
    uploaded = MagicMock(uri="https://generativelanguage.googleapis.com/v1beta/files/abc")

    with patch("common.gemini_page_processor.upload_and_wait_active", return_value=uploaded), \
         patch("common.gemini_page_processor.delete_uploaded_file"):
        assert processor.process_page_upload(b"%PDF", 1) == "text"

    part = client.models.generate_content.call_args.kwargs["contents"][0]
    assert part.file_data.file_uri == uploaded.uri
    assert part.media_resolution.level.value == "MEDIA_RESOLUTION_HIGH"


def test_ultra_high_is_refused_for_pdf_pages():
    """A 400 on every Gemini model for a PDF part (2026-10-23); image-only."""
    with pytest.raises(ValueError, match="image-only"):
        PagePolicy(user_prompt="Transcribe.", media_resolution="ULTRA_HIGH")


def test_ocr_and_htr_send_high():
    import importlib.util
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    for script, name in (("AI_ocr_extraction/02_gemini_ocr_processor.py", "OCR_MEDIA_RESOLUTION"),
                         ("AI_htr_extraction/gemini_htr_processor.py", "HTR_MEDIA_RESOLUTION")):
        spec = importlib.util.spec_from_file_location(f"_probe_{name}", root / script)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        assert getattr(module, name) == "HIGH"


def test_served_model_mismatch_stops_the_pdf(tmp_path):
    """A reroute must stop the batch like an exhausted quota, keeping what was saved."""
    from common.rate_limiter import ServedModelMismatchError

    processor, _ = make_processor(None)
    (tmp_path / "doc.pdf").write_bytes(b"synthetic source")

    def pages(page_bytes, page_num):
        if page_num == 1:
            return "first page"
        raise ServedModelMismatchError("asked for 3.7, answered by 3.8")

    with patch("common.gemini_page_processor.PdfPageSource", return_value=fake_page_source(3)), \
         patch.object(processor, "process_page", side_effect=pages):
        with pytest.raises(ServedModelMismatchError, match="answered by 3.8"):
            processor.process_pdf(tmp_path / "doc.pdf", tmp_path / "doc.txt")

    assert (tmp_path / "partial" / "doc.txt").read_text(encoding="utf-8") == "first page"


# ---------------------------------------------------------------------------
# Pages read by another model
# ---------------------------------------------------------------------------

def process_two_pages(tmp_path, fallback):
    """A two-page PDF whose second page Gemini blocks, with *fallback* in the policy."""
    processor, _ = make_processor(
        None, policy=PagePolicy(user_prompt="Transcribe.", fallback=fallback),
        side_effect=[make_response("page one"), make_response(None, "FinishReason.RECITATION")],
    )
    (tmp_path / "doc.pdf").write_bytes(b"synthetic source")
    with patch("common.gemini_page_processor.PdfPageSource", return_value=fake_page_source(2)):
        return processor.process_pdf(tmp_path / "doc.pdf", tmp_path / "doc.txt")


def test_a_page_read_by_another_model_keeps_the_document_out_of_the_upload(tmp_path):
    """Step 03 stamps one model per text: here it would sign Mistral's page as Gemini's."""
    from common.artifacts import read_artifact

    asked = []

    def read_page(page_bytes, page_num):
        asked.append((page_bytes, page_num))
        return "page two"

    result = process_two_pages(tmp_path, PageFallback("other-ocr", read_page))

    assert asked == [(b"%PDF", 2)]  # the page itself, not Gemini's handle on it
    assert not result.ok and result.fallback_pages == [2] and not result.failed_pages
    assert not (tmp_path / "doc.txt").exists()
    assert result.output_file == tmp_path / "partial" / "doc.txt"
    assert result.output_file.read_text(encoding="utf-8") == "page one\n\n--- Page 2 ---\n\npage two"
    manifest = read_artifact(result.output_file, allow_partial=True)
    assert manifest["complete"] is False
    assert manifest["details"]["fallback_model"] == "other-ocr"
    assert manifest["details"]["fallback_pages"] == [2]


def test_a_page_no_model_reads_has_failed(tmp_path):
    result = process_two_pages(tmp_path, PageFallback("other-ocr", lambda page_bytes, page_num: None))
    assert result.failed_pages == [2] and result.fallback_pages == []


def test_the_fallback_model_running_out_of_quota_stops_the_pdf(tmp_path):
    def read_page(page_bytes, page_num):
        raise QuotaExhaustedError("no credit left")

    with pytest.raises(QuotaExhaustedError, match="no credit left"):
        process_two_pages(tmp_path, PageFallback("other-ocr", read_page))
    assert (tmp_path / "partial" / "doc.txt").read_text(encoding="utf-8") == "page one"


@pytest.fixture
def ocr_script():
    import importlib.util
    from pathlib import Path

    script = Path(__file__).resolve().parent.parent / "AI_ocr_extraction" / "02_gemini_ocr_processor.py"
    spec = importlib.util.spec_from_file_location("ocr_gemini_processor", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_mistral_fallback_names_its_model_and_stops_on_a_reroute(ocr_script, monkeypatch):
    """Every exception used to end as "this page failed", a dead quota included."""
    from common.rate_limiter import ServedModelMismatchError

    mistral = MagicMock()
    monkeypatch.setattr(ocr_script, "MistralOcrClient", lambda api_key, logger: mistral)
    fallback = ocr_script.build_mistral_recitation_fallback("key", MagicMock())
    assert fallback.model == "mistral-ocr-4-1"

    mistral.process_page_bytes.return_value = "texte"
    assert fallback.read_page(b"%PDF", 4) == "texte"
    assert mistral.process_page_bytes.call_args.args == (b"%PDF",)

    mistral.process_page_bytes.side_effect = ConnectionError("down")
    assert fallback.read_page(b"%PDF", 4) is None
    mistral.process_page_bytes.side_effect = ServedModelMismatchError("answered by another release")
    with pytest.raises(ServedModelMismatchError):
        fallback.read_page(b"%PDF", 4)


# ---------------------------------------------------------------------------
# A batch of PDFs
# ---------------------------------------------------------------------------

def run_batch(tmp_path, answers, **kwargs):
    """Two one-page PDFs through a processor that answers with *answers*."""
    for name in ("a.pdf", "b.pdf"):
        (tmp_path / name).write_bytes(name.encode())
    processor, client = make_processor(None, side_effect=answers)
    with patch("common.gemini_page_processor.PdfPageSource", side_effect=lambda _path: fake_page_source(1)):
        batch = process_pdf_batch(
            processor, [tmp_path / "a.pdf", tmp_path / "b.pdf"], tmp_path / "out", **kwargs)
    return batch, client.models.generate_content.call_count


def test_a_resumed_batch_sends_only_what_is_left(tmp_path):
    """After a stop at PDF 80 of 100, the same command used to read all 100 again."""
    first, _ = run_batch(tmp_path, [make_response("text a"), QuotaExhaustedError("daily limit")])
    assert (first.processed, first.failed) == (1, 1)

    second, calls = run_batch(tmp_path, [make_response("text b")])
    assert calls == 1
    assert (second.processed, second.skipped, second.failed) == (1, 1, 0)
    assert (tmp_path / "out" / "a.txt").read_text(encoding="utf-8") == "text a"

    forced, calls = run_batch(tmp_path, [make_response("new a"), make_response("new b")], force=True)
    assert calls == 2 and forced.processed == 2
    assert (tmp_path / "out" / "a.txt").read_text(encoding="utf-8") == "new a"


def test_a_changed_pdf_or_setting_is_not_taken_as_done(tmp_path):
    run_batch(tmp_path, [make_response("text a"), make_response("text b")])
    processor, _ = make_processor(None)
    output = tmp_path / "out" / "a.txt"
    assert processor.is_current(tmp_path / "a.pdf", output)

    other, _ = make_processor(None, policy=PagePolicy(user_prompt="Another request."))
    assert not other.is_current(tmp_path / "a.pdf", output)
    (tmp_path / "a.pdf").write_bytes(b"rescanned")
    assert not processor.is_current(tmp_path / "a.pdf", output)


def test_the_batch_keeps_what_stopped_it(tmp_path):
    """The scripts announced an exhausted quota even when another model had answered."""
    from common.console_utils import stop_panel
    from common.rate_limiter import ServedModelMismatchError

    batch, _ = run_batch(tmp_path, [ServedModelMismatchError("asked for 3.7, answered by 3.8")])
    assert batch.quota_exhausted and isinstance(batch.stop_error, ServedModelMismatchError)

    def printed(error):
        out = io.StringIO()
        Console(file=out, width=200).print(stop_panel(error))
        return out.getvalue()

    assert "answered by 3.8" in printed(batch.stop_error) and "quota" not in printed(batch.stop_error).lower()
    assert "Quota or credit exhausted" in printed(QuotaExhaustedError("[per_day] limit"))


# ---------------------------------------------------------------------------
# Whole-PDF assembly
# ---------------------------------------------------------------------------

def test_pages_joined_with_markers_and_no_header_on_first():
    joined = _join_pages([(1, "first"), (3, "third")])
    assert joined == "first\n\n--- Page 3 ---\n\nthird"


def test_no_output_file_when_every_page_fails(tmp_path):
    """HTR wrote [ERROR: ...] placeholders, then judged success by file size.

    A file of nothing but error markers counted as processed — and an 03 step
    would have uploaded those markers to Omeka as page content.
    """
    processor, _ = make_processor(make_response(None, "FinishReason.RECITATION"))
    output = tmp_path / "doc.txt"
    (tmp_path / "doc.pdf").write_bytes(b"synthetic source")

    with patch("common.gemini_page_processor.PdfPageSource", return_value=fake_page_source(2)):
        result = processor.process_pdf(tmp_path / "doc.pdf", output)

    assert not output.exists()
    assert result.ok is False
    assert result.failed_pages == [1, 2]


def test_partial_success_writes_only_good_pages(tmp_path):
    processor, _ = make_processor(
        None,
        side_effect=[make_response("good"), make_response(None, "FinishReason.RECITATION")],
    )
    output = tmp_path / "doc.txt"
    (tmp_path / "doc.pdf").write_bytes(b"synthetic source")

    with patch("common.gemini_page_processor.PdfPageSource", return_value=fake_page_source(2)), \
         patch.object(processor, "process_page_upload", return_value=None):
        result = processor.process_pdf(tmp_path / "doc.pdf", output)

    assert not output.exists()
    assert result.output_file.read_text(encoding="utf-8") == "good"
    assert result.successful_pages == 1
    assert result.failed_pages == [2]
    assert result.ok is False


def test_quota_exhaustion_saves_partial_then_raises(tmp_path):
    processor, _ = make_processor(None)
    output = tmp_path / "doc.txt"
    (tmp_path / "doc.pdf").write_bytes(b"synthetic source")

    def pages(page_bytes, page_num):
        if page_num == 1:
            return "first page"
        raise QuotaExhaustedError("daily quota")

    with patch("common.gemini_page_processor.PdfPageSource", return_value=fake_page_source(3)), \
         patch.object(processor, "process_page", side_effect=pages):
        with pytest.raises(QuotaExhaustedError):
            processor.process_pdf(tmp_path / "doc.pdf", output)

    # Partial results must survive the abort.
    assert not output.exists()
    assert (tmp_path / "partial" / "doc.txt").read_text(encoding="utf-8") == "first page"


def test_direct_multimodal_client_has_finite_timeout(monkeypatch):
    constructor = MagicMock()
    monkeypatch.setattr(gemini_utils.genai, "Client", constructor)

    gemini_utils.build_gemini_client("test-key", timeout_seconds=45)

    kwargs = constructor.call_args.kwargs
    assert kwargs["api_key"] == "test-key"
    assert kwargs["http_options"].timeout == 45_000


def test_direct_multimodal_client_checks_the_served_model(monkeypatch):
    """Every direct Gemini call is compared with the model it asked for."""
    from common.rate_limiter import ServedModelMismatchError

    sdk_client = MagicMock()
    sdk_client.models.generate_content.return_value = MagicMock(model_version="gemini-3.8-flash")
    monkeypatch.setattr(gemini_utils.genai, "Client", MagicMock(return_value=sdk_client))
    client = gemini_utils.build_gemini_client("test-key")

    assert client.models.generate_content(model="gemini-3.8-flash", contents="x").model_version
    with pytest.raises(ServedModelMismatchError, match="gemini-3.8-flash"):
        client.models.generate_content(model="gemini-3.7-flash", contents="x")


def test_direct_multimodal_client_rejects_nonpositive_timeout():
    with pytest.raises(ValueError, match="positive"):
        gemini_utils.build_gemini_client("test-key", timeout_seconds=0)


def uploaded_file(state="ACTIVE", name="files/123"):
    uploaded = MagicMock()
    uploaded.name = name
    uploaded.state.name = state
    return uploaded


def test_upload_bytes_requires_mime_type():
    with pytest.raises(ValueError, match="mime_type"):
        gemini_utils.upload_and_wait_active(MagicMock(), b"data")


def test_active_upload_returns_without_polling():
    client = MagicMock()
    uploaded = uploaded_file()
    client.files.upload.return_value = uploaded

    assert gemini_utils.upload_and_wait_active(
        client, b"data", mime_type="audio/mpeg",
    ) is uploaded
    client.files.get.assert_not_called()


def test_failed_upload_is_deleted_before_error():
    client = MagicMock()
    uploaded = uploaded_file("FAILED")
    client.files.upload.return_value = uploaded

    with pytest.raises(RuntimeError, match="FAILED"):
        gemini_utils.upload_and_wait_active(
            client, b"data", mime_type="audio/mpeg",
        )

    client.files.delete.assert_called_once_with(name="files/123")


def test_processing_upload_honors_zero_wait_budget():
    client = MagicMock()
    uploaded = uploaded_file("PROCESSING")
    client.files.upload.return_value = uploaded

    with pytest.raises(TimeoutError, match="not ACTIVE"):
        gemini_utils.upload_and_wait_active(
            client, "recording.mp3", max_wait=0,
        )

    client.files.get.assert_not_called()
    client.files.delete.assert_called_once_with(name="files/123")


# ---------------------------------------------------------------------------
# Blank pages
# ---------------------------------------------------------------------------

def test_blank_page_marker_is_recognised_with_or_without_a_header():
    assert is_blank_page(BLANK_PAGE_MARKER)
    assert is_blank_page(f"\n {BLANK_PAGE_MARKER} \n")
    assert is_blank_page(f"[Language: Arabic]\n\n{BLANK_PAGE_MARKER}")
    assert not is_blank_page(f"Some text\n{BLANK_PAGE_MARKER}")
    assert not is_blank_page("The page contains no legible text.")


def test_blank_page_counts_as_read_and_leaves_no_text(tmp_path):
    """Both models described blank pages in a sentence that would reach Omeka;
    the marker turns them into an empty page that keeps the document complete."""
    processor, _ = make_processor(None)
    output = tmp_path / "doc.txt"
    (tmp_path / "doc.pdf").write_bytes(b"synthetic source")
    answers = {1: "first", 2: BLANK_PAGE_MARKER, 3: "third"}

    with patch("common.gemini_page_processor.PdfPageSource", return_value=fake_page_source(3)), \
         patch.object(processor, "process_page", side_effect=lambda _b, n: answers[n]):
        result = processor.process_pdf(tmp_path / "doc.pdf", output)

    assert result.ok
    assert result.blank_pages == [2]
    text = output.read_text(encoding="utf-8")
    assert BLANK_PAGE_MARKER not in text
    assert text == "first\n\n--- Page 2 ---\n\n\n\n--- Page 3 ---\n\nthird"


# --- The rephrased requests of AI_htr_extraction -----------------------------------

def _handwriting_hook(*responses):
    """The HTR ``on_blocked`` hook on a client that gives *responses* in turn."""
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parent.parent / "AI_htr_extraction" / "gemini_htr_processor.py"
    spec = importlib.util.spec_from_file_location("htr_for_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    client = MagicMock()
    client.models.generate_content.side_effect = list(responses)
    hook = module.build_recitation_fallback(client, "gemini-4-carbon", None, "arabic", MagicMock())
    return hook, client.models.generate_content


def test_a_rephrased_page_that_is_cut_off_is_marked():
    """It was returned as complete, so half a page was committed for upload."""
    hook, _ = _handwriting_hook(make_response("نصف الصفحة", "MAX_TOKENS"))
    assert hook("page", 1) == "نصف الصفحة" + TRUNCATION_MARKER


def test_a_rephrased_page_still_blocked_partway_is_asked_again():
    hook, calls = _handwriting_hook(make_response("بداية", "RECITATION"), make_response("النص كامل", "STOP"))
    assert hook("page", 1) == "النص كامل"
    assert calls.call_count == 2
