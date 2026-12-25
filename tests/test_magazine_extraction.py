"""Tests for provider-independent magazine consolidation and batch setup."""

import importlib.util
import sys
from pathlib import Path
from unittest.mock import Mock

from rich.panel import Panel

import magazine_extraction
from common.llm_provider import get_model_option


SCRIPT = (
    Path(__file__).resolve().parent.parent
    / "AI_summary_issue"
    / "02_Mistral_generate_summaries_issue.py"
)
SPEC = importlib.util.spec_from_file_location("mistral_magazine_pipeline", SCRIPT)
assert SPEC and SPEC.loader
mistral_pipeline = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = mistral_pipeline
SPEC.loader.exec_module(mistral_pipeline)


def test_text_consolidator_uses_shared_structured_client(monkeypatch):
    expected = magazine_extraction.MagazineIndex(articles=[])
    client = Mock()
    client.generate_structured.return_value = expected
    build_client = Mock(return_value=client)
    monkeypatch.setattr(magazine_extraction, "build_llm_client", build_client)

    option = get_model_option("deepseek-v4-flash-0731")
    consolidate = magazine_extraction.build_text_consolidator(option)
    result = consolidate("system", '[{"page": 1}]')

    assert result is expected
    build_client.assert_called_once()
    assert build_client.call_args.args == (option,)
    assert build_client.call_args.kwargs["config"].reasoning_effort == "low"
    client.generate_structured.assert_called_once_with(
        "system",
        'Consolidez les articles extraits ci-dessous:\n\n[{"page": 1}]',
        magazine_extraction.MagazineIndex,
    )


def test_magazine_batch_requires_every_provider_key(monkeypatch, tmp_path):
    monkeypatch.setenv("GEMINI_API_KEY", "configured")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    process_magazine = Mock()

    exit_code = magazine_extraction.run_magazine_batch(
        process_magazine,
        script_dir=tmp_path,
        intro_panel=Panel("test"),
        api_key_env=("GEMINI_API_KEY", "OPENROUTER_API_KEY"),
        step1_model="gemini-3.8-flash",
        step2_model=get_model_option("deepseek-v4-flash-0731"),
    )

    assert exit_code == 1
    process_magazine.assert_not_called()


def test_mistral_ocr_client_has_finite_timeout(monkeypatch):
    constructor = Mock()
    monkeypatch.setattr(mistral_pipeline, "Mistral", constructor)
    monkeypatch.setenv("MISTRAL_API_KEY", "test-key")

    mistral_pipeline._mistral_client_from_env()

    constructor.assert_called_once_with(
        api_key="test-key",
        timeout_ms=mistral_pipeline.MISTRAL_OCR_TIMEOUT_MS,
    )


def test_mistral_upload_cleanup_is_best_effort():
    client = Mock()
    client.files.delete.side_effect = RuntimeError("network failure")

    mistral_pipeline._delete_mistral_upload(client, "file-123")

    client.files.delete.assert_called_once_with(file_id="file-123")


# --- Claude Sonnet 5.5 as the page reader (profile "sonnet") -----------------

GEMINI_SCRIPT = SCRIPT.with_name("02_AI_generate_summaries_issue.py")
_GSPEC = importlib.util.spec_from_file_location("gemini_magazine_pipeline", GEMINI_SCRIPT)
gemini_pipeline = importlib.util.module_from_spec(_GSPEC)
sys.modules[_GSPEC.name] = gemini_pipeline
_GSPEC.loader.exec_module(gemini_pipeline)


def _claude_response(text="", stop_reason="end_turn"):
    from types import SimpleNamespace
    blocks = [SimpleNamespace(type="text", text=text)] if text else []
    return SimpleNamespace(content=blocks, stop_reason=stop_reason)


def _claude_call(client):
    from common.rate_limiter import RateLimiter
    return gemini_pipeline.generate_with_claude(
        client, "claude-sonnet-5-5", b"%PDF", 4, {"max_tokens": 16000}, RateLimiter(None),
    )


def test_each_profile_stays_with_one_provider():
    """One profile, one provider, one API key; the consolidator is stamped by 03."""
    from common.iwac_config import AI_MODEL_ITEMS

    for profile, (reader, consolidator) in gemini_pipeline.PROFILES.items():
        step1, step2 = gemini_pipeline.get_model_pair(profile)
        assert (step1.key, step2.key) == (reader, consolidator)
        assert step1.provider == step2.provider, profile
        assert step2.key in AI_MODEL_ITEMS, profile
    assert gemini_pipeline.PROFILES["light"] == ("gemini-3.8-flash", "gemini-3.8-flash")
    assert gemini_pipeline.PROFILES["sonnet"] == ("claude-sonnet-5-5", "claude-sonnet-5-5")
    assert gemini_pipeline.PROFILE_API_KEYS["sonnet"] == "ANTHROPIC_API_KEY"


def test_claude_page_extraction_parses_the_schema():
    client = Mock()
    client.messages.create.return_value = _claude_response(
        '{"page_number": 1, "articles": [{"titre": "Le Hajj", "resume": "Récit."}]}'
    )
    extraction = _claude_call(client)
    assert extraction.page_number == 4          # the loop's number wins
    assert extraction.articles[0].titre == "Le Hajj"
    document = client.messages.create.call_args.kwargs["messages"][0]["content"][0]
    assert document["source"]["media_type"] == "application/pdf"


def test_claude_refusal_is_not_retried():
    import pytest
    from common.retry import PermanentError

    client = Mock()
    client.messages.create.return_value = _claude_response(stop_reason="refusal")
    with pytest.raises(PermanentError):
        _claude_call(client)
    assert client.messages.create.call_count == 1


def test_claude_empty_credit_stops_the_batch():
    import anthropic
    import httpx2
    import pytest
    from common.rate_limiter import QuotaExhaustedError

    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    client = Mock()
    client.messages.create.side_effect = anthropic.BadRequestError(
        "Your credit balance is too low to access the Anthropic API.",
        response=httpx2.Response(400, request=request), body=None,
    )
    with pytest.raises(QuotaExhaustedError):
        _claude_call(client)
    assert client.messages.create.call_count == 1


# --- Step 03: an issue with no article still gets a table of contents -------

TOC_SCRIPT = SCRIPT.with_name("03_update_omeka_toc.py")
_TSPEC = importlib.util.spec_from_file_location("toc_updater", TOC_SCRIPT)
toc_updater = importlib.util.module_from_spec(_TSPEC)
sys.modules[_TSPEC.name] = toc_updater
_TSPEC.loader.exec_module(toc_updater)


def test_issue_without_articles_gets_a_note(tmp_path):
    """Skipping it left the item looking unprocessed, so it was sent back to be paid for."""
    import json

    for item_id, articles in ((101, []), (102, [{"titre": "Le Hajj", "pages": "3", "resume": "Récit."}])):
        folder = tmp_path / str(item_id)
        folder.mkdir()
        (folder / f"{item_id}_final_index.json").write_text(
            json.dumps({"articles": articles}), encoding="utf-8"
        )

    entries = {e["item_id"]: e["table_of_contents"] for e in toc_updater.load_from_extractions(tmp_path)}
    assert entries[101] == toc_updater.NO_ARTICLES_TOC
    assert entries[102] == "p. 3 : Le Hajj\nRécit."


# --- A second run of the same command -----------------------------------------

READER = "gemini-3.8-flash"
CONSOLIDATOR = get_model_option("deepseek-v4-flash-0731")


def _run_batch(root, *, reader=READER, broken_page=None, **kwargs):
    """Drive the batch on every PDF under *root*; returns (exit code, pages read)."""
    pages_read = []

    def read_page(name, page):
        pages_read.append((name, page))
        if (name, page) == broken_page:
            raise RuntimeError("500")
        return magazine_extraction.PageExtraction(page_number=page, has_articles=False)

    def process(pdf_path, output_dir, magazine_id):
        magazine_extraction.run_extraction_pipeline(
            extract_page=lambda page: read_page(pdf_path.name, page),
            consolidate=lambda system, extracted: magazine_extraction.MagazineIndex(articles=[]),
            total_pages=2, output_dir=output_dir, magazine_id=magazine_id,
            step1_model_label=reader, step2_model_label=CONSOLIDATOR.model, schema_note="test",
            source_path=pdf_path, model_key=CONSOLIDATOR.key, **kwargs)

    code = magazine_extraction.run_magazine_batch(
        process, script_dir=root, intro_panel=Panel("test"), api_key_env="A_KEY",
        step1_model=reader, step2_model=CONSOLIDATOR, **kwargs)
    return code, pages_read


def _magazines(root, *names):
    from pypdf import PdfWriter

    (root / "PDF").mkdir()
    for name in names:
        writer = PdfWriter()
        for _ in range(2):
            writer.add_blank_page(width=100, height=100)
        writer.add_metadata({"/Title": name})
        with (root / "PDF" / name).open("wb") as handle:
            writer.write(handle)


def _index_is_valid(root, magazine):
    from common.artifacts import read_artifact
    from common.checkpoint import CheckpointMismatch

    try:
        read_artifact(root / "Magazine_Extractions" / magazine / f"{magazine}_final_index.json")
    except CheckpointMismatch:
        return False
    return True


def test_a_finished_magazine_is_not_read_twice(tmp_path, monkeypatch):
    """After a quota stop, the same command paid again for every finished PDF."""
    monkeypatch.setenv("A_KEY", "k")
    _magazines(tmp_path, "1.pdf", "2.pdf")

    code, pages = _run_batch(tmp_path, broken_page=("2.pdf", 2))
    assert code == 1 and pages == [("1.pdf", 1), ("1.pdf", 2), ("2.pdf", 1), ("2.pdf", 2)]
    # The unfinished one resumes at the page that failed.
    assert _run_batch(tmp_path) == (0, [("2.pdf", 2)])
    assert _run_batch(tmp_path) == (0, [])
    # Another model is another index; --force asks for one regardless.
    assert len(_run_batch(tmp_path, reader="gemini-4-carbon")[1]) == 4
    assert len(_run_batch(tmp_path, reader="gemini-4-carbon", force=True)[1]) == 4


def test_a_refused_run_leaves_the_finished_index_alone(tmp_path, monkeypatch):
    """The index was revoked before the page cache was checked, so a run that
    then stopped had already made it impossible to upload."""
    monkeypatch.setenv("A_KEY", "k")
    _magazines(tmp_path, "1.pdf")
    _run_batch(tmp_path)
    assert _index_is_valid(tmp_path, "1")

    # Pages cached by a third model, whose run was interrupted.
    from common.checkpoint import JsonCheckpoint

    cache = magazine_extraction.step1_cache_dir(tmp_path / "Magazine_Extractions" / "1")
    JsonCheckpoint.open(cache / "context.json", {"extraction_model": "a third model"})
    code, pages = _run_batch(tmp_path, reader="gemini-4-carbon")
    assert (code, pages) == (1, [])
    assert _index_is_valid(tmp_path, "1")

    assert _run_batch(tmp_path, reader="gemini-4-carbon", force=True)[0] == 0
